"""ArrayPact declarations on cab ports and validation of the selected views."""

from __future__ import annotations

from contextlib import ExitStack
from importlib.metadata import version
import json
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from shinobi.datasets import DatasetKind, executable_dataset_fields
from shinobi.exceptions import DatasetLifecycleViolationError


class XarrayDataset:
    """Validate an in-memory xarray.Dataset without importing the reader at definition time."""

    @classmethod
    def __get_pydantic_core_schema__(cls, source, handler):
        from pydantic_core import core_schema

        def validate(value):
            import xarray as xr

            if not isinstance(value, xr.Dataset):
                raise ValueError("expected an in-memory xarray.Dataset")
            return value

        return core_schema.no_info_plain_validator_function(validate, json_schema_input_schema=core_schema.any_schema())


class ScientificPort(BaseModel):
    """A cab field and its concrete view of one scientific dataset."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    field: str = Field(min_length=1)
    reader: Literal["fits", "msv2", "xarray"]
    hdu: int = Field(default=0, ge=0, strict=True, exclude_if=lambda index: index == 0)
    spw: int = Field(default=0, ge=0, strict=True, exclude_if=lambda index: index == 0)

    @model_validator(mode="after")
    def _selector(self):
        for selector, reader in (("hdu", "fits"), ("spw", "msv2")):
            if selector in self.model_fields_set and self.reader != reader:
                raise ValueError(f"{selector} applies only to the {reader} reader")
        return self


class ScientificContract(BaseModel):
    """One input or output check using a versioned ArrayPact bundle."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    phase: Literal["input", "output"]
    ports: dict[str, ScientificPort]
    bundle: dict[str, Any]

    def compiled(self):
        try:
            from arraypact import Bundle
        except ImportError as exc:
            raise ImportError("ArrayPact declarations require sninja[scientific]") from exc
        return Bundle.from_json(json.dumps(self.bundle, allow_nan=False))

    @model_validator(mode="after")
    def _bindings(self):
        if self.ports.keys() != dict(self.compiled().members).keys():
            raise ValueError("scientific ports must bind exactly the named ArrayPact bundle members")
        return self


def validate_ports(cab) -> None:
    """Bind names and native readers to the cab's typed, protected fields."""
    kinds = {"fits": DatasetKind.FITS_IMAGE, "msv2": DatasetKind.MEASUREMENT_SET_V2}
    for contract in cab.scientific_contracts:
        for port in contract.ports.values():
            model = cab.outputs_model if contract.phase == "output" and port.field in cab.outputs_model.model_fields else cab.inputs_model
            if port.field not in model.model_fields:
                raise ValueError(f"{cab.name}: unknown scientific {contract.phase} field {port.field!r}")
            if port.reader == "xarray":
                continue
            shape = executable_dataset_fields(model).get(port.field)
            if shape is None or shape.is_list or shape.declaration.kind != kinds[port.reader]:
                raise ValueError(f"{cab.name}: {port.reader} reader requires a scalar {kinds[port.reader].value} field at {port.field!r}")


def wiring_conflict(producer, output: str, consumer, field: str) -> str | None:
    """Report a proven conflict only for the same native selection on an edge."""

    def schemas(scope, phase, field):
        for check in getattr(scope, "scientific_contracts", ()):
            if check.phase == phase:
                members = dict(check.compiled().members)
                for name, port in check.ports.items():
                    if port.field == field:
                        yield (port.reader, port.hdu, port.spw), members[name]

    for source, guarantee in schemas(producer, "output", output):
        for target, requirement in schemas(consumer, "input", field):
            if source == target and _same_locations(guarantee, requirement):
                compared = guarantee.feeds(requirement)
                if compared.status == "disjoint":
                    return compared.reason
    return None


def _same_locations(producer, consumer) -> bool:
    """feeds() compares roles at the same location; a dataset may offer other variables."""
    offered = {role.role: role for role in producer.roles}
    for role in consumer.roles:
        other = offered.get(role.role)
        if other is None:
            return False
        if hasattr(role, "keys"):
            if role.owner != getattr(other, "owner", None) or not isinstance(role.keys, str) or role.keys != getattr(other, "keys", None):
                return False
        elif not isinstance(role.source, str) or role.source != getattr(other, "source", None):
            return False
    return True


def check_scientific(cab, phase: str, inputs, outputs=None) -> None:
    """Read the declared views and require a completed ArrayPact validation."""
    from shinobi.scientific_views import open_scientific_view

    for contract in cab.scientific_contracts:
        if contract.phase != phase:
            continue
        with ExitStack() as stack:
            nodes = {}
            for name, port in contract.ports.items():
                value = getattr(outputs, port.field) if outputs is not None and port.field in type(outputs).model_fields else inputs[port.field]
                nodes[name] = stack.enter_context(open_scientific_view(value, port.reader, hdu=port.hdu, spw=port.spw))
            report = contract.compiled().match(**nodes).check_coordinates()
            if report.validation != "valid":
                raise DatasetLifecycleViolationError(f"{cab.name} {phase} contract: {report.explain()}")


def scientific_identity(cab) -> list:
    """Cache the exact requirements and reader implementations with the cab."""
    readers = {port.reader for check in cab.scientific_contracts for port in check.ports.values()}
    packages = {"arraypact", "xarray"}
    if "fits" in readers:
        packages.update(("fitstoolz", "astropy"))
    if "msv2" in readers:
        packages.add("python-casacore")
    return ["scientific-v1", [c.model_dump(mode="json") for c in cab.scientific_contracts], {p: version(p) for p in sorted(packages)}]


def _dataset_token(dataset):
    """Hash observed data, including the values behind a lazy array's task graph."""
    from dask import compute, delayed
    from dask.array import Array
    from dask.base import tokenize
    import xarray as xr

    if not isinstance(dataset, xr.Dataset):
        raise TypeError("the xarray scientific reader requires an xarray.Dataset")
    variables = []
    for name, variable in sorted(dataset.variables.items()):
        data = variable.data
        if isinstance(data, Array):
            # Reduce each chunk to a digest before gathering. Computing the
            # whole array here would put its full contents in the driver.
            digests = [delayed(tokenize)(block, ensure_deterministic=True) for block in data.to_delayed().flat]
            values = (data.dtype, data.chunks, compute(*digests))
        else:
            values = tokenize(data, ensure_deterministic=True)
        variables.append((name, variable.dims, variable.attrs, values))
    return tokenize(dataset.attrs, sorted(dataset.coords), variables, ensure_deterministic=True)


def scientific_inputs(scope, prepared, mutated_paths) -> list:
    """Add value evidence for inputs outside native FITS byte or writer lineage coverage."""
    from shinobi.scientific_views import open_scientific_view

    ports = {(port.field, port.reader, port.spw) for check in scope.scientific_contracts for port in check.ports.values() if port.field in prepared}
    reads = {access.field for access in scope.dataset_accesses if access.mode.value == "read"}
    parts = []
    for field, reader, spw in sorted(ports):
        if reader == "xarray":
            parts.append(["xarray-values", field, _dataset_token(prepared[field])])
        elif reader == "msv2" and (field not in mutated_paths or field in reads):
            # Casacore can replace values without changing file sizes, and a
            # synchronised dataset can preserve timestamps. Observe the row
            # actually named in the contract, including its frame and units.
            with open_scientific_view(prepared[field], reader, spw=spw) as view:
                parts.append(["msv2-spectral-window", field, spw, _dataset_token(view)])
    return parts
