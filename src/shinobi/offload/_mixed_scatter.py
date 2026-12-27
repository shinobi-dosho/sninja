"""Static footprints and runtime batch validation for bounded allocations."""

import hashlib
import json
import os
import stat
from functools import lru_cache
from pathlib import Path
from string import Formatter
from uuid import uuid4

from pydantic import BaseModel, ValidationError, create_model

from shinobi.dataset_access import DatasetFallback, DatasetMode, DatasetTable, dataset_workspace_accesses, resolve_scope_dataset_accesses, scope_has_dataset_contract
from shinobi.fits_access import scope_tree_has_fits_contract
from shinobi.graph import _wrangler_output_fields
from shinobi.offload._codec import BundleError
from shinobi.offload.bundle import ScopeSpec
from shinobi.offload.slurm import _require_static_write_declarations
from shinobi.ownership import _model_values, output_generation_store, ownership_registry, ownership_workspace
from shinobi.policies import build_argv
from shinobi.products import family_plans
from shinobi.steps.dispatch import _build_scatter_slices, _scatter_slot_values
from shinobi.storage import JsonFileStore
from shinobi.steps.schema import (
    Cab,
    Mutability,
    Recipe,
    _path_access_contributors,
    _resolved_product_patterns,
    mutated_path_fields,
    output_path_values,
    path_fields,
    path_input_modes,
    paths_overlap,
    product_pattern_issue,
    readonly_path_fields,
    validate_declared_writes,
    write_path_fields,
)


def _template_fields(template):
    for _, field, spec, _ in Formatter().parse(template):
        if field is not None:
            yield field.split(".", 1)[0].split("[", 1)[0]
            yield from _template_fields(spec)


def _footprint_fields(scope):
    outputs = path_fields(scope.outputs_model)
    affected = path_fields(scope.inputs_model) | outputs | write_path_fields(scope) | mutated_path_fields(scope)
    for template in (*scope.harvest, *scope.scratch):
        affected.update(_template_fields(template))
    families = [(name, read.family) for name, read in scope.derived_reads.items()]
    for name, meta in scope.field_meta.items():
        if name in outputs and isinstance(meta.implicit, str):
            affected.update(_template_fields(meta.implicit))
        if meta.family is not None:
            families.append((name, meta.family))
    for name, family in families:
        affected.update(_template_fields(family.root))
        for rule in family.rules:
            if rule.captures:
                raise BundleError(f"{scope.name}: bounded scatter requires finite product families ({name})")
            affected.update(set(_template_fields(rule.path)) - rule.axes.keys())
            affected.update(rule.when)
            affected.update(rule.when_set)
            for axis in rule.axes.values():
                affected.update(item for item in (axis.count_input, axis.values_input) if item is not None)
    return affected


def check_profile(ref, deferred):
    scope = ref.step
    if type(scope) is not Cab or ref.func is not None or scope_tree_has_fits_contract(scope):
        raise BundleError(f"{ref.name}: bounded allocation scatter requires an atomic cab with supported filesystem declarations")
    runtime_outputs = path_fields(scope.outputs_model) & (_wrangler_output_fields(scope) | {"returncode", "stdout", "stderr"})
    if runtime_outputs:
        raise BundleError(f"{ref.name}: bounded scatter cannot take path outputs from wranglers or backend streams: {', '.join(sorted(runtime_outputs))}")
    destinations = write_path_fields(scope)
    mutated = mutated_path_fields(scope)
    if mutated - destinations or any(scope.mutability_of(name) is Mutability.MUTABLE for name in mutated):
        raise BundleError(f"{ref.name}: bounded allocation scatter cannot mutate path inputs")
    for name in (path_fields(scope.inputs_model) | destinations) & scope.field_meta.keys():
        if scope.field_meta[name].implicit is not None:
            raise BundleError(f"{ref.name}: implicit argv values are unsupported on bounded scatter path input {name!r}")
    # Enforce the same closed model policy in ordinary and detached execution.
    ScopeSpec.capture(scope)
    unknown = deferred - scope.inputs_model.model_fields.keys()
    affected = _footprint_fields(scope) & deferred
    if unknown or affected:
        raise BundleError(f"{ref.name}: unresolved scatter inputs affect filesystem access: {', '.join(sorted(unknown | affected))}")
    if scope_has_dataset_contract(scope):
        declarations = scope.dataset_accesses
        if len(declarations) != 1:
            raise BundleError(f"{ref.name}: bounded dataset scatter requires one explicit, fixed, strict MSv2 read")
        read = declarations[0]
        if (
            read.mode is not DatasetMode.READ
            or read.table is not DatasetTable.MAIN
            or read.exclusive
            or read.root_field is not None
            or read.reservation is not None
            or read.selection is not None
            or read.columns is not None
            or read.field in ref.scatter.bound_fields
            or read.field not in readonly_path_fields(scope.inputs_model, scope.field_meta)
        ):
            raise BundleError(f"{ref.name}: bounded dataset scatter requires one explicit, fixed, strict MSv2 read")


@lru_cache(maxsize=128)
def _static_model(model, deferred):
    """Use the cab's ordinary validation for the fields that can be known."""
    return create_model(model.__name__, __config__=model.model_config, **{name: (field.annotation, field) for name, field in model.model_fields.items() if name not in deferred})


def _prepared(scope, values, deferred):
    if isinstance(values, BaseModel):
        return _model_values(values)
    if values.keys() - scope.inputs_model.model_fields.keys():
        raise BundleError(f"{scope.name}: dynamic cab parameters are unsupported in bounded allocation scatter")
    model = _static_model(scope.inputs_model, frozenset(deferred)) if deferred else scope.inputs_model
    try:
        return _model_values(model(**{name: value for name, value in values.items() if name not in deferred}))
    except ValidationError as exc:
        raise BundleError(f"{scope.name}: invalid scatter slice inputs: {exc}") from exc


def declared_image_paths(scope, workspace):
    """Collect local container image spellings from the whole declared graph."""
    if scope.image:
        path = workspace / Path(scope.image).expanduser()
        if path.is_file() or Path(scope.image).is_absolute():
            yield path
    if isinstance(scope, Recipe):
        for step in scope.steps:
            yield from declared_image_paths(step.step, workspace)


def effective_cache_paths(recipe, workspace, default, override=None):
    """Follow cache-directory inheritance across mixed units and their sub-DAGs."""

    def visit(scope, inherited, call_override=None):
        current = call_override or scope.cache_dir or inherited
        yield workspace / current
        if isinstance(scope, Recipe):
            for step in scope.steps:
                yield from visit(step.step, current)

    root = override or recipe.cache_dir or default
    paths = {workspace / root}
    for step in recipe.steps:
        paths.update(visit(step.step, root, override))
    return tuple(sorted(paths))


def overlaps_protected(path, protected):
    """Check both the named object and its resolved target."""
    return any(paths_overlap(path, item) or paths_overlap(path, item.resolve()) for item in protected)


def footprint(scope, values, workspace, *, deferred=frozenset(), closure_cache=None, images=(), metadata_paths=(), pending_path_checks=None):
    """Resolve every declared read and write, preserving both access modes."""
    from shinobi.derived import derived_reads

    prepared = _prepared(scope, values, deferred)
    destinations = write_path_fields(scope)
    for name, writable in path_input_modes(scope, prepared).items():
        if writable and name not in destinations:
            raise BundleError(f"{scope.name}: bounded scatter read {name!r} must be marked writable=False")
    _require_static_write_declarations(scope.name, scope, prepared, workspace=workspace)
    family_plans(scope, prepared, workspace)
    validate_declared_writes(scope, prepared, workspace, error_type=BundleError)
    if any(read.mutable for read in derived_reads(scope, prepared, workspace)):
        raise BundleError(f"{scope.name}: bounded scatter cannot overwrite a derived input")
    reads = resolve_scope_dataset_accesses(scope, prepared, workspace=workspace, unresolved_inputs=deferred, closure_cache=closure_cache)
    if scope_has_dataset_contract(scope) and (len(reads) != 1 or reads[0].writes or reads[0].fallback not in (None, DatasetFallback.UNKNOWN_COLUMNS)):
        raise BundleError(f"{scope.name}: bounded dataset scatter requires one concrete strict MSv2 closure")
    declared = [(path, write) for path, write, _, _ in _path_access_contributors(scope, prepared, workspace=workspace, canonical=False)]
    write_paths = {path for path, write in declared if write}
    for path in sorted(write_paths):
        _check_write_spelling(scope.name, path)
    accesses = {(path.resolve(), write) for path, write in declared}
    accesses.update(dataset_workspace_accesses(reads))
    accesses.update(image_accesses(images))
    protected = {path for path, write in accesses if not write}
    writes = {path for path, write in accesses if write}
    registry = ownership_registry()
    generations = output_generation_store(registry)
    authority = ownership_workspace(workspace, writes) if writes else workspace
    metadata = (workspace / ".shinobi", authority / ".shinobi", registry, JsonFileStore(registry).lock_path, generations.path, generations.lock_path, *metadata_paths)
    for path, write in declared:
        if write and (".shinobi" in path.parts or overlaps_protected(path, metadata)):
            raise BundleError(f"{scope.name}: scatter write {path} overlaps workflow metadata")
        if write and overlaps_protected(path, images):
            raise BundleError(f"{scope.name}: scatter write {path} overlaps a container image")
    for path in sorted(writes):
        if overlaps_protected(path, images):
            raise BundleError(f"{scope.name}: scatter write {path} overlaps a container image")
        if any(paths_overlap(path, item) for item in protected):
            raise BundleError(f"{scope.name}: scatter write {path} overlaps a read-only input or dataset closure")
        if ".shinobi" in path.parts or overlaps_protected(path, metadata):
            raise BundleError(f"{scope.name}: scatter write {path} overlaps workflow metadata")
    for source, pattern in _resolved_product_patterns(scope, prepared, workspace=workspace, include_candidates=False):
        issue = product_pattern_issue(pattern, workspace=workspace, resources=protected, resource_label="read-only input or dataset closure")
        if issue:
            raise BundleError(f"{scope.name}: {source} {issue}")
    if not deferred:
        build_argv(scope, prepared)
    if pending_path_checks is None:
        check_writable_paths(scope.name, write_paths)
    else:
        pending_path_checks.append((scope.name, write_paths))
    return tuple(sorted((str(path), write) for path, write in accesses))


def image_accesses(images):
    return tuple((path.resolve(), False) for path in images)


def capacity_slices(ref, known):
    """Build all potential footprints without inventing scientific inputs."""
    slots = _scatter_slot_values(ref, known)
    missing = set(ref.scatter.fields) - (known.keys() | ref.wiring.keys())
    if missing:
        raise BundleError(f"{ref.name}: no value supplied for scatter fields {', '.join(sorted(missing))}")
    zipped = {name: known[name] for name in ref.scatter.fields if name in known}
    if any(not isinstance(items, list) for items in zipped.values()):
        raise BundleError(f"{ref.name}: every known scatter field must be a list")
    lengths = {len(items) for items in zipped.values()}
    lengths.update(len(ref.wiring[name]) for name in ref.scatter.fields if isinstance(ref.wiring.get(name), list))
    if len(lengths) > 1:
        raise BundleError(f"{ref.name}: known scatter fields have different lengths")
    count = next(iter(lengths), ref.scatter.max_count)
    if count > ref.scatter.max_count:
        raise BundleError(f"{ref.name}: known scatter length {count} exceeds max_count {ref.scatter.max_count}")
    shared = {name: value for name, value in known.items() if name not in ref.scatter.bound_fields}
    return [{**shared, **{name: items[i] for name, items in (slots | zipped).items()}} for i in range(count)], not lengths


def validate_batch(ref, values, units, workspace, *, dynamic, images=(), cache_paths=()):
    """Validate all active inputs and compare each physical footprint."""
    slices = _build_scatter_slices(ref, values)
    if (not dynamic and len(slices) != len(units)) or len(slices) > len(units):
        raise BundleError(f"{ref.name}: realized scatter count disagrees with the frozen allocation")
    closure_cache = {}
    for unit, one in zip(units, slices):
        scope = ref.step.model_copy(update={"name": unit.name})
        accesses = footprint(scope, one, workspace, closure_cache=closure_cache, images=images, metadata_paths=cache_paths)
        if accesses != unit.accesses:
            raise BundleError(f"{unit.name}: realized scatter footprint changed after planning")
    return slices


class ScatterGuard:
    """Recheck one slot under its claim and fence reuse across write attempts."""

    def __init__(self, accesses, fence, images=(), cache_paths=()):
        self.accesses = accesses
        writes = {Path(path) for path, write in accesses if write}
        self.writes = tuple(sorted(path for path in writes if not writes.intersection(path.parents)))
        self.fence = fence
        self.images = images
        self.cache_paths = cache_paths
        self.generations = output_generation_store(ownership_registry())

    def verify(self, scope, inputs):
        self.fence()
        accesses = footprint(scope, inputs, Path.cwd(), images=self.images, metadata_paths=self.cache_paths)
        if accesses != self.accesses:
            raise BundleError(f"{scope.name}: scatter footprint changed under its ownership claim")

    def image_accesses(self):
        return image_accesses(self.images)

    def validate_products(self, scope, outputs, prepared, workspace, *, sandbox=None, capture=None):
        """Validate declared writes and products in the namespaces the cab used."""
        from shinobi.sandbox import _exclude_staged_read_targets, _harvest_matches, _relative_targets

        destinations = {workspace / path for _, path, _ in output_path_values(scope, outputs)}
        destinations.update(_harvest_matches(scope, prepared, workspace, absolute=True, relative=sandbox is None))
        writes = {path for path, write, _, _ in _path_access_contributors(scope, prepared, workspace=sandbox or workspace, canonical=False) if write}
        if sandbox is not None:
            targets = _relative_targets(scope, outputs, prepared, sandbox)
            _exclude_staged_read_targets(targets, capture, sandbox)
            staged_writes = {path for path in writes if path.is_relative_to(sandbox)}
            sources = staged_writes | {sandbox / relative for relative in targets}
            check_writable_paths(scope.name, sources, allowed=(sandbox,))
            destinations.update(workspace / path.relative_to(sandbox) for path in sources)
            writes.difference_update(staged_writes)
        check_writable_paths(scope.name, destinations | writes, allowed=self.writes, protected=(*self.cache_paths, *self.images))

    def _generation(self, data):
        overlaps = [(path, value) for path, value in sorted(data.items()) if any(paths_overlap(Path(path), write) for write in self.writes)]
        return hashlib.sha256(json.dumps(overlaps, separators=(",", ":")).encode()).hexdigest()

    def current_generation(self):
        return self._generation(self.generations.read()) if self.writes else None

    def begin_write(self):
        self.fence()
        if not self.writes:
            return None
        generation = str(uuid4())

        def replace(data):
            # An ancestor's new marker also invalidates each descendant.
            for path in list(data):
                if any(Path(path).is_relative_to(write) for write in self.writes):
                    del data[path]
            data.update({str(path): generation for path in self.writes})
            return self._generation(data)

        return self.generations.update(replace)


def _check_write_spelling(name, path):
    if ".." in path.parts:
        raise BundleError(f"{name}: scatter write path contains parent traversal ('..'): {path}")


def check_writable_paths(name, paths, *, allowed=None, protected=()):
    """Use the same lexical and filesystem rules for planned and actual writes."""
    seen = {}
    scanned = set()

    def check(entry, *, tree=None):
        if entry in seen:
            return seen[entry]
        try:
            info = entry.lstat()
        except FileNotFoundError:
            seen[entry] = None
            return None
        except OSError as exc:
            raise BundleError(f"{name}: cannot inspect scatter write path: {entry}: {exc}") from exc
        if stat.S_ISLNK(info.st_mode):
            detail = ""
            if tree is not None:
                try:
                    if not entry.resolve().is_relative_to(tree):
                        detail = f" (escaping symlink from {tree})"
                except (OSError, RuntimeError):
                    pass  # A link that cannot be resolved is still inadmissible.
            raise BundleError(f"{name}: scatter product contains a symlink: {entry}{detail}")
        if stat.S_ISREG(info.st_mode) and info.st_nlink > 1:
            raise BundleError(f"{name}: scatter product contains a hard-linked file: {entry}")
        if not (stat.S_ISDIR(info.st_mode) or stat.S_ISREG(info.st_mode)):
            raise BundleError(f"{name}: scatter product contains a special file: {entry}")
        seen[entry] = info
        return info

    def raise_unreadable(error):
        raise BundleError(f"{name}: cannot inspect scatter write tree: {error}") from error

    for path in sorted(paths):
        _check_write_spelling(name, path)
        if allowed is not None and not any(path.is_relative_to(root) for root in allowed):
            raise BundleError(f"{name}: scatter product is outside its frozen writable footprint: {path}")
        for parent in reversed(path.parents):
            check(parent)
        info = check(path)
        if overlaps_protected(path, protected):
            raise BundleError(f"{name}: scatter product overlaps a cache directory or a container image: {path}")
        if info is not None and stat.S_ISDIR(info.st_mode) and not scanned.intersection(path.parents):
            for parent, dirs, files in os.walk(path, onerror=raise_unreadable):
                for item in (*dirs, *files):
                    check(Path(parent) / item, tree=path)
            scanned.add(path)
