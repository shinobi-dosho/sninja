"""Scientific requirements travel through graph, execution, freezing and reuse."""

import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel

from shinobi import FITSAccess, FITSImage, Recipe
from shinobi.cache import compute_cache_key
from shinobi.exceptions import DatasetLifecycleViolationError
from shinobi.graph import build_graph, RecipeGraphError
from shinobi.offload.bundle import ScopeSpec
from shinobi.scientific import ScientificContract
from shinobi.steps.schema import Cab

ap = pytest.importorskip("arraypact")
apr = pytest.importorskip("arraypact_radio")
xr = pytest.importorskip("xarray")


class File(BaseModel):
    image: FITSImage


class Empty(BaseModel):
    pass


class Control(BaseModel):
    band: Any


def band(observer="LSRK", source="nu"):
    @ap.dataset
    class Channels:
        frequency = apr.Frequency(source=source, observer=observer)

    return Channels


def requirement(phase, schema, *, reader="fits", field="image", **selection):
    bundle = ap.bundle(product=schema)
    return {"phase": phase, "bundle": json.loads(bundle.to_json()), "ports": {"product": {"field": field, "reader": reader, **selection}}}


def producer():
    return Cab(
        name="produce",
        command="true",
        inputs_model=File,
        outputs_model=File,
        fits_accesses=[FITSAccess(field="image", mode="write")],
        scientific_contracts=[requirement("output", band())],
    )


def test_graph_compares_same_selected_locations():
    pytest.importorskip("fitstoolz")
    make = producer()
    for schema, selector, conflict in [(band("BARY"), {}, True), (band("BARY"), {"hdu": 1}, False), (band("BARY", "other"), {}, False), (band(), {}, False)]:
        use = Cab(name="use", command="true", inputs_model=File, outputs_model=Empty, scientific_contracts=[requirement("input", schema, **selector)])
        recipe = Recipe(name="recipe", inputs_model=File, outputs_model=Empty)
        recipe.add_step("producer", make, image=recipe.inputs.image)
        recipe.add_step("consumer", use, image=recipe.outputs.producer.image)
        if conflict:
            with pytest.raises(RecipeGraphError, match=r"disjoint.*producer.image -> consumer.image"):
                build_graph(recipe)
        else:
            assert build_graph(recipe).deps[1] == {0}


def test_frozen_cab_semantics_round_trip():
    pytest.importorskip("fitstoolz")
    cab = producer()
    frozen = ScopeSpec.capture(cab)
    restored = type(frozen).model_validate_json(frozen.model_dump_json()).restore()
    assert restored.scientific_contracts == cab.scientific_contracts
    assert restored.fits_accesses == cab.fits_accesses


def test_bad_binding_rejected_before_execution():
    doc = requirement("input", band())
    doc["ports"]["another"] = doc["ports"].pop("product")
    with pytest.raises(ValueError, match="named ArrayPact bundle members"):
        ScientificContract.model_validate(doc)
    with pytest.raises(ValueError, match="scalar fits-image"):
        Cab(name="unprotected", command="true", inputs_model=Control, outputs_model=Empty, scientific_contracts=[requirement("input", band(), field="band")])


def test_in_memory_control_before_command_and_reuse(tmp_path, monkeypatch):
    from shinobi.steps.schema import ParamMeta

    monkeypatch.chdir(tmp_path)

    def cab(frame):
        return Cab(
            name="control",
            command="touch launched",
            inputs_model=Control,
            outputs_model=Empty,
            field_meta={"band": ParamMeta(pass_to_command=False)},
            scientific_contracts=[requirement("input", band(frame), reader="xarray", field="band")],
        )

    data = xr.Dataset(coords={"nu": ("channel", [100.0, 101.0], {"units": "MHz", "observer": "LSRK"})})
    good = cab("LSRK")
    assert good(band=data, cache=True).success
    assert Path("launched").is_file()
    assert good(band=data, cache=True).cached
    Path("launched").unlink()
    changed = cab("BARY")
    assert compute_cache_key(good, None, {"band": data}) != compute_cache_key(changed, None, {"band": data})
    with pytest.raises(DatasetLifecycleViolationError, match="input contract"):
        changed(band=data, cache=True)
    assert not Path("launched").exists()


def test_zero_exit_writer_rolls_back_after_output_check(tmp_path, monkeypatch):
    from astropy.io import fits
    from astropy.wcs import WCS
    import numpy as np
    from shinobi import pystep

    pytest.importorskip("fitstoolz")
    monkeypatch.chdir(tmp_path)
    wcs = WCS(naxis=3)
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN", "FREQ"]
    wcs.wcs.crval = [180.0, -30.0, 1.0e8]
    wcs.wcs.crpix = [1, 1, 1]
    wcs.wcs.cdelt = [-0.01, 0.01, 1.0e6]
    header = wcs.to_header()
    header["SPECSYS"] = "LSRK"
    image = tmp_path / "image.fits"
    fits.writeto(image, np.zeros((2, 2, 2), dtype="float32"), header)
    before = image.read_bytes()

    @pystep(fits_accesses=[FITSAccess(field="image", mode="write")], scientific_contracts=[requirement("output", band())])
    def change_frame(image: FITSImage) -> None:
        with fits.open(image, mode="update") as hdus:
            hdus[0].header["SPECSYS"] = "BARYCENT"

    with pytest.raises(DatasetLifecycleViolationError, match="output contract"):
        change_frame(image=image, cache_dir=str(tmp_path / "cache"))
    assert image.read_bytes() == before


def test_lazy_xarray_cache_observes_backing_values(tmp_path, monkeypatch):
    from dask import delayed
    import dask.array as da
    import numpy as np
    from shinobi.steps.schema import ParamMeta

    monkeypatch.chdir(tmp_path)
    path = tmp_path / "centres.npy"
    np.save(path, [100.0, 101.0])
    centres = da.from_delayed(delayed(np.load, pure=True)(str(path)), (2,), float)
    data = xr.Dataset(coords={"nu": ("channel", centres, {"units": "MHz", "observer": "LSRK"})})
    cab = Cab(
        name="lazy",
        command="true",
        inputs_model=Control,
        outputs_model=Empty,
        field_meta={"band": ParamMeta(pass_to_command=False)},
        scientific_contracts=[requirement("input", band(), reader="xarray", field="band")],
    )
    assert cab(band=data, cache=True).success
    assert cab(band=data, cache=True).cached
    np.save(path, [-1.0, 101.0])
    with pytest.raises(DatasetLifecycleViolationError, match="input contract"):
        cab(band=data, cache=True)
