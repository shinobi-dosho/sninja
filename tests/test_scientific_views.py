"""Check scientific readers against labelled arrays and real on-disk selections."""

import pytest

from shinobi.scientific_views import open_scientific_view


def test_borrowed_dataset_preserves_values_and_metadata():
    xr = pytest.importorskip("xarray")
    reference = xr.Dataset(coords={"nu": ("channel", [100.0], {"units": "MHz", "observer": "LSRK"})})
    with open_scientific_view(reference, "xarray") as view:
        assert view is reference
    with pytest.raises(TypeError, match="xarray.Dataset"), open_scientific_view(reference.nu, "xarray"):
        pass


def test_fits_selected_image_hdu_and_lazy_frequency_view(tmp_path, monkeypatch):
    reader = pytest.importorskip("fitstoolz.reader")
    import numpy as np
    from astropy.io import fits
    from astropy.wcs import WCS

    path = tmp_path / "cube.fits"
    wcs = WCS(naxis=3)
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN", "FREQ"]
    wcs.wcs.cunit = ["deg", "deg", "Hz"]
    wcs.wcs.crpix = [1, 1, 1]
    wcs.wcs.crval = [180, -30, 100e6]
    wcs.wcs.cdelt = [-0.01, 0.01, 1e6]
    header = wcs.to_header()
    header["SPECSYS"] = "BARYCENT"
    data = np.ones((2, 2, 2), dtype="float32")
    primary = fits.PrimaryHDU(data=data, header=header)
    header["CRVAL3"] = 120e6
    header["SPECSYS"] = "TOPOCENT"
    fits.HDUList([primary, fits.ImageHDU(data=data, header=header)]).writeto(path)
    monkeypatch.setattr(reader, "read_block", lambda **_: pytest.fail("Frequency inspection read an image block"))
    with open_scientific_view(path, "fits", hdu=1) as view:
        assert view.image.shape == (2, 2, 2)
        assert view.image.dims[0] == "channel"
        assert view.nu.dims == ("channel",)
        assert view.nu.attrs["units"] == "Hz"
        assert view.nu.attrs["observer"] == "TOPO"
        assert view.nu.values.tolist() == [120e6, 121e6]


def test_msv2_uses_linked_table_selected_row_and_declared_frame_column(tmp_path):
    tables = pytest.importorskip("casacore.tables")
    pytest.importorskip("xarray")
    path = tmp_path / "tiny.ms"
    with tables.default_ms(str(path)) as root:
        root.addcols(tables.maketabdesc([tables.makearrcoldesc("DATA", 0j, ndim=2)]))
        with tables.default_ms_subtable("SPECTRAL_WINDOW", str(path / "CUSTOM_WINDOWS")) as windows:
            root.putkeyword("SPECTRAL_WINDOW", windows)
            windows.addcols(tables.maketabdesc([tables.makescacoldesc("MY_FRAME", 0)]))
            info = windows.getcolkeywords("CHAN_FREQ")["MEASINFO"]
            info.update(VarRefCol="MY_FRAME", TabRefCodes=[42, 43], TabRefTypes=["LSRK", "BARY"])
            windows.putcolkeyword("CHAN_FREQ", "MEASINFO", info)
            windows.putcolkeyword("CHAN_FREQ", "QuantumUnits", ["MHz"])
            windows.addrows(2)
            for row in range(2):
                windows.putcell("CHAN_FREQ", row, [100.0, 101.0 + row])
                windows.putcell("NUM_CHAN", row, 2)
                windows.putcell("MY_FRAME", row, 42 + row)

    with open_scientific_view(path, "msv2", spw=1) as view:
        assert view.nu.values.tolist() == [100.0, 102.0]
        assert view.nu.dims == ("channel",)
        assert view.nu.attrs == {"units": "MHz", "observer": "BARY"}
    with pytest.raises(ValueError, match="out of range"), open_scientific_view(path, "msv2", spw=2):
        pass
    with pytest.raises(ValueError, match="MS_VERSION"), open_scientific_view(path / "CUSTOM_WINDOWS", "msv2"):
        pass
    with tables.table(f"{path}::SPECTRAL_WINDOW", readonly=False, ack=False) as windows:
        windows.putcell("NUM_CHAN", 1, 1)
    with pytest.raises(ValueError, match="NUM_CHAN"), open_scientific_view(path, "msv2", spw=1):
        pass


def test_cache_identity_reads_selected_ms_channel_values(tmp_path):
    import os
    from types import SimpleNamespace
    from shinobi.scientific import ScientificPort, scientific_inputs

    pytest.importorskip("dask.array")
    tables = pytest.importorskip("casacore.tables")
    path = tmp_path / "visibility.ms"
    with tables.default_ms(str(path)) as root:
        root.addcols(tables.maketabdesc([tables.makearrcoldesc("DATA", 0j, ndim=2)]))
    with tables.table(f"{path}::SPECTRAL_WINDOW", readonly=False, ack=False) as windows:
        windows.addrows(1)
        windows.putcell("NUM_CHAN", 0, 2)
        windows.putcell("CHAN_FREQ", 0, [100e6, 101e6])
        windows.putcell("MEAS_FREQ_REF", 0, 1)
    port = ScientificPort(field="ms", reader="msv2")
    scope = SimpleNamespace(scientific_contracts=[SimpleNamespace(ports={"product": port})], dataset_accesses=[])
    before = scientific_inputs(scope, {"ms": path}, set())
    timestamps = {file: file.stat() for file in path.rglob("*") if file.is_file()}
    with tables.table(f"{path}::SPECTRAL_WINDOW", readonly=False, ack=False) as windows:
        windows.putcell("CHAN_FREQ", 0, [100e6, 101.01e6])
    for file, stat in timestamps.items():
        assert file.stat().st_size == stat.st_size
        os.utime(file, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    assert scientific_inputs(scope, {"ms": path}, set()) != before
