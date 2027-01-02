"""Open labelled scientific inputs for ArrayPact while preserving native cab values."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from os import fspath
from typing import TYPE_CHECKING

from shinobi.datasets import inspect_measurement_set_v2

if TYPE_CHECKING:
    import xarray as xr


def _msv2_view(path: str, spw: int) -> xr.Dataset:
    import xarray as xr
    from casacore.tables import table

    descriptor = inspect_measurement_set_v2(path)
    if not descriptor.valid:
        raise ValueError(descriptor.message)
    # Casacore's :: syntax follows the root table keyword. The referenced
    # table need not occupy the conventional SPECTRAL_WINDOW directory.
    with table(f"{path}::SPECTRAL_WINDOW", readonly=True, ack=False) as windows:
        if not 0 <= spw < windows.nrows():
            raise ValueError(f"MSv2 spectral window {spw} is out of range")
        frequencies = windows.getcell("CHAN_FREQ", spw)
        if frequencies.shape != (windows.getcell("NUM_CHAN", spw),):
            raise ValueError(f"MSv2 spectral window {spw} CHAN_FREQ shape disagrees with NUM_CHAN")

        keywords = windows.getcolkeywords("CHAN_FREQ")
        (unit,) = keywords["QuantumUnits"]
        measure = keywords["MEASINFO"]
        if measure["type"].lower() != "frequency":
            raise ValueError("MSv2 CHAN_FREQ must declare a frequency measure")
        if "VarRefCol" in measure:
            frames = dict(zip(measure["TabRefCodes"], measure["TabRefTypes"], strict=True))
            code = windows.getcell(measure["VarRefCol"], spw)
            if code not in frames:
                raise ValueError(f"Unknown CHAN_FREQ frame code {code} for spectral window {spw}")
            frame = frames[code]
        else:
            frame = measure["Ref"]
    return xr.Dataset(coords={"nu": ("channel", frequencies, {"units": unit, "observer": frame})})


@contextmanager
def open_scientific_view(value: object, reader: str, *, hdu: int = 0, spw: int = 0) -> Iterator[xr.Dataset]:
    """Expose a borrowed Dataset or a frequency-labelled view of a native FITS HDU or MSv2 row."""
    if reader == "xarray":
        import xarray as xr

        if not isinstance(value, xr.Dataset):
            raise TypeError("The xarray scientific reader requires an xarray.Dataset")
        yield value
    elif reader == "fits":
        from fitstoolz.reader import FitsData

        if type(hdu) is not int or hdu < 0:
            raise ValueError("A FITS HDU index must be a nonnegative integer")
        with FitsData(fspath(value), hdu=hdu) as image:
            if image.spectral_coord != "FREQ":
                raise ValueError(f"FITS HDU {hdu} requires a frequency WCS axis")
            view = image.get_xds(chunks={}).to_dataset(name="image").rename({"FREQ": "nu", "spectral": "channel"})
            frame = image.header.get("SPECSYS")
            if frame:
                view.nu.attrs["observer"] = {"BARYCENT": "BARY", "TOPOCENT": "TOPO"}.get(frame, frame)
            yield view
    elif reader == "msv2":
        if type(spw) is not int or spw < 0:
            raise ValueError("An MSv2 spectral window index must be a nonnegative integer")
        yield _msv2_view(fspath(value), spw)
    else:
        raise ValueError(f"Unknown scientific reader {reader!r}")
