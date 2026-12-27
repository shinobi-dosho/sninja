"""Physical acceptance for bounded WSClean placement on a shared workspace."""

import os
from pathlib import Path

from pydantic import BaseModel, Field

from shinobi import DatasetAccess, FITSImage, MSv2, ProductFamily, Recipe, ScatterSpec, SlurmPlacement, pystep
from shinobi.cabs import get


class Options(BaseModel):
    count: int = Field(default=2, ge=0)


class Fields(BaseModel):
    fields: list[str]


class Images(BaseModel):
    image: list[ProductFamily[FITSImage]]


@pystep(dataset_accesses=[DatasetAccess(field="ms", mode="read")], backend="native")
def discover(ms: MSv2, count: int) -> Fields:
    from casacore.tables import table

    with table(str(ms), readonly=True, ack=False) as view:
        fields = sorted(set(view.getcol("FIELD_ID").tolist()))
    return Fields(fields=[str(field) for field in fields[:count]])


wsclean = get("wsclean-readonly").model_copy(update={"image": os.environ["SHINOBI_BOUNDED_WSCLEAN_IMAGE"], "backend": "apptainer"})
ms = Path(os.environ["SHINOBI_BOUNDED_WSCLEAN_MS"])
capacity = int(os.environ.get("SHINOBI_BOUNDED_WSCLEAN_CAPACITY", "3"))
recipe = Recipe(name="bounded-wsclean", inputs_model=Options, outputs_model=Images, max_workers=2, cache=True)
recipe.add_step("discover", discover, ms=ms, count=recipe.inputs.count)
recipe.add_step(
    "image",
    wsclean,
    field=recipe.outputs.discover.fields,
    ms=[ms],
    prefix=[f"slot-{i}/image" for i in range(capacity)],
    temp_dir=[Path(f"slot-{i}/tmp") for i in range(capacity)],
    niter=0,
    size=[128, 128],
    scale="10arcsec",
    threads=2,
    scatter=ScatterSpec(fields=["field"], slot_fields=["prefix", "temp_dir"], max_count=capacity),
    placement=SlurmPlacement(
        sbatch_opts={"partition": os.environ.get("SHINOBI_BOUNDED_WSCLEAN_PARTITION", "dev"), "cpus-per-task": "2", "mem": "4G", "time": "00:10:00"}, max_parallel=2
    ),
)
recipe.set_output("image", recipe.outputs.image.image)
