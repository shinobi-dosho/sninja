"""Bounded placement validates the whole active batch before science."""

import importlib
import json
from pathlib import Path
import shlex
import subprocess
import sys
from typing import Literal

from pydantic import BaseModel
import pytest

from shinobi import Cab, ProductFamily, Recipe, ScatterSpec, SlurmPlacement
from shinobi.config import AppConfig
from shinobi.offload._codec import BundleError
from shinobi.offload._mixed_scatter import validate_batch
from shinobi.offload.mixed import _latest, _load, _read_result, current_manifest, plan_mixed, prepare_mixed, freeze_mixed, submit_mixed
from shinobi.steps.schema import ParamMeta
from shinobi.products import FamilySpec
from tests.test_offload_mixed import invoke


_SOURCE = """from pydantic import BaseModel
from shinobi import pystep

class Values(BaseModel):
    values: list[str]

@pystep()
def discover(items: list[str]) -> Values:
    return Values(values=items.copy())
"""

_TOOL = """import argparse
import os
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument('--value')
parser.add_argument('--prefix')
parser.add_argument('--temp_dir')
args = parser.parse_args()
product = Path(args.prefix + '.txt')
if args.value in {'link-file', 'link-tree', 'extra-link'}:
    backing = Path(args.temp_dir).resolve() / 'payload'
    backing.write_text('fixture')
    if args.value == 'link-file':
        product.symlink_to(backing)
    elif args.value == 'link-tree':
        product.mkdir()
        (product / 'member').hardlink_to(backing)
    else:
        product.write_text(args.value)
        Path(args.prefix + '.extra').symlink_to(backing)
else:
    product.write_text(args.value)
    if args.value in {'scratch-link', 'scratch-special', 'write-link'}:
        temporary = Path(args.temp_dir)
        backing = temporary / 'payload'
        backing.write_text('fixture')
        if args.value == 'scratch-link':
            (temporary / 'member').symlink_to(backing.resolve())
        elif args.value == 'scratch-special':
            os.mkfifo(temporary / 'member')
        else:
            Path(args.prefix).symlink_to(backing.resolve())
if args.value == 'partial':
    raise SystemExit(5)
"""


class Inputs(BaseModel):
    values: list[str]


class CabInputs(BaseModel):
    value: Literal["a", "b", "partial", "link-file", "link-tree", "extra-link", "scratch-link", "scratch-special", "write-link"]
    prefix: str
    temp_dir: Path
    label: str | None = None
    channel_count: int = 1


class CabOutputs(BaseModel):
    path: Path


class RelativeScratchInputs(CabInputs):
    temp_dir: str


class WithFamily(CabOutputs):
    members: ProductFamily[Path]


class Outputs(BaseModel):
    path: list[Path]


@pytest.fixture
def bounded(tmp_path, monkeypatch, child_home):
    source = tmp_path / "source"
    source.mkdir()
    work = tmp_path / "work"
    work.mkdir()
    (source / "bounded_fixture.py").write_text(_SOURCE)
    tool = source / "tool.py"
    tool.write_text(_TOOL)
    monkeypatch.syspath_prepend(str(source))
    monkeypatch.chdir(work)
    monkeypatch.setenv("SHINOBI_OWNERSHIP_REGISTRY", str(tmp_path / "owners.json"))
    sys.modules.pop("bounded_fixture", None)
    discover = importlib.import_module("bounded_fixture").discover
    cab = Cab(
        name="writer",
        command=shlex.join([sys.executable, str(tool)]),
        backend="native",
        inputs_model=CabInputs,
        outputs_model=CabOutputs,
        scratch=["{temp_dir}/*"],
        field_meta={
            "path": ParamMeta(implicit="{prefix}.txt"),
            "prefix": ParamMeta(write_path=True),
            "temp_dir": ParamMeta(write_path=True),
            "label": ParamMeta(pass_to_command=False),
            "channel_count": ParamMeta(pass_to_command=False),
        },
    )
    recipe = Recipe(name="bounded", inputs_model=Inputs, outputs_model=Outputs, cache=True, max_workers=2)
    recipe.add_step("discover", discover, items=recipe.inputs.values)
    recipe.add_step(
        "write",
        cab,
        value=recipe.outputs.discover.values,
        prefix=[f"slot-{i}/out" for i in range(3)],
        temp_dir=[Path(f"slot-{i}/tmp") for i in range(3)],
        scatter=ScatterSpec(fields=["value"], slot_fields=["prefix", "temp_dir"], max_count=3),
        placement=SlurmPlacement(max_parallel=2),
    )
    recipe.set_output("path", recipe.outputs.write.path)
    config = AppConfig(backend={"default": "native"}, cache={"enabled": True}, sandbox={"enabled": False})
    yield recipe, config, source, work
    sys.modules.pop("bounded_fixture", None)


def _freeze(bounded, values):
    recipe, config, source, work = bounded
    return freeze_mixed(recipe, {"values": values}, config=config, workspace=work, code_roots=(source,))


def _child(directory, operation, step, task=None, *, ok=True):
    args = ["--step", str(step)]
    if task is not None:
        args.extend(("--task", str(task)))
    process = invoke(directory, operation, *args)
    assert (process.returncode == 0) == ok, process.stderr
    return process


def test_schema_and_static_count(bounded):
    assert ScatterSpec(fields=["value"]).model_dump(mode="json") == {"fields": ["value"]}
    assert ScatterSpec.model_validate({"fields": ("value",)}).fields == ["value"]
    for count in (0, -1, "3", True, 3.0):
        with pytest.raises(ValueError):
            ScatterSpec(fields=["value"], max_count=count)
    recipe, _, _, _ = bounded
    ref = recipe.steps[1]
    ref.wiring.clear()
    ref.params["value"] = ["a"]
    plan = plan_mixed(_freeze(bounded, []))
    assert plan.validated_scatter == (1,)
    assert not plan.dynamic_scatter
    assert len(plan.step_units(1)) == 1
    ref.params["temp_dir"].pop()
    with pytest.raises(ValueError, match="exactly 3"):
        _freeze(bounded, [])


@pytest.mark.parametrize("values", [[], ["a", "b"]])
def test_detached_activity_and_gather(bounded, values):
    recipe, config, _, work = bounded
    bundle = _freeze(bounded, values)
    plan = plan_mixed(bundle)
    assert plan.dynamic_scatter == (1,)
    assert len(plan.step_units(1)) == 3
    directory = prepare_mixed(bundle, submission_root=work / "submitted")
    _child(directory, "run", 0, 0)
    _child(directory, "gather", 0)
    _child(directory, "validate", 1)
    for task in reversed(range(3)):
        _child(directory, "run", 1, task)
        attempt = _latest(directory, f"unit-1-{task}").attempt_id
        terminal = json.loads((directory / "results" / str(attempt) / "final.json").read_text())
        assert terminal.get("scatter_inactive", False) == (task >= len(values))
        assert (work / f"slot-{task}/out.txt").exists() == (task < len(values))
    _child(directory, "gather", 1)
    _child(directory, "finalize", 1)
    frozen, execution = _load(directory)
    result = _read_result(directory, frozen, execution, "finalize")
    assert result.outputs.path == [Path(f"slot-{i}/out.txt") for i in range(len(values))]
    assert result.sub_results["write"].inputs.prefix == [f"slot-{i}/out" for i in range(len(values))]
    local = recipe(values=values, _config=config)
    assert local.outputs.path == result.outputs.path
    assert all(item.cached for item in (local.sub_results["write"].sub_results or {}).values())


@pytest.mark.parametrize("count", [0, 1])
def test_known_zip_companion_gives_an_exact_array(bounded, monkeypatch, count):
    recipe, _, _, work = bounded
    ref = recipe.steps[1]
    ref.scatter = ScatterSpec(fields=["value", "label"], slot_fields=ref.scatter.slot_fields, max_count=3)
    ref.params["label"] = ["known"] * count
    bundle = _freeze(bounded, ["a"] * count)
    plan = plan_mixed(bundle)
    assert not plan.dynamic_scatter
    assert len(plan.step_units(1)) == count
    directory = prepare_mixed(bundle, submission_root=work / "submitted")
    calls = {}

    def sbatch(argv, **kwargs):
        calls[Path(argv[-1]).stem] = (str(100 + len(calls)), argv)
        return subprocess.CompletedProcess(argv, 0, str(99 + len(calls)), "")

    monkeypatch.setattr("shinobi.offload.mixed.subprocess.run", sbatch)
    submit_mixed(directory)
    assert f"--dependency=afterok:{calls['gather-0'][0]}" in calls["validate-1"][1]
    if count:
        assert "--array=0-0%2" in (directory / "step-1.sbatch").read_text()
        assert f"--dependency=afterok:{calls['validate-1'][0]}" in calls["step-1"][1]
    else:
        assert "step-1" not in calls
        assert f"--dependency=afterok:{calls['validate-1'][0]}" in calls["gather-1"][1]


def test_entire_batch_must_validate_and_failure_has_a_manifest(bounded):
    _, _, _, work = bounded
    directory = prepare_mixed(_freeze(bounded, ["a", "invalid"]), submission_root=work / "submitted")
    _child(directory, "run", 0, 0)
    _child(directory, "gather", 0)
    assert "invalid scatter slice inputs" in _child(directory, "validate", 1, ok=False).stderr
    _child(directory, "run", 1, 0, ok=False)
    _child(directory, "gather", 1, ok=False)
    _child(directory, "finalize", 1, ok=False)
    assert current_manifest(directory).exists()
    assert not list(work.glob("slot-*"))


def test_requeued_validation_invalidates_existing_array_and_gather(bounded, monkeypatch):
    _, _, _, work = bounded
    directory = prepare_mixed(_freeze(bounded, ["a"]), submission_root=work / "submitted")
    _child(directory, "run", 0, 0)
    _child(directory, "gather", 0)
    _child(directory, "validate", 1)
    for task in range(3):
        _child(directory, "run", 1, task)
    _child(directory, "gather", 1)
    _child(directory, "finalize", 1)
    assert current_manifest(directory).exists()
    monkeypatch.setenv("SLURM_RESTART_COUNT", "1")
    _child(directory, "validate", 1)
    with pytest.raises(BundleError, match="superseded predecessor"):
        current_manifest(directory)
    assert "superseded predecessor" in _child(directory, "gather", 1, ok=False).stderr


def test_invalid_batch_does_not_write_and_failed_uncached_run_invalidates_old_entry(bounded):
    recipe, config, _, work = bounded
    with pytest.raises(ValueError, match="exceeds max_count"):
        recipe(values=["a"] * 4, _config=config)
    assert not list(work.glob("slot-*"))
    assert recipe(values=["a"], _config=config).outputs.path == [Path("slot-0/out.txt")]
    with pytest.raises(Exception, match="failed|returncode"):
        recipe(values=["partial"], _config=config, cache=False, cache_dir=str(work / "alternate-cache"))
    assert (work / "slot-0/out.txt").read_text() == "partial"
    assert recipe(values=[], _config=config).outputs.path == []
    assert (work / "slot-0/out.txt").read_text() == "partial"
    rerun = recipe(values=["a"], _config=config)
    assert not next(iter(rerun.sub_results["write"].sub_results.values())).cached
    assert (work / "slot-0/out.txt").read_text() == "a"


@pytest.mark.parametrize("mode", ["ordinary", "static-scatter"])
def test_other_owners_invalidate_overlapping_bounded_cache(bounded, mode):
    recipe, config, _, work = bounded
    ref = recipe.steps[1]
    output = work / "slot-0/out.txt"
    recipe(values=["a"], _config=config)
    if mode == "ordinary":
        failed = ref.step(value="partial", prefix="slot-0/out", temp_dir=Path("slot-0/tmp"), cache=False, _config=config)
        assert failed.returncode == 5
    else:
        other = Recipe(name="other", inputs_model=Inputs, outputs_model=Outputs)
        other.add_step(
            "write",
            ref.step,
            scatter=ScatterSpec(fields=["value", "prefix", "temp_dir"], max_count=3),
            placement=SlurmPlacement(),
            **{**ref.params, "value": ["partial", "a", "b"]},
        )
        other.set_output("path", other.outputs.write.path)
        with pytest.raises(Exception, match="failed|returncode"):
            other(values=[], _config=config, cache=False)
    assert output.read_text() == "partial"
    rerun = recipe(values=["a"], _config=config)
    assert not next(iter(rerun.sub_results["write"].sub_results.values())).cached
    assert output.read_text() == "a"


@pytest.mark.parametrize("relative", ["slot-0/out.txt", "slot-0/tmp/member"])
def test_declared_write_hardlinks_are_refused(bounded, relative):
    _, _, _, work = bounded
    file = work / relative
    file.parent.mkdir(parents=True)
    file.write_text("before")
    (work / "other").hardlink_to(file)
    with pytest.raises(BundleError, match="hard-linked file"):
        _freeze(bounded, ["a"])
    assert file.read_text() == "before"


@pytest.mark.parametrize("kind", ["hard-linked file", "symlink", "special file"])
def test_worker_rechecks_writable_trees_after_batch_validation(bounded, kind):
    import os

    _, _, _, work = bounded
    directory = prepare_mixed(_freeze(bounded, ["a"]), submission_root=work / "submitted")
    _child(directory, "run", 0, 0)
    _child(directory, "gather", 0)
    _child(directory, "validate", 1)
    output = work / "slot-0/out.txt"
    output.parent.mkdir()
    output.write_text("before")
    if kind == "hard-linked file":
        (work / "other").hardlink_to(output)
    else:
        temp = work / "slot-0/tmp"
        temp.mkdir()
        if kind == "symlink":
            (temp / "member").symlink_to(output)
        else:
            os.mkfifo(temp / "member")
    assert kind in _child(directory, "run", 1, 0, ok=False).stderr
    assert output.read_text() == "before"


def test_container_image_target_is_protected_locally_and_when_compiled(bounded):
    recipe, config, _, work = bounded
    image = work / "slot-0/out.txt"
    image.parent.mkdir()
    image.write_text("fixture")
    (work / "image-link.sif").symlink_to(image)
    recipe.steps[1].step.image = str(work / "image-link.sif")
    with pytest.raises(BundleError, match="container image"):
        _freeze(bounded, ["a"])
    with pytest.raises(BundleError, match="container image"):
        recipe(values=["a"], _config=config)


@pytest.mark.parametrize("filename", ["owners.json.lock", "owners.json.scatter-generations.lock", "external/.shinobi/workspace-owner.json.lock"])
def test_ownership_metadata_is_protected(bounded, filename):
    recipe, _, _, work = bounded
    target = work.parent / filename
    (work.parent / "external").mkdir()
    ref = recipe.steps[1]
    ref.step.field_meta["path"] = ParamMeta(implicit="{prefix}")
    ref.params["prefix"][0] = str(target)
    ref.params["temp_dir"][0] = target.parent / "tmp"
    with pytest.raises(BundleError, match="workflow metadata"):
        _freeze(bounded, ["a"])


def test_path_wrangler_cannot_replace_a_declared_destination(bounded):
    recipe, _, _, _ = bounded
    recipe.steps[1].step.wranglers = {r"(?P<path>.+)": ["PARSE_OUTPUT:path:str"]}
    with pytest.raises(BundleError, match="path outputs from wranglers"):
        _freeze(bounded, ["a"])


@pytest.mark.parametrize("nested", [False, True])
def test_declared_writes_cannot_overlap_another_effective_cache_directory(bounded, nested):
    recipe, config, _, work = bounded
    cache = str(work / "slot-0/tmp" / "other-cache")
    discovery = recipe.steps[0]
    if nested:
        branch = Recipe(name="branch", inputs_model=Inputs, outputs_model=discovery.step.outputs_model)
        cached_leaf = discovery.model_copy(update={"step": discovery.step.model_copy(update={"cache_dir": cache})})
        branch.add_step("leaf", cached_leaf, items=branch.inputs.values)
        branch.set_output("values", branch.outputs.leaf.values)
        recipe.add_step("branch", branch, values=recipe.inputs.values)
    else:
        discovery.step.cache_dir = cache
    with pytest.raises(BundleError, match="workflow metadata|cache directory"):
        _freeze(bounded, ["a"])
    with pytest.raises(BundleError, match="workflow metadata|cache directory"):
        recipe(values=["a"], _config=config)
    assert not (work / "slot-0").exists()


@pytest.mark.parametrize("sandbox", [False, True])
@pytest.mark.parametrize("value", ["link-file", "link-tree", "extra-link"])
def test_link_bearing_products_are_not_published(bounded, sandbox, value):
    from shinobi.cache import get_cache_manifest

    recipe, config, _, work = bounded
    if value == "extra-link":
        recipe.steps[1].step.harvest = ["{prefix}.extra"]
    with pytest.raises(BundleError, match="scatter product contains a (symlink|hard-linked file)"):
        recipe(values=[value], _config=config, sandbox=sandbox)
    if sandbox:
        assert not (work / "slot-0/out.txt").exists()
        assert not (work / "slot-0/out.extra").is_symlink()
    assert get_cache_manifest(config.cache.dir).entry("bounded.write[0]") is None


def test_products_are_rechecked_after_harvest_before_caching(bounded, monkeypatch):
    from shinobi.cache import get_cache_manifest
    from shinobi.steps import dispatch

    recipe, config, _, work = bounded
    harvest = dispatch.harvest_outputs

    def linked_after_move(*args, **kwargs):
        moved = harvest(*args, **kwargs)
        (work / "slot-0/another-name").hardlink_to(work / "slot-0/out.txt")
        return moved

    monkeypatch.setattr(dispatch, "harvest_outputs", linked_after_move)
    with pytest.raises(BundleError, match="scatter product contains a hard-linked file"):
        recipe(values=["a"], _config=config, sandbox=True)
    assert get_cache_manifest(config.cache.dir).entry("bounded.write[0]") is None


@pytest.mark.parametrize("sandbox", [False, True])
@pytest.mark.parametrize("value", ["scratch-link", "scratch-special", "write-link"])
def test_scratch_and_explicit_write_paths_are_verified_without_harvesting(bounded, sandbox, value):
    from shinobi.cache import get_cache_manifest

    recipe, config, _, work = bounded
    ref = recipe.steps[1]
    if sandbox:
        # A string-valued write target stays relative to the sandbox. The
        # ordinary Path input in the fixture targets the workspace directly.
        ref.step = ref.step.model_copy(update={"inputs_model": RelativeScratchInputs})
        ref.params["temp_dir"] = list(map(str, ref.params["temp_dir"]))
    with pytest.raises(BundleError, match="scatter product contains a (symlink|special file)"):
        recipe(values=[value], _config=config, sandbox=sandbox)
    if sandbox:
        assert not (work / "slot-0/out.txt").exists()
    assert get_cache_manifest(config.cache.dir).entry("bounded.write[0]") is None


@pytest.mark.parametrize("case", ["traversal", "symlink-parent", "preexisting-symlink", "preexisting-special"])
def test_inadmissible_write_paths_fail_during_planning(bounded, case):
    import os

    recipe, config, _, work = bounded
    ref = recipe.steps[1]
    if case == "traversal":
        ref.params["prefix"][0] = "slot-0/../slot-0/out"
        diagnostic = "parent traversal"
    elif case == "symlink-parent":
        (work / "target").mkdir()
        (work / "slot-0").symlink_to(work / "target", target_is_directory=True)
        diagnostic = "symlink"
    else:
        temp = work / "slot-0/tmp"
        temp.mkdir(parents=True)
        if case == "preexisting-symlink":
            backing = temp / "regular"
            backing.write_text("fixture")
            (temp / "member").symlink_to(backing)
            diagnostic = "symlink"
        else:
            os.mkfifo(temp / "member")
            diagnostic = "special file"
    with pytest.raises(BundleError, match=diagnostic):
        _freeze(bounded, ["a"])
    with pytest.raises(BundleError, match=diagnostic):
        recipe(values=["a"], _config=config)
    assert not (work / "slot-0/out.txt").exists()


def test_aliasing_rejected_before_submission(bounded):
    recipe, _, _, work = bounded
    ref = recipe.steps[1]
    (work / "slot-0").mkdir()
    (work / "slot-1").symlink_to(work / "slot-0", target_is_directory=True)
    ref.params["prefix"][1] = "slot-1/alias"
    with pytest.raises(BundleError, match="overlap"):
        _freeze(bounded, ["a", "b"])


def test_escaping_scratch_symlink_and_runtime_write_dependency_refused(bounded):
    recipe, _, _, work = bounded
    temp = work / "slot-0/tmp"
    temp.mkdir(parents=True)
    (temp / "alias").symlink_to(work / "slot-1", target_is_directory=True)
    with pytest.raises(BundleError, match="escaping symlink"):
        _freeze(bounded, ["a", "b"])
    (temp / "alias").unlink()
    recipe.steps[1].step.scratch = ["{temp_dir}/{value}/*"]
    with pytest.raises(BundleError, match="affect filesystem access: value"):
        _freeze(bounded, ["a", "b"])


def test_finite_family_candidates_are_checked_even_with_an_unchanged_harvest_directory(bounded):
    recipe, _, _, work = bounded
    ref = recipe.steps[1]
    family = FamilySpec.model_validate(
        {
            "coordinates": {"channel": "int"},
            "rules": [{"path": "{prefix}{channel}.data", "axes": {"channel": {"count_input": "channel_count", "suffix": "-{index}"}}}],
        }
    )
    ref.step = ref.step.model_copy(update={"outputs_model": WithFamily, "harvest": ["{prefix}-*.data"], "field_meta": {**ref.step.field_meta, "members": ParamMeta(family=family)}})
    plan = plan_mixed(_freeze(bounded, ["a"]))
    slots = plan.step_units(1)
    assert (str(work / "slot-0"), True) in slots[0].accesses
    assert (str(work / "slot-0/out-0.data"), True) in slots[0].accesses
    with pytest.raises(BundleError, match="realized scatter footprint changed"):
        validate_batch(ref, {**ref.params, "value": ["a"], "channel_count": 2}, slots, work, dynamic=True)
