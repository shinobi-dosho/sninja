"""Check a bounded WSClean Slurm run from a fresh driver process."""

import argparse
import hashlib
import json
from pathlib import Path

from shinobi.offload.mixed import _CurrentEvidence, _load, _read_result, current_manifest, mixed_status


def digests(root, entries):
    result = {}
    for path in sorted(entries):
        with path.open("rb") as stream:
            result[str(path.relative_to(root))] = hashlib.file_digest(stream, "sha256").hexdigest()
    return result


def ms_files(ms):
    entries = [path for path in ms.rglob("*") if path.name != "table.lock" and path.is_file()]
    if not entries or any(path.is_symlink() for path in ms.rglob("*")):
        raise ValueError("the qualification requires a non-empty, self-contained MS")
    return digests(ms, entries)


def check(args):
    from astropy.io import fits

    directory = args.submission.resolve()
    bundle, execution = _load(directory)
    workspace = Path(bundle.workspace)
    ms = args.ms.resolve()
    if ms_files(ms) != json.loads(args.baseline.read_text()):
        raise ValueError("scientific MS files changed")
    handle = json.loads((directory / "handle.json").read_text())
    scheduler = mixed_status(handle)
    if scheduler.exit_code != 0:
        raise ValueError(f"scheduler or attempt chain is not committed: {scheduler.detail}")
    manifest = current_manifest(directory)
    evidence = _CurrentEvidence(directory, bundle, execution)
    _, validation = evidence.read("validate-1")
    if evidence.batches[1].count != args.count:
        raise ValueError("validation recorded the wrong number of slices")
    result = _read_result(directory, bundle, execution, "finalize")
    if len(result.outputs.image) != args.count:
        raise ValueError("gathered image families do not match the validated count")
    records = {}
    validated_slots = execution.plan.step_units(1)
    for index, _ in enumerate(validated_slots):
        operation = f"unit-1-{index}"
        _, record = evidence.read(operation)
        inactive = index >= args.count
        expected = {"skipped"} if inactive else {"cached"} if args.cached else {"cached", "succeeded"}
        if record.scatter_inactive != inactive or record.state not in expected or record.source_attempts != {"validate-1": validation.attempt_id}:
            raise ValueError(f"{operation}: unexpected terminal evidence")
        records[operation] = record.state
        if not inactive:
            slot = workspace / f"slot-{index}"
            image = result.outputs.image[index]
            members = {(workspace / member.value).resolve() for member in image.members}
            if not image.resolved or slot / "image-image.fits" not in members:
                raise ValueError(f"{operation}: gathered family is missing its primary image")
            if any(not path.is_relative_to(slot) for path in members):
                raise ValueError(f"{operation}: image escaped its frozen slot")
    evidence.fence()

    products = digests(workspace, workspace.glob("slot-*/*.fits"))
    if args.previous:
        previous = json.loads(args.previous.read_text())["products"]
        if products != previous:
            raise ValueError("cache reuse or inactive slots changed existing FITS files")
    for index, _ in enumerate(validated_slots):
        slot = workspace / f"slot-{index}"
        if index >= args.count:
            if not args.previous and slot.exists():
                raise ValueError(f"inactive slot created files: {slot}")
            continue
        expected_products = {f"slot-{index}/image-image.fits", f"slot-{index}/image-dirty.fits"}
        if not expected_products <= products.keys():
            raise ValueError(f"{slot} did not emit its imaging products")
    for name in products:
        with fits.open(workspace / name, checksum=True) as hdus:
            hdus.verify("exception")
            if hdus[0].data.shape[-2:] != (128, 128):
                raise ValueError(f"unexpected image shape: {name}")
    return {"submission": str(directory), "manifest": str(manifest), "count": args.count, "jobs": handle["jobs"], "records": records, "products": products}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="operation", required=True)
    snapshot = commands.add_parser("snapshot", help="record scientific MS file digests before running")
    snapshot.add_argument("--ms", type=Path, required=True)
    verify = commands.add_parser("check", help="check scheduler, terminal records, FITS and preserved MS files")
    verify.add_argument("--submission", type=Path, required=True)
    verify.add_argument("--ms", type=Path, required=True)
    verify.add_argument("--baseline", type=Path, required=True)
    verify.add_argument("--count", type=int, required=True)
    verify.add_argument("--cached", action="store_true", help="require cache hits for all active tasks")
    verify.add_argument("--previous", type=Path, help="compare the FITS files with a previous check, including inactive slots")
    args = parser.parse_args()
    data = ms_files(args.ms.resolve()) if args.operation == "snapshot" else check(args)
    print(json.dumps(data, indent=2))  # noqa: T201 -- qualification evidence on stdout


if __name__ == "__main__":
    main()
