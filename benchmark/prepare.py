"""Prepare label-free inputs from a frozen condition and the published test split."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from benchmark.context import context_draws, partition


def split_manifest(ids, manifest):
    for name, group in ids.items():
        if (
            group.dtype.kind not in "iu"
            or group.ndim != 1
            or not np.all((group >= 0) & (group < 10000))
        ):
            raise ValueError(f"Invalid test IDs in {name}")
        digest = hashlib.sha256(group.astype("<i4").tobytes()).hexdigest()
        if len(group) != manifest[name]["n"] or digest != manifest[name]["id_sha256"]:
            raise ValueError(f"Manifest mismatch for {name}")


def prepare(frozen, split, manifest, design, out):
    with np.load(split, allow_pickle=False) as data:
        role = {key: data[key] for key in ("test_context", "test_query")}
    split_manifest(role, manifest)
    with np.load(frozen, allow_pickle=False) as data:
        ctx, query = partition(
            data["logits"], data["ids"], role["test_context"], role["test_query"]
        )
    draws = context_draws(
        len(ctx), design["nested_sizes"], design["repeats"], design["context_seed"]
    )
    out.mkdir(parents=True, exist_ok=True)
    for repeat, by_size in enumerate(draws):
        for size, indices in by_size.items():
            name = f"context-{repeat:02d}-{size}"
            np.save(out / (name + ".npy"), ctx[indices], allow_pickle=False)
            np.save(
                out / (name + "-ids.npy"),
                role["test_context"][indices],
                allow_pickle=False,
            )
    np.savez(out / "queries.npz", ids=role["test_query"], logits=query)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frozen", type=Path)
    parser.add_argument("split", type=Path)
    parser.add_argument("out", type=Path, help="New empty directory for one condition")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Output must be a new directory")
    root = Path(__file__).resolve().parents[1]
    manifest = json.loads((root / "manifests/cifar10/splits.json").read_text())
    design = json.loads((root / "configs/cifar10c-design.json").read_text())
    import tempfile

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as draft:
        staged = Path(draft) / "prepared"
        prepare(args.frozen, args.split, manifest, design, staged)
        staged.rename(args.out)
