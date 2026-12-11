"""Compare distinct initializations at the same epoch using shared query IDs."""

import argparse
import csv
import json
from pathlib import Path

from studies.cifar_development import load_training
from studies.longer_training import compare


def compare_seeds(reference, replication, labels):
    runs = [json.loads((p / "run.json").read_text()) for p in (reference, replication)]
    first, second = runs
    epoch = first["history"][-1]["epoch"]
    if (
        epoch != second["history"][-1]["epoch"]
        or first["init_seed"] == second["init_seed"]
    ):
        raise ValueError("Provide two distinct initializations at the same epoch")
    for key in (
        "device",
        "threads",
        "torch",
        "training_order_seed",
        "parameters",
        "n_query",
    ):
        if first[key] != second[key]:
            raise ValueError(f"Unmatched configuration: {key}")

    results = []
    for original in compare(reference, replication, labels):
        row = original.copy()
        stage = row.pop("stage")
        change = row.pop("change_from_earlier")
        seed = first["init_seed"] if stage == "earlier" else second["init_seed"]
        results.append(
            {
                "init_seed": seed,
                "epoch": epoch,
                "reference_seed": first["init_seed"],
                **row,
                "change_vs_reference_seed": change,
            }
        )
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("replication", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    _, labels = load_training(args.archive)
    rows = compare_seeds(args.reference, args.replication, labels)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
