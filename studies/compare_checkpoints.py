"""Compare primary and secondary strong-shift results across the matched ResNets."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.special import softmax


def compare(directories):
    reference_ids = None
    rows = []
    for directory in directories:
        metadata = json.loads((directory / "run.json").read_text())
        seed = metadata.get("init_seed", 17)  # Original pilot used a fixed seed.
        epoch = metadata["history"][-1]["epoch"]
        with (directory / "scores.csv").open() as file:
            scores = list(csv.DictReader(file))
        with (directory / "summary.csv").open() as file:
            summary = list(csv.DictReader(file))
        with np.load(directory / "logits.npz", allow_pickle=False) as logits:
            ids = (logits["cal_ids"], logits["dev_ids"])
            if reference_ids is None:
                reference_ids = ids
            else:
                for expected, current in zip(reference_ids, ids):
                    np.testing.assert_array_equal(current, expected)

            for source, target, strongest in (
                ("noise", "blur", "2"),
                ("blur", "noise", "0.3"),
            ):
                relevant = [
                    r
                    for r in summary
                    if r["source"] == source and r["target"] == target
                ]
                (clean,) = [r for r in relevant if r["level"] == "0"]
                (strong,) = [r for r in relevant if r["level"] == strongest]
                contexts = [
                    r
                    for r in scores
                    if r["source"] == source
                    and r["target"] == target
                    and r["level"] == strongest
                    and r["method"] == "sac"
                    and r["size"] == "128"
                ]
                if len(contexts) != 20 or {int(r["repeat"]) for r in contexts} != set(
                    range(20)
                ):
                    raise ValueError("Incomplete set of matched contexts")
                clean_conf = softmax(logits[f"cal_{source}_0"], axis=1).max(1).mean()
                target_conf = (
                    softmax(logits[f"dev_{target}_{strongest}"][:512], axis=1)
                    .max(1)
                    .mean()
                )
                rows.append(
                    {
                        "init_seed": seed,
                        "epoch": epoch,
                        "source": source,
                        "target": target,
                        "level": strongest,
                        "clean_selections": sum(
                            float(r["selected"]) == 0 for r in contexts
                        ),
                        "n_contexts": len(contexts),
                        "clean_cal_confidence": clean_conf,
                        "shift_pool_confidence": target_conf,
                        "clean_query_accuracy": clean["accuracy"],
                        "shift_query_accuracy": strong["accuracy"],
                        "sac": strong["sac"],
                        "pooled": strong["pooled"],
                        "sac_minus_pooled": strong["sac_minus_pooled"],
                        "conditional_low": strong["conditional_low"],
                        "conditional_high": strong["conditional_high"],
                    }
                )
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = compare(args.directories)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
