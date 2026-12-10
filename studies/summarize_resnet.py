"""Summarize paired development scores using the cached logits."""

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.special import logsumexp, softmax

from studies.cifar_development import fit_scale, load_training


def summarize(directory, labels):
    with (directory / "scores.csv").open() as file:
        scores = list(csv.DictReader(file))
    if len(scores) != 1080:
        raise ValueError("Incomplete development score table")
    data = np.load(directory / "logits.npz", allow_pickle=False)
    query_ids = data["dev_ids"][512:]
    y = labels[query_ids]
    if len(np.unique(np.r_[data["cal_ids"], data["dev_ids"]])) != 2000:
        raise ValueError("Overlapping calibration and development images")
    context_rng = np.random.default_rng(43)
    contexts = [context_rng.permutation(512) for _ in range(20)]
    for source, target, levels in (
        ("noise", "blur", (0, 0.15, 0.3)),
        ("blur", "noise", (0, 1, 2)),
    ):
        library = [data[f"cal_{source}_{level}"] for level in levels]
        cal_labels = labels[data["cal_ids"]]
        means = [softmax(z, axis=1).max(axis=1).mean() for z in library]
        temperatures = [fit_scale(z, cal_labels) for z in library]
        pooled = fit_scale(np.vstack(library), np.tile(cal_labels, len(library)))
        for row in (r for r in scores if r["source"] == source):
            z = data[f"dev_{target}_{row['level']}"]
            context = contexts[int(row["repeat"])][: int(row["size"])]
            observed = softmax(z[context], axis=1).max(axis=1).mean()
            nearest = np.argmin(np.abs(np.asarray(means) - observed))
            expected = {
                "clean": temperatures[0],
                "pooled": pooled,
                "sac": temperatures[nearest],
            }
            np.testing.assert_allclose(
                float(row["temperature"]), expected[row["method"]]
            )
            if row["method"] == "sac" and float(row["selected"]) != levels[nearest]:
                raise ValueError("SAC selected an inconsistent surrogate")
    sample = np.random.default_rng(53).integers(len(y), size=(2000, len(y)))
    rows = []
    for source, target in (("noise", "blur"), ("blur", "noise")):
        for level in ("0", "1", "2") if target == "blur" else ("0", "0.15", "0.3"):
            selected = [
                row
                for row in scores
                if row["source"] == source
                and row["level"] == level
                and row["size"] == "128"
            ]
            z = data[f"dev_{target}_{level}"][512:]
            accuracy = (z.argmax(1) == y).mean()
            per_query = {}
            for method in ("clean", "pooled", "sac"):
                matches = [row for row in selected if row["method"] == method]
                if {int(row["repeat"]) for row in matches} != set(range(20)) or len(
                    matches
                ) != 20:
                    raise ValueError("Missing or duplicated context replicate")
                losses = []
                for row in matches:
                    scaled = z / float(row["temperature"])
                    loss = logsumexp(scaled, axis=1) - scaled[np.arange(len(y)), y]
                    np.testing.assert_allclose(
                        loss.mean(), float(row["nll"]), atol=1e-10
                    )
                    np.testing.assert_allclose(
                        accuracy, float(row["accuracy"]), atol=1e-10
                    )
                    losses.append(loss)
                per_query[method] = np.mean(losses, axis=0)
            delta = per_query["sac"] - per_query["pooled"]
            low, high = np.quantile(delta[sample].mean(1), [0.025, 0.975])
            rows.append(
                dict(
                    source=source,
                    target=target,
                    level=level,
                    accuracy=accuracy,
                    raw=(logsumexp(z, axis=1) - z[np.arange(len(y)), y]).mean(),
                    **{method: losses.mean() for method, losses in per_query.items()},
                    sac_minus_pooled=delta.mean(),
                    conditional_low=low,
                    conditional_high=high,
                )
            )
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    _, labels = load_training(args.archive)
    rows = summarize(args.directory, labels)
    with (args.directory / "summary.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
