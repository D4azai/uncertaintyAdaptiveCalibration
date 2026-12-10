"""Paired epoch comparison and labeled-context temperature diagnostic."""

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.special import logsumexp, softmax

from studies.cifar_development import fit_scale, load_training


def query_losses(logits, labels, temperature):
    scaled = logits / temperature
    return logsumexp(scaled, axis=1) - scaled[np.arange(len(labels)), labels]


def measurements(directory, labels):
    with (directory / "scores.csv").open() as source:
        scores = list(csv.DictReader(source))
    rng = np.random.default_rng(43)
    contexts = [rng.permutation(512)[:128] for _ in range(20)]
    results = {}
    with np.load(directory / "logits.npz", allow_pickle=False) as data:
        ids = (data["cal_ids"], data["dev_ids"])
        if len(np.unique(np.concatenate(ids))) != 2000:
            raise ValueError("Expected 2,000 disjoint image IDs")
        context_y = labels[ids[1][:512]]
        query_y = labels[ids[1][512:]]
        clean = data["dev_noise_0"]
        clean_accuracy = (clean[512:].argmax(1) == query_y).mean()
        clean_pool = softmax(clean[:512], axis=1).max(1).mean()
        clean_cal = softmax(data["cal_noise_0"], axis=1).max(1).mean()
        for target, level in (("noise", "0.3"), ("blur", "2")):
            z = data[f"dev_{target}_{level}"]
            query = z[512:]
            pool_confidence = softmax(z[:512], axis=1).max(1).mean()
            accuracy = (query.argmax(1) == query_y).mean()
            losses = {}
            chosen_clean = 0
            for method in ("sac", "pooled"):
                selected = sorted(
                    (
                        row
                        for row in scores
                        if row["target"] == target
                        and row["level"] == level
                        and row["method"] == method
                        and row["size"] == "128"
                    ),
                    key=lambda row: int(row["repeat"]),
                )
                if [int(row["repeat"]) for row in selected] != list(range(20)):
                    raise ValueError("Expected one result for each context")
                losses[method] = np.mean(
                    [
                        query_losses(query, query_y, float(row["temperature"]))
                        for row in selected
                    ],
                    axis=0,
                )
                if method == "sac":
                    chosen_clean = sum(float(row["selected"]) == 0 for row in selected)
            reference = np.mean(
                [
                    query_losses(query, query_y, fit_scale(z[ctx], context_y[ctx]))
                    for ctx in contexts
                ],
                axis=0,
            )
            confidence_gap = pool_confidence - clean_cal
            drop = clean_accuracy - accuracy
            results[target] = (
                {
                    "clean_cal_conf": clean_cal,
                    "clean_pool_conf": clean_pool,
                    "shift_pool_conf": pool_confidence,
                    "conf_gap": confidence_gap,
                    "same_image_conf_gap": pool_confidence - clean_pool,
                    "clean_accuracy": clean_accuracy,
                    "shift_accuracy": accuracy,
                    "accuracy_drop": drop,
                    "matches_pilot_criterion": abs(confidence_gap) <= 0.05
                    and drop >= 0.20,
                    "clean_selections": chosen_clean,
                    "n_contexts": len(contexts),
                    "sac_nll": losses["sac"].mean(),
                    "pooled_nll": losses["pooled"].mean(),
                    "labeled_context_nll": reference.mean(),
                },
                losses["sac"] - losses["pooled"],
            )
    return ids, results


def compare(previous, later, labels):
    old_ids, old = measurements(previous, labels)
    new_ids, new = measurements(later, labels)
    for left, right in zip(old_ids, new_ids):
        np.testing.assert_array_equal(left, right)
    n = len(new_ids[1]) - 512
    bootstrap = np.random.default_rng(53).integers(n, size=(2000, n))
    rows = []
    for target in ("noise", "blur"):
        earlier = old[target][1]
        for stage, result in (("earlier", old), ("later", new)):
            metrics, penalty = result[target]
            change = penalty - earlier
            low, high = np.quantile(penalty[bootstrap].mean(1), [0.025, 0.975])
            change_low, change_high = np.quantile(
                change[bootstrap].mean(1), [0.025, 0.975]
            )
            rows.append(
                dict(
                    stage=stage,
                    target=target,
                    **metrics,
                    sac_minus_pooled=penalty.mean(),
                    conditional_low=low,
                    conditional_high=high,
                    change_from_earlier=change.mean(),
                    change_low=change_low,
                    change_high=change_high,
                )
            )
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("earlier", type=Path)
    parser.add_argument("later", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    _, labels = load_training(args.archive)
    rows = compare(args.earlier, args.later, labels)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
