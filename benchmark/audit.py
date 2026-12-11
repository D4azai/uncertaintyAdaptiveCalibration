"""Replay a frozen development score table and independently reconcile its metrics."""

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.special import softmax
from sklearn.metrics import accuracy_score, log_loss

from benchmark.context import partition
from benchmark.scoring import score
from studies.cifar_development import load_training


def reference(logits, labels, temperature):
    p = softmax(logits / temperature, axis=1)
    predicted = p.argmax(axis=1)
    correct = predicted == labels
    conf = p.max(axis=1)
    bins = np.digitize(conf, np.arange(1, 15) / 15)
    ece = sum(
        abs(np.sum(correct[bins == b]) - np.sum(conf[bins == b])) for b in range(15)
    ) / len(p)
    # Brier identity: ||p - e_y||^2 = ||p||^2 - 2p_y + 1.
    return {
        "nll": log_loss(labels, p, labels=np.arange(p.shape[1])),
        "accuracy": accuracy_score(labels, predicted),
        "ece": ece,
        "brier": np.mean(np.sum(p * p, axis=1) - 2 * p[np.arange(len(p)), labels] + 1),
    }


def replay(directory, labels):
    with np.load(directory / "logits.npz", allow_pickle=False) as data:
        ids = data["dev_ids"]
        query_ids = ids[512:]
        with (directory / "scores.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        worst = 0.0
        for row in rows:
            t = float(row["temperature"])
            _, query = partition(
                data[f"dev_{row['target']}_{row['level']}"], ids, ids[:512], query_ids
            )
            recorded = score(
                query, query_ids, query_ids[::-1], labels[query_ids[::-1]], t
            )
            independent = reference(query, labels[query_ids], t)
            for key in independent:
                worst = max(
                    worst,
                    abs(recorded[key] - independent[key]),
                    abs(recorded[key] - float(row[key])),
                )
    if len(rows) != 1080 or worst > 1e-10:
        raise ValueError(f"Failed replay with {len(rows)} rows, maximum error {worst}")
    return len(rows), worst


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("directories", type=Path, nargs="+")
    args = parser.parse_args()
    _, labels = load_training(args.archive)
    for directory in args.directories:
        print(directory, *replay(directory, labels))
