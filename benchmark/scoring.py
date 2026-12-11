"""Scorer-only access to target labels, aligned by original image ID."""

import numpy as np

from experiment import evaluate


def score(query_logits, query_ids, label_ids, labels, temperature):
    query_ids, label_ids, labels = map(np.asarray, (query_ids, label_ids, labels))
    z = np.asarray(query_logits, dtype=np.float64)
    if (
        z.ndim != 2
        or z.shape[1] < 2
        or not np.isfinite(z).all()
        or not 0.05 <= temperature <= 20
    ):
        raise ValueError("Invalid logits or temperature")
    if (
        query_ids.ndim != 1
        or label_ids.ndim != 1
        or labels.shape != label_ids.shape
        or query_ids.dtype.kind not in "iu"
        or label_ids.dtype.kind not in "iu"
        or labels.dtype.kind not in "iu"
        or np.any(labels < 0)
        or np.any(labels >= z.shape[1])
        or len(z) != len(query_ids)
        or not len(z)
        or len(np.unique(query_ids)) != len(query_ids)
        or len(np.unique(label_ids)) != len(label_ids)
    ):
        raise ValueError("Invalid image IDs or class labels")
    by_id = dict(zip(label_ids, labels))
    try:
        aligned = np.array([by_id[i] for i in query_ids])
    except KeyError as exc:
        raise ValueError("Missing labeled query image") from exc
    return evaluate(z, aligned, temperature)


if __name__ == "__main__":
    import argparse
    import json
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("queries", type=Path, help="NPZ with ids and logits")
    parser.add_argument("labels", type=Path, help="Scorer-only NPZ with ids and labels")
    parser.add_argument("decision", type=Path, help="JSON emitted by benchmark.deploy")
    args = parser.parse_args()
    t = json.loads(args.decision.read_text())["temperature"]
    with (
        np.load(args.queries, allow_pickle=False) as query,
        np.load(args.labels, allow_pickle=False) as target,
    ):
        print(
            json.dumps(
                score(query["logits"], query["ids"], target["ids"], target["labels"], t)
            )
        )
