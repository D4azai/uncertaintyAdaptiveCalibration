"""Issue a clean, pooled or SAC temperature from a source fit and a context batch."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import softmax

from benchmark.context import predict_temperature


def temperature(source, method, context):
    values = np.asarray(source["temperatures"], dtype=float)
    means = np.asarray(source["mean_confidences"], dtype=float)
    if (
        values.ndim != 1
        or means.shape != values.shape
        or not values.size
        or not np.isfinite(means).all()
        or np.any((means < 0) | (means > 1))
        or not np.all((values >= 0.05) & (values <= 20))
    ):
        raise ValueError("Invalid source surrogate library")
    if (
        context.ndim != 2
        or not context.size
        or context.shape[1] < 2
        or not np.isfinite(context).all()
    ):
        raise ValueError("Invalid context logits")
    if method == "clean":
        return float(values[0])
    if method == "pooled":
        return float(source["pooled_temperature"])
    if method != "sac":
        raise ValueError("Unknown method")
    target_mean = softmax(context, axis=1).max(axis=1).mean()
    return float(values[np.argmin(np.abs(means - target_mean))])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("context", type=Path, help="One unlabeled m by K .npy array")
    parser.add_argument("method", choices=("clean", "pooled", "sac"))
    args = parser.parse_args()
    source = json.loads(args.source.read_text())
    batch = np.load(args.context, allow_pickle=False)
    t = predict_temperature(lambda x: temperature(source, args.method, x), batch)
    print(
        json.dumps(
            {"method": args.method, "temperature": t, "context_size": len(batch)}
        )
    )
