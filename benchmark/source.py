"""Fit deployment statistics on balanced labeled source environments."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp, softmax


def fit_source(logits, labels, groups):
    z = np.asarray(logits, dtype=float)
    y, groups = np.asarray(labels), np.asarray(groups)
    if (
        z.ndim != 3
        or min(z.shape) < 1
        or z.shape[-1] < 2
        or not np.isfinite(z).all()
        or y.shape != (z.shape[1],)
        or y.dtype.kind not in "iu"
        or np.any(y < 0)
        or np.any(y >= z.shape[2])
        or groups.shape != (z.shape[0],)
    ):
        raise ValueError(
            "Expected E by N by K logits, N labels and E family identifiers"
        )
    _, inverse, counts = np.unique(groups, return_inverse=True, return_counts=True)
    weights = 1 / counts[inverse]
    weights /= weights.sum()
    selected = z[:, np.arange(len(y)), y]

    def fit(arr, truth, weight):
        def loss(b):
            return float(weight @ (logsumexp(b * arr, axis=2) - b * truth).mean(axis=1))

        opt = minimize_scalar(
            loss, bounds=(0.05, 20), method="bounded", options={"xatol": 1e-10}
        )
        if not opt.success:
            raise RuntimeError("Temperature fit failed")
        best = min((0.05, opt.x, 20.0), key=loss)
        return 1 / float(best)

    return {
        "mean_confidences": softmax(z, axis=2).max(axis=2).mean(axis=1).tolist(),
        "temperatures": [
            fit(z[k : k + 1], selected[k : k + 1], np.ones(1)) for k in range(len(z))
        ],
        "pooled_temperature": fit(z, selected, weights),
        "family_weights": weights.tolist(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "source",
        type=Path,
        help="NPZ containing logits (clean first), labels and groups",
    )
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with np.load(args.source, allow_pickle=False) as data:
        model = fit_source(data["logits"], data["labels"], data["groups"])
    args.output.write_text(json.dumps(model, indent=2) + "\n")
