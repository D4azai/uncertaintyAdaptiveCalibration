"""Compare uncalibrated and temperature-scaled predictions under Gaussian noise."""

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier


def predict_log_scores(model, inputs):
    # Log probabilities are equivalent to logits up to a per-example constant.
    return np.log(np.maximum(model.predict_proba(inputs), np.finfo(float).tiny))


def fit_temperature(log_scores, labels):
    rows = np.arange(labels.size)

    def objective(log_temperature):
        log_probs = log_softmax(log_scores / np.exp(log_temperature), axis=1)
        return -log_probs[rows, labels].mean()

    result = minimize_scalar(objective, bounds=(-4, 4), method="bounded")
    if not result.success:
        raise RuntimeError(f"Temperature fit failed: {result.message}")
    return float(np.exp(result.x))


def evaluate(log_scores, labels, temperature):
    log_probs = log_softmax(log_scores / temperature, axis=1)
    probabilities = np.exp(log_probs)
    predictions = log_probs.argmax(axis=1)
    correct = predictions == labels
    confidence = probabilities.max(axis=1)
    targets = np.eye(probabilities.shape[1])[labels]

    # Use 15 equal-width confidence bins, including confidence 1 in the last.
    bin_ids = np.minimum((15 * confidence).astype(int), 14)
    confidence_gap = confidence - correct
    ece = np.abs(np.bincount(bin_ids, weights=confidence_gap)).sum() / labels.size
    return {
        "accuracy": correct.mean(),
        "nll": -log_probs[np.arange(labels.size), labels].mean(),
        "brier": np.square(probabilities - targets).sum(axis=1).mean(),
        "ece": ece,
    }


def run(seed):
    inputs, labels = load_digits(return_X_y=True)
    inputs = inputs / 16.0
    train_x, held_x, train_y, held_y = train_test_split(
        inputs, labels, test_size=0.4, stratify=labels, random_state=seed
    )
    calibration_x, test_x, calibration_y, test_y = train_test_split(
        held_x, held_y, test_size=0.5, stratify=held_y, random_state=seed
    )
    model = MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=1000, random_state=seed)
    model.fit(train_x, train_y)

    temperature = fit_temperature(predict_log_scores(model, calibration_x), calibration_y)
    noise = np.random.default_rng(seed).standard_normal(test_x.shape)
    methods = (("uncalibrated", 1.0), ("clean_temperature", temperature))

    for sigma in (0.0, 0.1, 0.2, 0.3, 0.4):
        shifted = np.clip(test_x + sigma * noise, 0.0, 1.0)
        log_scores = predict_log_scores(model, shifted)
        for method, scale in methods:
            yield {
                "seed": seed,
                "sigma": sigma,
                "method": method,
                "temperature": scale,
                "n_test": test_y.size,
                **evaluate(log_scores, test_y, scale),
            }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--output", type=Path, default=Path("results/baseline.csv"))
    args = parser.parse_args()
    if any(seed < 0 or seed >= 2**32 for seed in args.seeds):
        parser.error("each seed must be between 0 and 2**32 - 1")
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("provide each seed once")

    rows = [row for seed in args.seeds for row in run(seed)]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} evaluations to {args.output}")


if __name__ == "__main__":
    main()
