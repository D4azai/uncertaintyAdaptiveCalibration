"""Development-only audit of ACE's temperature/logit ensemble at context size 128."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import softmax

from experiment import evaluate
from studies.cifar_development import load_training
from studies.longer_training import query_losses


def reference_temperature(logits, labels):
    """Minimize calibration NLL within the public implementation's T bounds."""

    def objective(beta):
        return query_losses(logits, labels, 1 / beta).mean()

    lo, hi = 1 / 3, 2.0
    fit = minimize_scalar(objective, bounds=(lo, hi), method="bounded")
    if not fit.success:
        raise RuntimeError(fit.message)
    beta = min((lo, fit.x, hi), key=objective)
    return 1 / beta


def difficult_set(logits, labels):
    """CIFAR paper setting d=9, with the public sampler's replacement policy."""
    correct = logits.argmax(1) == labels
    right, wrong = np.flatnonzero(correct), np.flatnonzero(~correct)
    if not len(right) or not len(wrong):
        raise ValueError("Both correct and incorrect calibration examples are required")
    rng = np.random.RandomState(333)
    if len(right) > len(wrong):
        right = rng.choice(right, len(wrong) // 9, replace=True)
    else:
        wrong = rng.choice(wrong, 9 * len(right), replace=True)
    chosen = rng.permutation(np.r_[right, wrong])
    return chosen


def run(directory, labels):
    with np.load(directory / "logits.npz", allow_pickle=False) as data:
        cal_ids, dev_ids = data["cal_ids"], data["dev_ids"]
        if len(np.unique(np.r_[cal_ids, dev_ids])) != 2000:
            raise ValueError(
                "Calibration and development IDs must be unique and disjoint"
            )
        cal = data["cal_noise_0"]
        cal_y = labels[cal_ids]
        hard = difficult_set(cal, cal_y)
        easy_t = reference_temperature(cal, cal_y)
        hard_t = reference_temperature(cal[hard], cal_y[hard])
        cal_conf = softmax(cal, axis=1).max(1).mean()
        rng = np.random.default_rng(43)
        contexts = [rng.permutation(512)[:128] for _ in range(20)]
        query_y = labels[dev_ids[512:]]
        rows = []
        for condition, key in (
            ("clean", "dev_noise_0"),
            ("noise-0.15", "dev_noise_0.15"),
            ("noise-0.30", "dev_noise_0.3"),
            ("blur-1", "dev_blur_1"),
            ("blur-2", "dev_blur_2"),
        ):
            z = data[key]
            conf = softmax(z[:512], axis=1).max(1)
            query = z[512:]
            source = evaluate(query, query_y, easy_t)
            for repeat, ctx in enumerate(contexts):
                alpha = conf[ctx].mean() / cal_conf
                effective_beta = alpha / easy_t + (1 - alpha) / hard_t
                ace = evaluate(query * effective_beta, query_y, 1)
                rows.append(
                    {
                        "condition": condition,
                        "repeat": repeat,
                        "alpha": alpha,
                        "effective_inverse_temperature": effective_beta,
                        "source_nll": source["nll"],
                        "ace_nll": ace["nll"],
                        "ace_minus_source_nll": ace["nll"] - source["nll"],
                        "source_ece": source["ece"],
                        "ace_ece": ace["ece"],
                        "source_brier": source["brier"],
                        "ace_brier": ace["brier"],
                        "source_accuracy": source["accuracy"],
                        "ace_accuracy": ace["accuracy"],
                    }
                )
        details = {
            "easy_temperature": easy_t,
            "hard_temperature": hard_t,
            "d": 9,
            "easy_n": len(cal),
            "hard_n": len(hard),
            "hard_unique_n": len(np.unique(hard)),
            "hard_correct_n": int((cal[hard].argmax(1) == cal_y[hard]).sum()),
            "calibration_mean_confidence": cal_conf,
            "n_query": len(query_y),
        }
    return rows, details


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("checkpoint_dir", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    _, labels = load_training(args.archive)
    rows, details = run(args.checkpoint_dir, labels)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "contexts.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    (args.output / "fit.json").write_text(json.dumps(details, indent=2) + "\n")
