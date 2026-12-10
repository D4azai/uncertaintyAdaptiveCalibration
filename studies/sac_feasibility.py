"""Run from the repository root with python -m studies.sac_feasibility."""
import csv
import sys

import numpy as np
from scipy.ndimage import gaussian_filter
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier

from experiment import evaluate, fit_temperature, predict_log_scores


def run(seed):
    images, labels = load_digits(return_X_y=True)
    images /= 16
    ids = np.arange(len(labels))
    train, held = train_test_split(ids, test_size=0.4, stratify=labels, random_state=seed)
    cal, dev = train_test_split(held, test_size=0.5, stratify=labels[held], random_state=seed)
    rng = np.random.default_rng(seed)
    dev = rng.permutation(dev)
    context, query = dev[:128], dev[128:]
    assert len(np.unique(np.concatenate([train, cal, context, query]))) == len(ids)
    model = MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=1000, random_state=seed)
    model.fit(images[train], labels[train])
    noise = rng.standard_normal(images[cal].shape)
    levels = np.linspace(0, 0.5, 6)
    scores = [predict_log_scores(model, np.clip(images[cal] + s * noise, 0, 1)) for s in levels]
    means = np.array([np.exp(z.max(axis=1)).mean() for z in scores])
    temperatures = [fit_temperature(z, labels[cal]) for z in scores]
    pooled = fit_temperature(np.vstack(scores), np.tile(labels[cal], len(scores)))
    for blur in (0, 0.6, 1.0):
        shifted = gaussian_filter(images.reshape(-1, 8, 8), sigma=(0, blur, blur)).reshape(-1, 64)
        ctx = predict_log_scores(model, shifted[context])
        query_scores = predict_log_scores(model, shifted[query])
        for size in (16, 32, 128):
            confidence = np.exp(ctx[:size].max(axis=1)).mean()
            selected = int(np.argmin(np.abs(means - confidence)))
            for method, temp in (("source", temperatures[0]), ("pooled", pooled),
                                 ("sac", temperatures[selected])):
                yield dict(seed=seed, blur=blur, context=size, method=method,
                           surrogate_sigma=levels[selected] if method == "sac" else "",
                           temperature=temp, query_count=len(query),
                           **evaluate(query_scores, labels[query], temp))


if __name__ == "__main__":
    rows = [row for seed in (17, 29, 43) for row in run(seed)]
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
