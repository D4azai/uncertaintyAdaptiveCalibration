"""Verified CIFAR-10 split manifest and CPU development comparator."""
import argparse
import csv
import hashlib
import json
import pickle
import tarfile
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp
from sklearn.neural_network import MLPClassifier
from threadpoolctl import threadpool_limits

from experiment import evaluate, predict_log_scores


ARCHIVE_MD5 = "c58f30108f718f92721af3b95e74349a"
BATCH_MD5 = (
    "c99cafc152244af753f735de768cd75f", "d4bba439e000b95fd0a9bffe97cbabec",
    "54ebc095f3ab1f0389bbae665268c751", "634d18415352ddfa80567beed471001a",
    "482c414d41f54cd18b22e5b47cb7c3cb",
)


def load_training(archive):
    images, labels = [], []
    with archive.open("rb") as stream:
        if hashlib.file_digest(stream, "md5").hexdigest() != ARCHIVE_MD5:
            raise ValueError("CIFAR-10 archive digest mismatch")
        stream.seek(0)
        with tarfile.open(fileobj=stream, mode="r:gz") as source:
            for number, digest in enumerate(BATCH_MD5, 1):
                raw = source.extractfile(f"cifar-10-batches-py/data_batch_{number}").read()
                if hashlib.md5(raw).hexdigest() != digest:
                    raise ValueError(f"Training batch {number} digest mismatch")
                batch = pickle.loads(raw, encoding="bytes")
                images.append(batch[b"data"].reshape(-1, 3, 32, 32))
                labels.extend(batch[b"labels"])
    return np.concatenate(images), np.array(labels)


def split_ids(labels):
    rng = np.random.Generator(np.random.PCG64(17))
    if len(labels) != 50000 or not np.array_equal(np.bincount(labels), [5000] * 10):
        raise ValueError("Expected 5000 training images per class")
    groups = np.stack([rng.permutation(np.flatnonzero(labels == k)) for k in range(10)])
    splits = {name: np.sort(groups[:, start:end].ravel()) for name, start, end in
              (("train", 0, 4000), ("calibration", 4000, 4500), ("development", 4500, 5000))}
    test_ids = np.random.Generator(np.random.PCG64(17)).permutation(10000)
    splits.update(test_context=test_ids[:2000], test_query=test_ids[2000:])
    return splits


def features(images):
    # Average non-overlapping 4x4 blocks before the CPU pilot classifier.
    return images.reshape(-1, 3, 8, 4, 8, 4).mean(axis=(3, 5)).reshape(-1, 192)


def fit_scale(scores, labels):
    observed = scores[np.arange(len(labels)), labels]
    def loss(beta):
        return (logsumexp(beta * scores, axis=1) - beta * observed).mean()
    result = minimize_scalar(loss, bounds=(0.05, 20), method="bounded")
    if not result.success:
        raise RuntimeError(result.message)
    return 1 / result.x


def compare(images, labels, splits, output):
    train, cal, dev = (splits[key] for key in ("train", "calibration", "development"))
    model = MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=40, random_state=17)
    model.fit(features(images[train]) / 255, labels[train])
    weights = {f"layer_{i}_{kind}": value for kind, values in
               (("weights", model.coefs_), ("bias", model.intercepts_)) for i, value in enumerate(values)}
    np.savez_compressed(output / "mlp_weights.npz", **weights)
    rng = np.random.default_rng(17)
    clean = images[cal].astype(np.float32) / 255
    noise = rng.standard_normal(clean.shape, dtype=np.float32)
    levels = (0, 0.1, 0.2, 0.3, 0.4, 0.5)
    library = [predict_log_scores(model, features(np.clip(clean + s * noise, 0, 1))) for s in levels]
    means = np.array([np.exp(z.max(axis=1)).mean() for z in library])
    temps = [fit_scale(z, labels[cal]) for z in library]
    pooled = fit_scale(np.vstack(library), np.tile(labels[cal], len(levels)))

    order = np.random.default_rng(29).permutation(len(dev))
    pool, query = order[:1000], order[1000:]
    context_rng = np.random.default_rng(43)
    contexts = [context_rng.choice(pool, 512, replace=False) for _ in range(20)]
    clean_dev = images[dev].astype(np.float32) / 255
    for blur in (0, 1, 2):
        filtered = gaussian_filter(clean_dev, (0, 0, blur, blur))
        scores = predict_log_scores(model, features(filtered))
        for repeat, context in enumerate(contexts):
            for size in (16, 32, 128, 512):
                conf = np.exp(scores[context[:size]].max(axis=1)).mean()
                index = np.abs(means - conf).argmin()
                for method, temp in (("source", temps[0]), ("pooled", pooled), ("sac", temps[index])):
                    yield dict(blur=blur, repeat=repeat, context=size, method=method,
                               selected_sigma=levels[index] if method == "sac" else "",
                               temperature=temp, **evaluate(scores[query], labels[dev[query]], temp))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--output", type=Path, default=Path("results/cifar_dev"))
    parser.add_argument("--splits-only", action="store_true")
    args = parser.parse_args()
    images, labels = load_training(args.archive)
    splits = split_ids(labels)
    args.output.mkdir(parents=True, exist_ok=True)
    for name, ids in splits.items():
        np.save(args.output / f"{name}.npy", ids.astype("<i4"), allow_pickle=False)
    roles = np.zeros(len(labels), dtype=np.uint8)
    roles[splits["calibration"]] = 1
    roles[splits["development"]] = 2
    test_order = np.concatenate([splits["test_context"], splits["test_query"]])
    np.savez_compressed(args.output / "ids.npz", train_role=roles, test_order=test_order.astype("<u2"))
    manifest = {name: {"n": len(ids), "id_sha256": hashlib.sha256(ids.astype("<i4").tobytes()).hexdigest()}
                for name, ids in splits.items()}
    (args.output / "splits.json").write_text(json.dumps(manifest, indent=2) + "\n")
    if not args.splits_only:
        with threadpool_limits(limits=2):
            rows = list(compare(images, labels, splits, args.output))
        with (args.output / "development.csv").open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
