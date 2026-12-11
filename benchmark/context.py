"""Construct label-free benchmark inputs in canonical image-ID order."""

import numpy as np


def partition(logits, ids, context_ids, query_ids):
    logits = np.asarray(logits, dtype=np.float64)
    ids, context_ids, query_ids = map(np.asarray, (ids, context_ids, query_ids))
    for group in (ids, context_ids, query_ids):
        if (
            group.ndim != 1
            or group.dtype.kind not in "iu"
            or not len(group)
            or len(np.unique(group)) != len(group)
        ):
            raise ValueError("Expected nonempty unique integer image IDs")
    if np.intersect1d(context_ids, query_ids).size:
        raise ValueError("Context and query share image IDs")
    if (
        logits.ndim != 2
        or logits.shape[0] != len(ids)
        or logits.shape[1] < 2
        or not np.isfinite(logits).all()
    ):
        raise ValueError("Invalid frozen logits")
    indices = {image_id: i for i, image_id in enumerate(ids)}
    try:
        return tuple(
            logits[[indices[i] for i in group]] for group in (context_ids, query_ids)
        )
    except KeyError as exc:
        raise ValueError("Partition contains unknown image IDs") from exc


def context_draws(pool_size, sizes=(16, 32, 128, 512), repeats=20, seed=43):
    if not sizes or min(sizes) < 1 or max(sizes) > pool_size or repeats < 1:
        raise ValueError("Invalid context sampling budget")
    rng = np.random.Generator(np.random.PCG64(seed))
    for _ in range(repeats):
        order = rng.permutation(pool_size)
        yield {size: order[:size] for size in sizes}


def predict_temperature(rule, context):
    """The deployed rule receives only unscaled context logits."""
    value = float(rule(context.copy()))
    if not 0.05 <= value <= 20:
        raise ValueError("Temperature outside the protocol bounds")
    return value
