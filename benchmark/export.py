"""Export one CIFAR-10-C condition without opening target labels."""

import argparse
import hashlib
import json
import os
import tarfile
import tempfile
from pathlib import Path

import numpy as np
import torch

from benchmark.cifar10c import CORRUPTIONS, MD5, image_batches, verify
from studies.resnet_development import infer, resnet18


def export_condition(model, batches, output, metadata):
    ids, logits = [], []
    for batch_ids, images in batches:
        arr = np.ascontiguousarray(images.transpose(0, 3, 1, 2), dtype=np.float32) / 255
        ids.append(batch_ids)
        logits.append(infer(model, arr, torch.device("cpu")))
    rows = np.concatenate(ids)
    z = np.concatenate(logits)
    if (
        not np.array_equal(rows, np.arange(10000))
        or z.shape != (10000, 10)
        or not np.isfinite(z).all()
    ):
        raise ValueError("Incomplete or invalid condition")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=output.parent, delete=False) as tmp:
        path = Path(tmp.name)
    try:
        with path.open("wb") as target:
            np.savez_compressed(
                target, ids=rows, logits=z, metadata=json.dumps(metadata)
            )
        os.replace(path, output)
    finally:
        path.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("weights", type=Path)
    parser.add_argument("corruption", choices=CORRUPTIONS)
    parser.add_argument("severity", type=int, choices=range(1, 6))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    verify(args.archive)
    torch.set_num_threads(4)
    model = resnet18().to(memory_format=torch.channels_last)
    with args.weights.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
        file.seek(0)
        model.load_state_dict(torch.load(file, weights_only=True, map_location="cpu"))
    with tarfile.open(args.archive, "r:") as tar:
        export_condition(
            model,
            image_batches(tar, args.corruption, args.severity),
            args.output,
            {
                "checkpoint_sha256": digest,
                "archive_md5": MD5,
                "torch": str(torch.__version__),
                "corruption": args.corruption,
                "severity": args.severity,
            },
        )
