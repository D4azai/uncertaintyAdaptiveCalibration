"""One-seed CIFAR-stem ResNet-18 development study. Run from repository root."""

import argparse
import csv
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import gaussian_filter
from torch import nn

from experiment import evaluate
from studies.cifar_development import fit_scale, load_training, split_ids


def conv3(inputs, outputs, stride=1):
    return nn.Conv2d(inputs, outputs, 3, stride, 1, bias=False)


class BasicBlock(nn.Module):
    def __init__(self, inputs, outputs, stride):
        super().__init__()
        self.body = nn.Sequential(
            conv3(inputs, outputs, stride),
            nn.BatchNorm2d(outputs),
            nn.ReLU(),
            conv3(outputs, outputs),
            nn.BatchNorm2d(outputs),
        )
        self.skip = (
            nn.Identity()
            if inputs == outputs
            else nn.Sequential(
                nn.Conv2d(inputs, outputs, 1, stride, bias=False),
                nn.BatchNorm2d(outputs),
            )
        )

    def forward(self, x):
        return torch.relu(self.body(x) + self.skip(x))


def resnet18():
    blocks = [conv3(3, 64), nn.BatchNorm2d(64), nn.ReLU()]
    inputs = 64
    for stage, width in enumerate((64, 128, 256, 512)):
        blocks.extend(
            [BasicBlock(inputs, width, 2 if stage else 1), BasicBlock(width, width, 1)]
        )
        inputs = width
    return nn.Sequential(
        *blocks, nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(512, 10)
    )


def tensors(arr, device):
    return torch.from_numpy(arr).to(device, memory_format=torch.channels_last)


def infer(model, arr, device):
    model.eval()
    with torch.inference_mode():
        return np.concatenate(
            [
                model(tensors(arr[i : i + 64], device)).cpu().numpy()
                for i in range(0, len(arr), 64)
            ]
        ).astype(np.float64)


def perturb(clean, family, level, noise):
    if family == "noise":
        return np.clip(clean + level * noise, 0, 1)
    return gaussian_filter(clean, sigma=(0, 0, level, level))


def mean_top_probability(z):
    return (1 / np.exp(z - z.max(1, keepdims=True)).sum(1)).mean()


def experiment(
    archive,
    output,
    epochs,
    threads,
    device,
    init_seed=17,
    each_epoch=False,
    snapshot_epochs=(),
    recovery_file=None,
):
    torch.manual_seed(init_seed)
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)
    images, labels = load_training(archive)
    splits = split_ids(labels)
    # Take the committed manifest as the integrity contract.
    manifest = json.loads(
        (Path(__file__).parents[1] / "manifests/cifar10/splits.json").read_text()
    )
    for name, ids in splits.items():
        if (
            hashlib.sha256(ids.astype("<i4").tobytes()).hexdigest()
            != manifest[name]["id_sha256"]
        ):
            raise ValueError(f"Split mismatch for {name}")

    output.mkdir(parents=True, exist_ok=True)
    model = resnet18().to(device, memory_format=torch.channels_last)
    optimizer = torch.optim.SGD(
        model.parameters(), lr=0.03, momentum=0.9, weight_decay=5e-4
    )
    rng = np.random.default_rng(17)
    history = []
    resume_step = 0
    partial_loss = 0.0
    prior_seconds = 0.0
    signature = (
        init_seed,
        threads,
        str(device),
        str(torch.__version__),
        "resnet18-sgd-v1",
    )
    if recovery_file is not None:
        recovery_file.parent.mkdir(parents=True, exist_ok=True)
        if recovery_file.exists():
            state = torch.load(recovery_file, weights_only=True, map_location=device)
            if tuple(state["signature"]) != signature:
                raise ValueError(
                    "Recovery checkpoint configuration differs from this run"
                )
            model.load_state_dict(state["model"])
            optimizer.load_state_dict(state["optimizer"])
            history = state["history"]
            resume_step, partial_loss, prior_seconds = (
                state["step"],
                state["total"],
                state["seconds"],
            )
            for _ in history:
                rng.permutation(splits["train"])
            del state
    for epoch in range(len(history), epochs):
        start = time.monotonic()
        model.train()
        total = partial_loss
        order = rng.permutation(splits["train"])
        for step, ids in enumerate(np.array_split(order, len(order) // 64)):
            if step < resume_step:
                continue
            x = tensors(images[ids].astype(np.float32) / 255, device)
            y = torch.from_numpy(labels[ids]).to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(model(x), y)
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(ids)
            if recovery_file is not None and (step + 1) % 125 == 0:
                temporary = recovery_file.with_name(recovery_file.name + ".partial")
                torch.save(
                    {
                        "signature": signature,
                        "model": model.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "history": history,
                        "step": step + 1,
                        "total": total,
                        "seconds": prior_seconds + time.monotonic() - start,
                    },
                    temporary,
                )
                temporary.replace(recovery_file)
            if step == 9:
                print(
                    f"epoch {epoch + 1}: first 640 examples in {time.monotonic() - start:.1f}s",
                    flush=True,
                )
        history.append(
            {
                "epoch": epoch + 1,
                "train_loss": total / len(order),
                "seconds": prior_seconds + time.monotonic() - start,
            }
        )
        resume_step, partial_loss, prior_seconds = 0, 0.0, 0.0
        print(history[-1], flush=True)
        if each_epoch or epoch + 1 in snapshot_epochs or epoch + 1 == epochs:
            destination = (
                output / f"epoch-{epoch + 1}"
                if each_epoch or snapshot_epochs
                else output
            )
            destination.mkdir(parents=True, exist_ok=True)
            torch.save(optimizer.state_dict(), destination / "optimizer.pt")
            evaluate_checkpoint(
                model,
                images,
                labels,
                splits,
                destination,
                device,
                threads,
                history,
                init_seed,
            )


def evaluate_checkpoint(
    model, images, labels, splits, output, device, threads, history, init_seed
):
    torch.save(model.state_dict(), output / "weights.pt")

    # The same stratified 100 images per class in each role, fixed before running.
    subset_rng = np.random.default_rng(73)

    def subset(key):
        ids = splits[key]
        return subset_rng.permutation(
            np.concatenate(
                [
                    subset_rng.choice(ids[labels[ids] == k], 100, replace=False)
                    for k in range(10)
                ]
            )
        )

    cal, dev = subset("calibration"), subset("development")
    context_pool, query = np.arange(512), np.arange(512, len(dev))
    context_rng = np.random.default_rng(43)
    contexts = [context_rng.permutation(context_pool) for _ in range(20)]
    levels = {"noise": (0, 0.15, 0.30), "blur": (0, 1, 2)}
    logits = {}
    for role, ids in (("cal", cal), ("dev", dev)):
        clean = images[ids].astype(np.float32) / 255
        noise = np.random.default_rng(31 if role == "cal" else 37).standard_normal(
            clean.shape, dtype=np.float32
        )
        for family, scales in levels.items():
            for level in scales:
                key = (role, family, level)
                if level == 0 and (role, "noise", 0) in logits:
                    logits[key] = logits[role, "noise", 0]
                else:
                    logits[key] = infer(
                        model, perturb(clean, family, level, noise), device
                    )
    np.savez_compressed(
        output / "logits.npz",
        cal_ids=cal,
        dev_ids=dev,
        **{"_".join(map(str, k)): v for k, v in logits.items()},
    )
    rows = []
    for source, target in (("noise", "blur"), ("blur", "noise")):
        lib = [logits["cal", source, s] for s in levels[source]]
        temps = [fit_scale(z, labels[cal]) for z in lib]
        means = np.array([mean_top_probability(z) for z in lib])
        pooled = fit_scale(np.vstack(lib), np.tile(labels[cal], len(lib)))
        for level in levels[target]:
            z = logits["dev", target, level]
            for repeat, context in enumerate(contexts):
                for size in (16, 32, 128):
                    distance = abs(means - mean_top_probability(z[context[:size]]))
                    nearest = distance.argmin()
                    for method, temp in (
                        ("clean", temps[0]),
                        ("pooled", pooled),
                        ("sac", temps[nearest]),
                    ):
                        rows.append(
                            dict(
                                source=source,
                                target=target,
                                level=level,
                                repeat=repeat,
                                size=size,
                                method=method,
                                temperature=temp,
                                selected=levels[source][nearest]
                                if method == "sac"
                                else "",
                                **evaluate(z[query], labels[dev[query]], temp),
                            )
                        )
    with (output / "scores.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    metadata = {
        "torch": torch.__version__,
        "init_seed": init_seed,
        "training_order_seed": 17,
        "device": str(device),
        "threads": threads,
        "history": history,
        "parameters": sum(p.numel() for p in model.parameters()),
        "n_query": len(query),
    }
    (output / "run.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument(
        "--output", type=Path, default=Path("results/resnet_development")
    )
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--init-seed", type=int, default=17)
    parser.add_argument(
        "--each-epoch",
        action="store_true",
        help="Audit and save each epoch in a separate directory.",
    )
    parser.add_argument(
        "--snapshot-epochs",
        nargs="+",
        type=int,
        default=(),
        help="Evaluate these epochs and the final epoch in separate directories.",
    )
    parser.add_argument(
        "--recovery-file",
        type=Path,
        help="Atomically save and resume this run every 125 minibatches.",
    )
    args = parser.parse_args()
    if any(e < 1 or e > args.epochs for e in args.snapshot_epochs):
        parser.error("snapshot epochs must be within the training run")
    if min(args.epochs, args.threads) < 1:
        parser.error("epochs and threads must be positive")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    experiment(
        args.archive,
        args.output,
        args.epochs,
        args.threads,
        torch.device(args.device),
        args.init_seed,
        args.each_epoch,
        args.snapshot_epochs,
        args.recovery_file,
    )
