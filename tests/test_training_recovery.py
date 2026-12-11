"""Exercise the real training/recovery loop with a small deterministic CPU model."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from studies import resnet_development as study


class TrainingRecoveryTest(unittest.TestCase):
    def test_interrupted_sgd_matches_uninterrupted_sgd(self):
        # 126 batches allow interruption inside epoch two, after saving epoch one's history.
        count = 126 * 64
        rng = np.random.default_rng(73)
        images = rng.integers(0, 256, size=(count, 1, 2, 2), dtype=np.uint8)
        labels = rng.integers(0, 2, size=count)
        train = np.arange(count)
        digest = hashlib.sha256(train.astype("<i4").tobytes()).hexdigest()

        def model():
            return nn.Sequential(nn.Flatten(), nn.Linear(4, 2))

        def capture(net, images, labels, splits, out, device, threads, history, seed):
            torch.save(net.state_dict(), out / "weights.pt")
            (out / "losses.json").write_text(
                json.dumps([item["train_loss"] for item in history])
            )

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            manifest = root / "manifests/cifar10/splits.json"
            manifest.parent.mkdir(parents=True)
            manifest.write_text(json.dumps({"train": {"id_sha256": digest}}))
            state = root / "state.pt"
            real_replace = Path.replace
            saves = 0

            def interrupt(path, target):
                nonlocal saves
                result = real_replace(path, target)
                if target == state:
                    saves += 1
                    if saves == 2:
                        raise InterruptedError(
                            "simulated restart after an atomic checkpoint"
                        )
                return result

            def run(folder, recovery=None):
                study.experiment(
                    root / "unused",
                    root / folder,
                    2,
                    1,
                    torch.device("cpu"),
                    init_seed=29,
                    recovery_file=recovery,
                )

            with (
                patch.object(study, "__file__", str(root / "studies/runner.py")),
                patch.object(study, "load_training", return_value=(images, labels)),
                patch.object(study, "split_ids", return_value={"train": train}),
                patch.object(study, "resnet18", side_effect=model),
                patch.object(study, "evaluate_checkpoint", side_effect=capture),
            ):
                run("reference")
                with (
                    patch.object(Path, "replace", interrupt),
                    self.assertRaises(InterruptedError),
                ):
                    run("interrupted", state)
                run("interrupted", state)
            for name in ("weights.pt", "optimizer.pt", "losses.json"):
                self.assertEqual(
                    (root / "reference" / name).read_bytes(),
                    (root / "interrupted" / name).read_bytes(),
                    name,
                )


if __name__ == "__main__":
    unittest.main()
