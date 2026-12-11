"""Exercise the filesystem interfaces without reading official test outcomes."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def run_module(name, *args):
    return subprocess.run(
        [sys.executable, "-m", "benchmark." + name, *map(str, args)],
        check=True,
        capture_output=True,
        text=True,
        cwd=ROOT,
    ).stdout


class PipelineTest(unittest.TestCase):
    def test_synthetic_condition_from_source_fit_to_score(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            rng = np.random.default_rng(91)
            ids = np.random.Generator(np.random.PCG64(17)).permutation(10000)
            np.savez(
                folder / "split.npz", test_context=ids[:2000], test_query=ids[2000:]
            )
            logits = rng.normal(size=(10000, 3))
            np.savez(folder / "frozen.npz", ids=np.arange(10000), logits=logits)
            run_module(
                "prepare",
                folder / "frozen.npz",
                folder / "split.npz",
                folder / "inputs",
            )
            inp = folder / "inputs"
            ctx_ids = np.load(inp / "context-00-128-ids.npy")
            np.testing.assert_array_equal(
                np.load(inp / "context-00-128.npy"), logits[ctx_ids]
            )
            np.testing.assert_array_equal(
                np.load(inp / "context-00-16-ids.npy"), ctx_ids[:16]
            )
            with np.load(inp / "queries.npz") as q:
                self.assertEqual(len(q["ids"]), 8000)
                self.assertFalse(np.intersect1d(q["ids"], ctx_ids).size)
            np.savez(
                folder / "source.npz",
                logits=rng.normal(size=(3, 200, 3)),
                labels=rng.integers(3, size=200),
                groups=["clean", "blur", "noise"],
            )
            run_module("source", folder / "source.npz", folder / "source.json")
            decision = run_module(
                "deploy", folder / "source.json", inp / "context-00-128.npy", "sac"
            )
            (folder / "decision.json").write_text(decision)
            # Synthetic outcomes are generated only after the temperature is issued.
            labels = rng.integers(3, size=10000)
            np.savez(folder / "labels.npz", ids=ids[::-1], labels=labels[ids[::-1]])
            result = json.loads(
                run_module(
                    "scoring",
                    inp / "queries.npz",
                    folder / "labels.npz",
                    folder / "decision.json",
                )
            )
            self.assertAlmostEqual(
                result["accuracy"],
                (logits[ids[2000:]].argmax(1) == labels[ids[2000:]]).mean(),
            )
