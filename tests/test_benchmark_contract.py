import unittest

import numpy as np

from benchmark.context import context_draws, partition, predict_temperature
from benchmark.deploy import temperature
from benchmark.scoring import score
from benchmark.source import fit_source


class BenchmarkContract(unittest.TestCase):
    def test_blind_prediction_and_independent_metrics(self):
        # Predicted probabilities have distinct occupied confidence bins.
        logits = np.log([[0.8, 0.2], [0.6, 0.4], [0.1, 0.9], [0.55, 0.45]])
        ctx, query = partition(logits, [10, 11, 12, 13], [13], [12, 10, 11])
        seen = []

        def calibrator(batch):
            seen.append(batch)
            return 1.0

        t = predict_temperature(calibrator, ctx)
        np.testing.assert_equal(seen[0], logits[[3]])
        result = score(query, [12, 10, 11], [11, 12, 10], [1, 1, 0], t)
        self.assertAlmostEqual(result["nll"], -np.log([0.9, 0.8, 0.4]).mean())
        self.assertAlmostEqual(result["accuracy"], 2 / 3)
        self.assertAlmostEqual(result["brier"], 2 * (0.1**2 + 0.2**2 + 0.6**2) / 3)
        self.assertAlmostEqual(result["ece"], (0.1 + 0.2 + 0.6) / 3)
        for t in (0.05, 1, 20):
            self.assertAlmostEqual(
                score(query, [12, 10, 11], [10, 11, 12], [0, 1, 1], t)["accuracy"],
                2 / 3,
            )

    def test_known_temperature_and_equal_family_weights(self):
        # With constant binary log-odds of log(3), a 75% positive rate gives T=1.
        z = np.tile([np.log(3), 0.0], (4, 1))
        y = np.array([0, 0, 0, 1])
        source = fit_source([z, 2 * z, 2 * z], y, ["clean", "blur", "blur"])
        np.testing.assert_allclose(source["family_weights"], [0.5, 0.25, 0.25])
        np.testing.assert_allclose(source["temperatures"], [1, 2, 2], atol=1e-6)
        t = predict_temperature(lambda batch: temperature(source, "sac", batch), 2 * z)
        self.assertAlmostEqual(t, 2, places=6)
        base = fit_source([z, 2 * z], y, ["clean", "blur"])
        self.assertAlmostEqual(
            source["pooled_temperature"], base["pooled_temperature"], places=6
        )

    def test_cancellation_within_ece_bin(self):
        # Two equally confident predictions share a bin, one correct and one wrong.
        z = np.log([[0.75, 0.25], [0.75, 0.25]])
        self.assertAlmostEqual(score(z, [0, 1], [0, 1], [0, 1], 1.0)["ece"], 0.25)

    def test_split_and_sampling_contract(self):
        z = np.zeros((4, 2))
        for ctx, query in [([0, 1], [1, 2]), ([0, 0], [1]), ([0], [9])]:
            with self.assertRaises(ValueError):
                partition(z, np.arange(4), ctx, query)
        for a, b in zip(context_draws(2000), context_draws(2000)):
            np.testing.assert_array_equal(a[512], b[512])
            self.assertEqual(len(set(a[512])), 512)
            for size in (16, 32, 128):
                np.testing.assert_array_equal(a[size], a[512][:size])
        with self.assertRaises(ValueError):
            predict_temperature(lambda _: np.nan, z)


if __name__ == "__main__":
    unittest.main()
