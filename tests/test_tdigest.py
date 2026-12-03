"""Accuracy tests of the t-digest used for the streaming feature bands (Stage 2)."""
import math
import unittest

import numpy as np

from stream_summaries.feature_summaries import TDigest

QS = (0.05, 0.25, 0.50, 0.75, 0.95)


def rank_error(values, digest):
    """Largest |share of values <= estimate - q| over the five bands."""
    ordered = np.sort(values)
    return max(abs(np.searchsorted(ordered, digest.quantile(q), side="right") / len(ordered) - q) for q in QS)


def build(values, compression=100.0):
    digest = TDigest(compression)
    for v in values:
        digest.add(float(v))
    return digest


def outside_share(values, min_count=30):
    digest, outside, total = TDigest(100.0), 0, 0
    for v in values:
        if digest.count >= min_count:
            outside += bool(v < digest.quantile(0.05) or v > digest.quantile(0.95))
            total += 1
        digest.add(float(v))
    return outside / total


class TDigestAccuracyTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)

    def test_percentiles_close_to_numpy_on_three_distributions(self):
        for name, values in (("normal", self.rng.normal(0, 1, 10_000)),
                             ("lognormal", self.rng.lognormal(0, 1, 10_000)),
                             ("uniform", self.rng.uniform(0, 1, 10_000))):
            with self.subTest(name):
                self.assertLess(rank_error(values, build(values)), 0.01)

    def test_sorted_input_is_still_accurate(self):
        values = np.sort(self.rng.normal(0, 1, 10_000))
        self.assertLess(rank_error(values, build(values)), 0.01)

    def test_digest_size_stays_small(self):
        digest = build(self.rng.normal(0, 1, 100_000))
        self.assertLess(len(digest.centroids), 150)

    def test_quantiles_are_monotone_and_inside_the_data_range(self):
        values = self.rng.normal(0, 1, 5_000)
        digest = build(values)
        estimates = [digest.quantile(q) for q in (0.0, 0.05, 0.25, 0.5, 0.75, 0.95, 1.0)]
        self.assertEqual(estimates, sorted(estimates))
        self.assertGreaterEqual(estimates[0], values.min())
        self.assertLessEqual(estimates[-1], values.max())

    def test_empty_and_single_value(self):
        self.assertIsNone(TDigest().quantile(0.5))
        digest = build([4.2])
        self.assertEqual(digest.quantile(0.05), 4.2)

    def test_bad_values_are_ignored(self):
        digest = TDigest()
        for v in (1.0, math.nan, math.inf, -math.inf, True, "x", None, 2.0, 3.0):
            digest.add(v)
        self.assertEqual(digest.count, 3)


class BandBehaviourTests(unittest.TestCase):
    def test_about_ten_percent_outside_the_band_for_a_stable_signal(self):
        values = np.random.default_rng(1).normal(0, 1, 10_000)
        self.assertAlmostEqual(outside_share(values), 0.10, delta=0.02)

    def test_more_values_outside_the_band_when_the_signal_drifts(self):
        rng = np.random.default_rng(1)
        drifting = rng.normal(0, 1, 10_000) + np.linspace(0, 4, 10_000)
        self.assertGreater(outside_share(drifting), 0.15)


if __name__ == "__main__":
    unittest.main()
