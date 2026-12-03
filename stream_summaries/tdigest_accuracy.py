"""
Accuracy check of our t-digest (stream_summaries/feature_summaries.py) against numpy.percentile.

Run from the repository root:   python stream_summaries/tdigest_accuracy.py
Needs numpy only. The UCI part uses data/splits/UCI_AirQuality_windows.npz (training split).

Rank error = |share of values <= estimate - q|, i.e. how far the estimated percentile is from the
requested one in probability (0.01 = one percentage point). This is the usual error measure for
quantile summaries.
"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from stream_summaries.feature_summaries import TDigest  # noqa: E402

QS = (0.05, 0.25, 0.50, 0.75, 0.95)          # the five bands written to InfluxDB


def max_rank_error(values, compression=100.0):
    digest = TDigest(compression)
    for v in values:
        digest.add(float(v))
    ordered = np.sort(values)
    worst = 0.0
    for q in QS:
        share = np.searchsorted(ordered, digest.quantile(q), side="right") / len(ordered)
        worst = max(worst, abs(share - q))
    return worst, len(digest.centroids)


def outside_share(values, min_count=30):
    """Share of values outside the p05-p95 band computed from the PAST values only (as in the service)."""
    digest, outside, total = TDigest(100.0), 0, 0
    for v in values:
        if digest.count >= min_count:
            outside += bool(v < digest.quantile(0.05) or v > digest.quantile(0.95))
            total += 1
        digest.add(float(v))
    return outside / total


def main():
    rng = np.random.default_rng(0)
    print("## 1. Percentile error against numpy.percentile (compression 100, p05/p25/p50/p75/p95)")
    print("| data | n | max rank error | centroids |")
    print("|---|---|---|---|")
    for n in (1_000, 10_000, 100_000):
        for name, values in (("normal", rng.normal(0, 1, n)), ("lognormal", rng.lognormal(0, 1, n)),
                             ("uniform", rng.uniform(0, 1, n))):
            err, k = max_rank_error(values)
            print(f"| {name} | {n} | {err:.4f} | {k} |")
    err, k = max_rank_error(np.sort(rng.normal(0, 1, 10_000)))
    print(f"| normal, sorted input | 10000 | {err:.4f} | {k} |")

    path = os.path.join(ROOT, "data", "splits", "UCI_AirQuality_windows.npz")
    if os.path.exists(path):
        z = np.load(path)
        X, names = z["X_train_raw"], [str(s) for s in z["sensor_names"]]
        errs = [max_rank_error(X[:, :, j].mean(axis=1))[0] for j in range(len(names))]
        worst = int(np.argmax(errs))
        print(f"| UCI window means, {len(names)} sensors | {X.shape[0]} | max {max(errs):.4f} ({names[worst]}) | - |")

    print("\n## 2. Share outside the p05-p95 band (10% expected for a stable signal)")
    print("| data | outside the band |")
    print("|---|---|")
    n = 10_000
    cases = {"stationary normal": rng.normal(0, 1, n),
             "slow drift (+4 sd over the run)": rng.normal(0, 1, n) + np.linspace(0, 4, n),
             "step change (+3 sd at the middle)": np.concatenate([rng.normal(0, 1, n // 2), rng.normal(3, 1, n // 2)])}
    for name, values in cases.items():
        print(f"| {name} | {100 * outside_share(values):.1f}% |")
    if os.path.exists(path):
        j = names.index("AH")
        values = X[:, :, j].mean(axis=1)
        shuffled = [outside_share(rng.permutation(values)) for _ in range(20)]
        print(f"| UCI AH window means, time order | {100 * outside_share(values):.1f}% |")
        print(f"| UCI AH window means, shuffled (mean of 20) | {100 * float(np.mean(shuffled)):.1f}% |")


if __name__ == "__main__":
    main()
