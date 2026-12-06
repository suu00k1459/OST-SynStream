"""Checks the online Welford normalisation in the PyFlink operator against NumPy.

The operator class is executed without a JVM or Kafka (same approach as
test_hai.test_actual_flink_operator_for_both_sensor_counts).
"""
import ast
from collections import deque
import json
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

import numpy as np

from common import config

SENSORS = config.DATASET_CONFIGS["UCI_AirQuality"]["sensors"]
TOL = 1e-8


def make_operator(sensors=SENSORS):
    path = Path(__file__).resolve().parents[1] / "ingestion_flink/flink_window_processor.py"
    tree = ast.parse(path.read_text())
    node = next(n for n in tree.body if isinstance(n, ast.ClassDef))
    producer = Mock()
    base = type("KeyedProcessFunction", (), {"Context": object})
    ns = dict(np=np, json=json, deque=deque, KeyedProcessFunction=base,
              RuntimeContext=object, KafkaProducer=lambda **kw: producer,
              SENSOR_ORDER=sensors, WINDOW_SIZE=24, WINDOW_SLIDE=4,
              KAFKA_BROKER="unused", TOPIC_WINDOWED_REAL="windows",
              TOPIC_FEATURES_REAL="features")
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), ns)
    operator = ns[node.name]()
    operator.open(None)
    return operator, producer


def sensor_data(n=256, seed=0):
    # Large offsets and very different scales: where a naive sum-of-squares
    # variance loses precision and Welford's recurrence should not.
    rng = np.random.default_rng(seed)
    scale = np.logspace(-2, 3, len(SENSORS))
    offset = np.linspace(0, 1e4, len(SENSORS))
    return offset + scale * rng.standard_normal((n, len(SENSORS)))


class WelfordTests(unittest.TestCase):
    def test_running_mean_and_variance_match_numpy_on_every_prefix(self):
        operator, _ = make_operator()
        data = sensor_data()
        checked = 0
        for t, x in enumerate(data, start=1):
            operator._update_and_normalize(x.copy())
            if t < 2:
                continue
            prefix = data[:t]
            np.testing.assert_allclose(operator.mean, prefix.mean(axis=0), rtol=TOL, atol=TOL)
            np.testing.assert_allclose(operator.m2 / (operator.n - 1), prefix.var(axis=0, ddof=1),
                                       rtol=TOL, atol=TOL)
            checked += 1
        self.assertEqual(checked, 255)

    def test_z_scores_match_numpy_and_use_only_past_and_current_values(self):
        operator, _ = make_operator()
        data = sensor_data(seed=1)
        z0 = operator._update_and_normalize(data[0].copy())
        np.testing.assert_array_equal(z0, np.zeros(len(SENSORS)))   # one value: no spread yet
        for t in range(1, len(data)):
            z = operator._update_and_normalize(data[t].copy())
            prefix = data[: t + 1]                                  # nothing after time t
            expected = (data[t] - prefix.mean(axis=0)) / prefix.std(axis=0, ddof=1)
            np.testing.assert_allclose(z, expected, rtol=1e-6, atol=TOL)

    def test_constant_sensor_gives_zero_not_division_by_zero(self):
        operator, _ = make_operator()
        data = sensor_data(n=50, seed=2)
        data[:, 0] = 7.0
        for x in data:
            z = operator._update_and_normalize(x.copy())
            self.assertTrue(np.isfinite(z).all())
            self.assertEqual(z[0], 0.0)

    def test_missing_values_are_forward_filled_before_the_statistics(self):
        operator, producer = make_operator()
        data = sensor_data(n=28, seed=3)
        sent = data.copy()
        sent[5, 2] = -200.0          # UCI missing-value code
        sent[9, 4] = np.nan
        filled = sent.copy()
        filled[5, 2] = filled[4, 2]
        filled[9, 4] = filled[8, 4]
        with patch("builtins.print"):
            for i, x in enumerate(sent):
                record = dict(dataset="UCI_AirQuality", event_time=str(i),
                              features={s: float(v) for s, v in zip(SENSORS, x)})
                list(operator.process_element(json.dumps(record), None))
        np.testing.assert_allclose(operator.mean, filled.mean(axis=0), rtol=TOL, atol=TOL)
        np.testing.assert_allclose(operator.m2 / (operator.n - 1), filled.var(axis=0, ddof=1),
                                   rtol=TOL, atol=TOL)
        window = next(c.kwargs["value"] for c in producer.send.call_args_list if c.args[0] == "windows")
        stats = window["scaler_stats"]
        self.assertEqual(len(stats["mean"]), len(SENSORS))
        self.assertTrue(np.isfinite(stats["std"]).all())


if __name__ == "__main__":
    unittest.main()
