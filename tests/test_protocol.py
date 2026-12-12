import numpy as np
import pandas as pd
import pytest
from throughput5g.data import FEATURES, split_sessions, windows
from throughput5g.experiment import load_plan, metrics


def example():
    frame = pd.DataFrame({c: np.arange(16, dtype=float) for c in FEATURES})
    frame["timestamp"] = pd.date_range("2020-01-01", periods=16, freq="s")
    frame["is_5g"] = frame["is_downloading"] = 1.
    return frame


def test_sessions_disjoint_and_reproducible():
    names = [f"session{i}" for i in range(21)]
    splits = split_sessions(names)
    assert splits == split_sessions(names[::-1])
    assert not set(splits["train"]) & set(splits["test"])
    assert not set(splits["train"]) & set(splits["validation"])
    assert not set(splits["validation"]) & set(splits["test"])
    assert sum(map(len, splits.values())) == len(names)


def test_window_is_causal_and_next_second():
    frame = example()
    x, y, rows = windows(frame, 3)
    assert x.shape == (13, 3*len(FEATURES))
    assert x[0, -len(FEATURES)] == 2 and y[0] == 3
    altered = frame.copy(); altered.loc[3:, "DL_bitrate"] = 1000
    np.testing.assert_array_equal(windows(altered, 3)[0][0], x[0])
    assert pd.Timestamp(rows[0]["target_time"])-pd.Timestamp(rows[0]["input_end"]) == pd.Timedelta(seconds=1)


def test_no_window_crosses_gap():
    frame = example()
    frame.loc[8:, "timestamp"] += pd.Timedelta(seconds=10)
    assert len(windows(frame, 3)[1]) == 10


def test_future_fallback_not_excluded():
    frame = example(); frame.loc[3:, "is_5g"] = 0
    assert len(windows(frame, 3)[1]) == 1


def test_plan_covers_training_factors():
    plan = load_plan("configs/experiments.json")
    conditions = [dict(plan["baseline"], **{k:v for k,v in c.items() if k != "id"}) for c in plan["conditions"]]
    for key in ["initializer", "learning_rate", "schedule", "momentum", "optimizer"]:
        assert len({c[key] for c in conditions}) >= 2
    assert any(c["dropout"] > 0 for c in conditions) and any(c["l2"] > 0 for c in conditions)


def test_metrics_have_units_and_perfect_reference():
    assert metrics([1., 2., 3.], [1., 2., 3.]) == {"mae_mbps": 0., "rmse_mbps": 0., "r2": 1.}
