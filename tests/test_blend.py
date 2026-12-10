"""The weight criterion of the final blend, on a stand-in runner with known errors."""

import numpy as np
import pandas as pd

from freight_rates import config
from freight_rates.blend import DEFAULT_WEIGHT, choose_weight, metrics
from freight_rates.experiments import Blend


class _Result:
    def __init__(self, test):
        self.test = test
        self.scores = {"MAE_all": float((test["predicted"] - test[config.TARGET]).abs().mean())}


class FakeRunner:
    """Every test: 30 days x 20 loads priced 1000. The no-index member predicts
    ``1000 * (1 + up)``, the index member ``1000 * (1 - down)``, so the best weight is
    up / (up + down)."""

    def __init__(self, up, down, noise=0.002):
        rng = np.random.default_rng(0)
        dates = np.repeat(pd.date_range("2025-09-01", periods=30), 20)
        n = len(dates)
        self.base = pd.DataFrame({"date": dates, config.TARGET: 1000.0, "suspect": False})
        self.no_index = 1000 * (1 + up + noise * rng.standard_normal(n))
        self.index = 1000 * (1 - down + noise * rng.standard_normal(n))

    def get(self, split, blend: Blend):
        test = self.base.assign(predicted=blend.weight * self.index + (1 - blend.weight) * self.no_index)
        return _Result(test)


def test_weight_moves_from_half_only_when_measurably_better_everywhere():
    weight, table = choose_weight(FakeRunner(up=0.01, down=0.03), "no-index", "index")
    assert weight == 0.25  # best is 0.01 / 0.04
    assert table.loc[table["chosen"], "measurably_better_than_0.5"].all()


def test_weight_stays_at_half_when_nothing_is_better():
    weight, _ = choose_weight(FakeRunner(up=0.02, down=0.02), "no-index", "index")
    assert weight == DEFAULT_WEIGHT


def test_metrics_bias_and_shares():
    test = pd.DataFrame({config.TARGET: [100.0, 100.0, 100.0, 100.0], "predicted": [101.0, 104.0, 90.0, 400.0],
                         "suspect": [False, False, False, True]})
    m = metrics(test)
    assert round(m["within_2pct"], 6) == round(100 / 3, 6) and round(m["within_5pct"], 6) == round(200 / 3, 6)
    assert m["MAE_clean"] == 5.0 and m["100_minus_MAPE_clean"] == 95.0
