"""Test-period prices must never reach training.

The checks run the real code path (make_split and run_test on the real labelled data)
and record exactly which rows each fit receives. If a single test-period row, or any
held-out city, slipped into a fit, these tests fail.
"""

import pandas as pd
import pytest

from freight_rates import config
from freight_rates.cleaning import InputCleaner, SuspectPriceRule
from freight_rates.data import load_labelled, touches
from freight_rates.evaluation import held_out_cities, make_split, run_test
from freight_rates.features import FeatureSet
from freight_rates.models import Candidate, RatePipeline

SPLITS = list(config.SPLITS)


@pytest.fixture(scope="module")
def labelled():
    return load_labelled()


@pytest.mark.parametrize("split", SPLITS)
def test_split_puts_training_strictly_before_testing(labelled, split):
    train, test = make_split(labelled, split)
    assert train["date"].max() < test["date"].min()
    assert not set(train["load_id"]) & set(test["load_id"])


def test_unseen_city_split_removes_held_out_cities_from_training(labelled):
    cities = held_out_cities(labelled)
    train, test = make_split(labelled, "unseen_city")
    assert len(cities) == config.N_HELD_OUT_CITIES
    assert not touches(train, cities).any()
    assert touches(test, cities).all()


def test_there_are_three_forward_tests_and_they_are_all_checked():
    assert config.FORWARD_TESTS == ["may_jun", "jul_aug", "sep_oct"]
    assert set(config.FORWARD_TESTS) < set(SPLITS)


def test_held_out_cities_are_fixed_by_the_seed(labelled):
    assert held_out_cities(labelled) == held_out_cities(labelled)


@pytest.mark.parametrize("split", SPLITS)
@pytest.mark.parametrize("model", ["baseline", "linear", "gbm", "linear_gbm"])
def test_fit_sees_no_test_row_and_predict_sees_no_price(labelled, split, model, monkeypatch):
    """Runs every test, with the date-level inputs switched on so they go through the same path."""
    seen = {}
    real_fit, real_predict = RatePipeline.fit, RatePipeline.predict

    def spy_fit(self, frame):
        seen["fit"] = frame.copy()
        return real_fit(self, frame)

    def spy_predict(self, frame, context=None):
        seen["predict_columns"] = list(frame.columns)
        seen["context_columns"] = [] if context is None else list(context.columns)
        return real_predict(self, frame, context)

    monkeypatch.setattr(RatePipeline, "fit", spy_fit)
    monkeypatch.setattr(RatePipeline, "predict", spy_predict)

    cleaner = InputCleaner().fit(labelled)
    rule = SuspectPriceRule().fit(cleaner.transform(labelled))
    features = FeatureSet(True, False, market_deviation="trailing", early_year="ramp", quarter_end=True,
                          quote_within_day=True, history=True, recency=180)
    result = run_test(Candidate(model, "drop", features), labelled, split, cleaner, rule)

    test_start = pd.Timestamp(config.SPLITS[split]["test"][0])
    assert (seen["fit"]["date"] < test_start).all(), "a test-period row reached training"
    assert not set(seen["fit"]["load_id"]) & set(result.test["load_id"])
    assert config.TARGET not in seen["predict_columns"], "the model was shown test prices"
    assert config.TARGET not in seen["context_columns"], "the context rows carried test prices"


def test_learned_values_come_from_training_rows_only(labelled):
    """Lane medians, fill values and suspect references equal those fitted on train alone."""
    train, _ = make_split(labelled, "sep_oct")
    pipe = RatePipeline(Candidate("baseline", "drop", FeatureSet(False, False))).fit(train)
    alone = InputCleaner().fit(train)
    pd.testing.assert_series_equal(pipe.cleaner_.lane_distance_, alone.lane_distance_)
    pd.testing.assert_series_equal(pipe.cleaner_.weight_by_equipment_, alone.weight_by_equipment_)
    rule = SuspectPriceRule().fit(alone.transform(train))
    pd.testing.assert_series_equal(pipe.suspect_rule_.lane_equipment_, rule.lane_equipment_)
    assert pipe.n_fit_rows_ == len(train)
