"""The date-level inputs: each test fails if its definition changes."""

import numpy as np
import pandas as pd
import pytest

from freight_rates.cleaning import InputCleaner
from freight_rates.features import FeatureSet, early_year, quarter_end, optional_columns
from tests.test_cleaning import make_rows


def daily_rows(index_by_date: dict) -> pd.DataFrame:
    """One load per date with the given market_index."""
    return pd.concat([make_rows(1, date=d, market_index=v) for d, v in index_by_date.items()], ignore_index=True)


@pytest.fixture
def fortnight():
    dates = pd.date_range("2025-03-01", periods=21, freq="D")
    rng = np.random.default_rng(0)
    return {d: 1.0 + 0.1 * rng.standard_normal() for d in dates}


def test_trailing_deviation_is_the_day_minus_the_mean_of_it_and_the_six_days_before(fortnight):
    rows = daily_rows(fortnight)
    out = InputCleaner().fit(rows).transform(rows)
    values = np.array(list(fortnight.values()))
    assert out["market_dev_trailing"].iloc[10] == pytest.approx(values[10] - values[4:11].mean())
    assert out["market_dev_centred"].iloc[10] == pytest.approx(values[10] - values[7:14].mean())


def test_incomplete_windows_give_zero(fortnight):
    rows = daily_rows(fortnight)
    out = InputCleaner().fit(rows).transform(rows)
    assert (out["market_dev_trailing"].iloc[:6] == 0).all() and out["market_dev_trailing"].iloc[6] != 0
    assert (out["market_dev_centred"].iloc[-3:] == 0).all() and out["market_dev_centred"].iloc[-4] != 0


def test_trailing_deviation_never_uses_later_dates(fortnight):
    rows = daily_rows(fortnight)
    changed = rows.copy()
    changed.loc[15:, "market_index"] += 5.0
    a = InputCleaner().fit(rows).transform(rows)["market_dev_trailing"]
    b = InputCleaner().fit(changed).transform(changed)["market_dev_trailing"]
    assert np.allclose(a.iloc[:15], b.iloc[:15])


def test_deviation_ignores_a_constant_level(fortnight):
    rows = daily_rows(fortnight)
    shifted = rows.assign(market_index=rows["market_index"] + 0.3)
    a = InputCleaner().fit(rows).transform(rows)["market_dev_trailing"]
    b = InputCleaner().fit(shifted).transform(shifted)["market_dev_trailing"]
    assert np.allclose(a, b)


def test_dates_outside_the_frame_come_from_context_then_from_the_fitted_rows(fortnight):
    dates = list(fortnight)
    history = daily_rows({d: fortnight[d] for d in dates[:14]})
    later = daily_rows({d: fortnight[d] for d in dates[14:]})
    cleaner = InputCleaner().fit(history)
    whole = InputCleaner().fit(daily_rows(fortnight)).transform(daily_rows(fortnight))["market_dev_trailing"]
    # later dates' windows reach back into the fitted history
    assert np.allclose(cleaner.transform(later)["market_dev_trailing"], whole.iloc[14:])
    # one row of the last date, with the rest of the later period passed as context
    one = later.iloc[[-1]]
    got = cleaner.transform(one, context=later)["market_dev_trailing"].iloc[0]
    assert got == pytest.approx(whole.iloc[-1])


def test_early_year_markers():
    dates = pd.Series(pd.to_datetime(["2025-01-01", "2025-01-31", "2025-02-28", "2025-03-01", "2025-12-15"]))
    assert early_year(dates, "jan_feb").tolist() == [1, 1, 1, 0, 0]
    ramp = early_year(dates, "ramp")
    assert ramp.iloc[0] == 1 and 0 < ramp.iloc[2] < ramp.iloc[1] < 1 and ramp.iloc[3] == 0 and ramp.iloc[4] == 0


def test_quarter_end_marker_is_the_last_seven_days_of_each_quarter():
    dates = pd.Series(pd.date_range("2025-03-20", "2025-04-02", freq="D").append(
        pd.date_range("2025-12-23", "2025-12-31", freq="D")))
    marked = dates[quarter_end(dates) == 1].dt.strftime("%m-%d").tolist()
    assert marked == [f"03-{d}" for d in range(25, 32)] + [f"12-{d}" for d in range(25, 32)]


def test_linear_plus_boosting_keeps_calendar_inputs_out_of_the_trees():
    fs = FeatureSet(False, False, trend=True, market_deviation="trailing", early_year="ramp", quarter_end=True)
    trees = fs.without_dates()
    assert not (trees.trend or trees.early_year or trees.quarter_end)
    assert trees.market_deviation == "trailing"
    frame = make_rows(3).assign(market_dev_trailing=0.0)
    assert list(optional_columns(frame, trees).columns) == ["market_deviation"]


def test_quote_within_day_is_the_load_minus_its_date_mean():
    rows = pd.concat([make_rows(1, date="2025-03-03", quote_signal=v) for v in (1.0, 2.0, 3.0)]
                     + [make_rows(1, date="2025-03-04", quote_signal=5.0)], ignore_index=True)
    out = InputCleaner().fit(rows).transform(rows)
    assert out["quote_signal_within_day"].tolist() == [-1.0, 0.0, 1.0, 0.0]
    # with context rows of the same date, the date mean includes them, each load once
    one = rows.iloc[[0]]
    assert InputCleaner().fit(rows).transform(one, context=rows)["quote_signal_within_day"].iloc[0] == -1.0
    others = rows.iloc[1:]
    assert InputCleaner().fit(rows).transform(one, context=others)["quote_signal_within_day"].iloc[0] == -1.0


def test_history_encoding_never_uses_a_rows_own_price():
    from freight_rates.encodings import HistoryEncoder

    rows = pd.concat([make_rows(12, "A", "B"), make_rows(12, "B", "C"), make_rows(12, "A", "C")], ignore_index=True)
    rows["distance"] = 500.0  # one distance band, so lanes differ only by their own prices
    lane_offset = np.repeat([0.0, 0.1, 0.2], 12)
    # distinct prices within each lane, so a lane's median moves when one price moves
    # small steps within the first lane, larger ones elsewhere, so moving one price of the
    # first lane shifts that lane's median by a different amount than the overall median
    steps = np.r_[np.arange(12) * 0.001, np.arange(24) * 0.01]
    y = pd.Series(np.log(1000.0) + lane_offset + steps, index=rows.index)
    changed = y.copy()
    changed.iloc[0] += 3.0  # the lane's lowest price becomes by far its highest
    before = HistoryEncoder().out_of_fold(rows, y)
    after = HistoryEncoder().out_of_fold(rows, changed)
    pd.testing.assert_series_equal(before.iloc[0], after.iloc[0])
    # positive control: an in-fold encoding (fitted on all rows) does see the change
    in_fold = HistoryEncoder().fit(rows, y).transform(rows)["history_lane"].iloc[0]
    in_fold_changed = HistoryEncoder().fit(rows, changed).transform(rows)["history_lane"].iloc[0]
    assert in_fold != in_fold_changed


def test_recency_weights_halve_every_half_life():
    from freight_rates.encodings import recency_weights

    dates = pd.Series(pd.to_datetime(["2025-01-01", "2025-06-30", "2025-12-27"]))
    w = recency_weights(dates, 180)
    assert w[-1] == 1.0 and w[1] == pytest.approx(0.5) and recency_weights(dates, 0) is None
