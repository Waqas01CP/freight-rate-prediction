"""The cleaning rules: each test fails if its rule stops doing what the README says."""

from itertools import count

import numpy as np
import pandas as pd
import pytest

from freight_rates import config
from freight_rates.cleaning import InputCleaner, SuspectPriceRule
from freight_rates.data import haversine_miles

_IDS = count()  # load_ids are unique, as in the real data

# Two cities about 100 straight-line miles apart, and a third further away.
CITY = {"A": (40.0, -80.0), "B": (41.4, -80.3), "C": (42.0, -84.0)}


def make_rows(n=20, pickup="A", delivery="B", distance=None, weight=30000.0, rate=None, date="2025-03-03",
              equipment="Dry Van", market_index=1.0, quote_signal=2.0):
    p, d = CITY[pickup], CITY[delivery]
    straight = float(haversine_miles(p[0], p[1], d[0], d[1]))
    distance = straight * 1.18 if distance is None else distance
    rows = pd.DataFrame({
        "load_id": [f"X-{next(_IDS):06d}" for _ in range(n)],
        "pickup": pickup, "delivery": delivery,
        "pickup_lat": p[0], "pickup_lon": p[1], "delivery_lat": d[0], "delivery_lon": d[1],
        "distance": distance, "equipment": equipment, "weight": weight,
        "date": pd.Timestamp(date), "market_index": market_index, "quote_signal": quote_signal,
    })
    rows[config.TARGET] = rows["distance"] * 2.0 if rate is None else rate
    return rows


@pytest.fixture
def training():
    rows = pd.concat([make_rows(20, "A", "B"), make_rows(20, "B", "C")], ignore_index=True)
    # small spread in distance so the lane median is a real median
    rows["distance"] *= np.linspace(0.99, 1.01, len(rows))
    rows[config.TARGET] = rows["distance"] * 2.0
    return rows


def test_no_row_is_ever_dropped(training):
    messy = training.copy()
    messy.loc[0, "weight"] = np.nan
    messy.loc[1, "distance"] = 99999
    messy.loc[2, "market_index"] = np.nan
    out = InputCleaner().fit(training).transform(messy)
    assert len(out) == len(messy)
    assert out.index.equals(messy.index)


def test_implausible_distance_on_known_lane_gets_lane_median(training):
    cleaner = InputCleaner().fit(training)
    bad = make_rows(1, "A", "B", distance=5000.0)
    out = cleaner.transform(bad)
    lane_median = training.loc[training["pickup"].eq("A"), "distance"].median()
    assert out["distance_repaired"].iloc[0] == 1
    assert out["distance"].iloc[0] == pytest.approx(lane_median)
    assert out["distance_original"].iloc[0] == 5000.0


def test_distance_shorter_than_straight_line_is_repaired(training):
    out = InputCleaner().fit(training).transform(make_rows(1, "A", "B", distance=10.0))
    assert out["distance_repaired"].iloc[0] == 1


def test_implausible_distance_on_unseen_lane_uses_straight_line_times_typical_ratio(training):
    cleaner = InputCleaner().fit(training)
    out = cleaner.transform(make_rows(1, "A", "C", distance=9000.0))
    expected = out["straight_miles"].iloc[0] * cleaner.typical_ratio_
    assert out["distance"].iloc[0] == pytest.approx(expected)
    assert out["distance_repair_source"].iloc[0] == "straight_line_x_typical_ratio"


def test_plausible_distance_is_untouched(training):
    rows = make_rows(1, "A", "B")
    out = InputCleaner().fit(training).transform(rows)
    assert out["distance_repaired"].iloc[0] == 0
    assert out["distance"].iloc[0] == rows["distance"].iloc[0]


def test_negative_weight_sign_is_flipped(training):
    out = InputCleaner().fit(training).transform(make_rows(1, weight=-21000.0))
    assert out["weight"].iloc[0] == 21000.0
    assert out["weight_negative"].iloc[0] == 1


def test_missing_weight_filled_with_equipment_median_and_flagged(training):
    training.loc[:9, "weight"] = 10000.0
    cleaner = InputCleaner().fit(training)
    out = cleaner.transform(make_rows(1, weight=np.nan))
    assert out["weight"].iloc[0] == pytest.approx(training["weight"].median())
    assert out["weight_missing"].iloc[0] == 1


def test_capped_weight_is_kept_and_flagged(training):
    out = InputCleaner().fit(training).transform(make_rows(1, weight=config.WEIGHT_CAP))
    assert out["weight"].iloc[0] == config.WEIGHT_CAP
    assert out["weight_capped"].iloc[0] == 1


def test_capped_weights_do_not_set_the_fill_value(training):
    training.loc[:30, "weight"] = config.WEIGHT_CAP
    cleaner = InputCleaner().fit(training)
    assert cleaner.weight_by_equipment_["Dry Van"] == 30000.0


def test_missing_market_index_filled_with_same_date_mean(training):
    rows = pd.concat([make_rows(1, market_index=0.9), make_rows(1, market_index=1.1),
                      make_rows(1, market_index=np.nan)], ignore_index=True)
    out = InputCleaner().fit(training).transform(rows)
    assert out["market_index"].iloc[2] == pytest.approx(1.0)
    assert out["market_index_missing"].tolist() == [0, 0, 1]


def test_rows_without_coordinates_get_their_city_coordinates(training):
    rows = make_rows(1, "A", "B").drop(columns=["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"])
    out = InputCleaner().fit(training).transform(rows)
    assert (out["pickup_lat"].iloc[0], out["delivery_lon"].iloc[0]) == (CITY["A"][0], CITY["B"][1])


def test_suspect_rule_flags_corrupted_prices_only(training):
    clean = InputCleaner().fit(training).transform(training)
    rule = SuspectPriceRule().fit(clean)
    probe = clean.iloc[[0, 1, 2, 3]].copy()
    probe[config.TARGET] = probe["distance"] * 2.0 * np.array([3.9, 0.29, 1.08, 0.9])
    assert rule.flag(probe).tolist() == [True, True, False, False]


def test_suspect_rule_thresholds_sit_between_normal_and_corrupted():
    # Measured on all labelled rows (results/data_quality_suspect_by_overview.csv):
    # unflagged loads span 0.807 to 1.219 of their reference rate; the flagged ones
    # have medians 0.288 (low) and 3.341 (high).
    assert 1.219 < config.SUSPECT_HIGH_RATIO < 3.341
    assert 0.288 < config.SUSPECT_LOW_RATIO < 0.807


def test_short_lane_far_from_straight_line_is_kept_when_it_matches_its_lane(training):
    """Short hauls can drive well over 1.6 x the straight line; their distance is real."""
    lane = make_rows(10, "B", "A", distance=300.0)  # about 3 x the straight line
    cleaner = InputCleaner().fit(pd.concat([training, lane], ignore_index=True))
    out = cleaner.transform(make_rows(1, "B", "A", distance=305.0))
    assert out["distance_repaired"].iloc[0] == 0
    assert out["distance"].iloc[0] == 305.0


def test_far_off_lane_distance_is_repaired(training):
    out = InputCleaner().fit(training).transform(make_rows(1, "A", "B", distance=500.0))
    assert out["distance_repaired"].iloc[0] == 1
    assert out["distance_repair_source"].iloc[0] == "lane_median"
