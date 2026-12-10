"""Paths, fixed seeds and every tunable constant of the pipeline in one place.

Each threshold below is justified by a measurement written to ``results/`` when
``python run_pipeline.py`` runs, so a reviewer can trace any number back to data.
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures"

TRAIN_TEST_CSV = DATA_DIR / "train_test.csv"
VALIDATION_CSV = DATA_DIR / "validation.csv"
TEMPLATE_CSV = DATA_DIR / "validation_predictions_template.csv"
DECEMBER_CSV = DATA_DIR / "december_chart_inputs.csv"
PREDICTIONS_CSV = ROOT / "validation_predictions.csv"

TARGET = "posted_rate"

# One seed for everything random (held-out cities, boosting, bootstrap).
SEED = 42

# Day zero of the time-trend feature. The trend is measured in years from here.
TREND_ORIGIN = "2025-01-01"

# ---------------------------------------------------------------------------
# Optional date-based inputs (each is kept only if it wins under the choice rule).
# ---------------------------------------------------------------------------
# Early-year marker: the labelled price level climbs through January and February
# and is flat from March on. The marker is 1 on 1 Jan and reaches 0 on this date.
EARLY_YEAR_END = "2025-03-01"
# Quarter-end marker: the last days of March, June, September and December.
QUARTER_END_DAYS = 7
# market_index daily deviation: each date's mean index minus the mean of the daily
# means over a 7-day window (one of each weekday), which removes the index's level.
MARKET_DEVIATION_WINDOW_DAYS = 7

# ---------------------------------------------------------------------------
# Tests. Periods are inclusive. The three forward tests train on earlier months
# and test on the two months after, like the real task (Jan to Oct, then Nov to Dec).
# ---------------------------------------------------------------------------
SPLITS = {
    "may_jun": {"train": ("2025-01-01", "2025-04-30"), "test": ("2025-05-01", "2025-06-30")},
    "jul_aug": {"train": ("2025-01-01", "2025-06-30"), "test": ("2025-07-01", "2025-08-31")},
    "sep_oct": {"train": ("2025-01-01", "2025-08-31"), "test": ("2025-09-01", "2025-10-31")},
    # Same periods as sep_oct, but a set of cities is removed from training entirely
    # and the test keeps only loads touching those cities. Reported, never used to choose.
    "unseen_city": {"train": ("2025-01-01", "2025-08-31"), "test": ("2025-09-01", "2025-10-31")},
    # October checks, never used to choose a configuration. oct_after_sep is the
    # closest test to the final model (which trains up to the last labelled month) and
    # is one of the two tests that set the blend weight; oct_skip_sep is the same
    # October without September in training, report only.
    "oct_after_sep": {"train": ("2025-01-01", "2025-09-30"), "test": ("2025-10-01", "2025-10-31")},
    "oct_skip_sep": {"train": ("2025-01-01", "2025-08-31"), "test": ("2025-10-01", "2025-10-31")},
}
FORWARD_TESTS = ["may_jun", "jul_aug", "sep_oct"]
REPORT_ONLY_TESTS = ["oct_after_sep", "oct_skip_sep"]
# The tests whose market_index level is closest to Nov-Dec's; they decide the weight
# of the final blend (see freight_rates/blend.py).
WEIGHT_DECIDING_TESTS = ["sep_oct", "oct_after_sep"]
# The forward test closest to the task (its training data ends where it ends),
# used for the per-load figures.
LATEST_TEST = "sep_oct"
TEST_LABELS = {
    "may_jun": "Jan-Apr to May-Jun",
    "jul_aug": "Jan-Jun to Jul-Aug",
    "sep_oct": "Jan-Aug to Sep-Oct",
    "unseen_city": "Unseen cities (Jan-Aug to Sep-Oct)",
    "oct_after_sep": "Jan-Sep to Oct (used to set the weight)",
    "oct_skip_sep": "Jan-Aug to Oct (report only)",
}
# Validation has 8 cities that never appear in the labelled data, so the
# unseen-city test holds out the same number of labelled cities.
N_HELD_OUT_CITIES = 8

# ---------------------------------------------------------------------------
# Cleaning rules (see freight_rates/cleaning.py for the reasoning).
# ---------------------------------------------------------------------------
# Distance check on a known lane: recorded distance over the lane's median distance.
# Observed range in all 60,000 rows: 0.76 to 1.29, and prices follow it.
MIN_DISTANCE_TO_LANE = 0.6
MAX_DISTANCE_TO_LANE = 1.6
# A lane (any equipment) counts as known once it has this many rows in the fitted data.
MIN_LANE_ROWS = 3
# Distance check on an unseen lane: road over straight-line distance. A road cannot
# be shorter than the straight line; for long hauls the ratio stays below 1.34, and
# short hauls get an allowance because their coordinates are imprecise relative to
# the trip (70 miles is also the shortest distance in the data).
MIN_ROAD_TO_STRAIGHT_RATIO = 1.0
MAX_ROAD_TO_STRAIGHT_RATIO = 1.6
SHORT_HAUL_ALLOWANCE_MILES = 70.0
# Weights recorded at exactly this value look capped: the true weight is unknown.
WEIGHT_CAP = 47_500.0

# Suspect price rule: rate per mile divided by the median rate per mile of the
# same lane and equipment. Unflagged loads sit between 0.807 and 1.219 of it, and no
# load falls between 0.5 and 0.8 or between 1.3 and 2.0
# (results/data_quality_suspect_by_overview.csv).
SUSPECT_HIGH_RATIO = 2.0
SUSPECT_LOW_RATIO = 0.5
# Fewest rows a lane-and-equipment group needs before its median is trusted.
MIN_GROUP_ROWS = 5

# ---------------------------------------------------------------------------
# Model comparison.
# ---------------------------------------------------------------------------
# Order of simplicity, used when two configurations are "close".
MODEL_SIMPLICITY = ["baseline", "linear", "gbm", "linear_gbm"]
# Blocks of the paired bootstrap are whole days, because loads on the same day
# share market conditions and their errors are correlated.
BOOTSTRAP_ROUNDS = 2000

GBM_PARAMS = {
    "max_iter": 400,
    "learning_rate": 0.05,
    "max_leaf_nodes": 31,
    "min_samples_leaf": 40,
    "l2_regularization": 1.0,
    "early_stopping": False,
}
