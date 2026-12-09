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
# Time-based tests (decision D1). Periods are inclusive month ranges.
# ---------------------------------------------------------------------------
SPLITS = {
    "main": {"train": ("2025-01-01", "2025-08-31"), "test": ("2025-09-01", "2025-10-31")},
    "stability": {"train": ("2025-01-01", "2025-06-30"), "test": ("2025-07-01", "2025-08-31")},
    # Same periods as the main test, but a set of cities is removed from training
    # entirely and the test keeps only loads touching those cities.
    "unseen_city": {"train": ("2025-01-01", "2025-08-31"), "test": ("2025-09-01", "2025-10-31")},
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
# same lane and equipment. Normal loads sit between about 0.87 and 1.10.
SUSPECT_HIGH_RATIO = 2.0
SUSPECT_LOW_RATIO = 0.5
# Fewest rows a lane-and-equipment group needs before its median is trusted.
MIN_GROUP_ROWS = 5

# ---------------------------------------------------------------------------
# Model comparison (decision D6).
# ---------------------------------------------------------------------------
# Order of simplicity, used when two models are "close".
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
