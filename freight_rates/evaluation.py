"""Time-based tests, metrics and the paired bootstrap that defines "close".

The rule that matters most here: a test's training rows come only from months before
its test months, and the test rows' prices are used for nothing but scoring.
``make_split`` builds the two parts and ``run_test`` fits on one and scores on the
other; tests/test_leakage.py checks this.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import config
from .data import in_period, touches
from .models import Candidate, RatePipeline


# ---------------------------------------------------------------------------
# Splits
# ---------------------------------------------------------------------------
def held_out_cities(labelled: pd.DataFrame, seed: int = config.SEED) -> list[str]:
    """Cities removed completely from training in the unseen-city test (fixed seed)."""
    cities = sorted(set(labelled["pickup"]) | set(labelled["delivery"]))
    rng = np.random.default_rng(seed)
    return sorted(rng.choice(cities, size=config.N_HELD_OUT_CITIES, replace=False).tolist())


def make_split(labelled: pd.DataFrame, split: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (train, test) for one of the three tests in config.SPLITS."""
    periods = config.SPLITS[split]
    train = labelled[in_period(labelled, periods["train"])]
    test = labelled[in_period(labelled, periods["test"])]
    if split == "unseen_city":
        cities = held_out_cities(labelled)
        train = train[~touches(train, cities)]
        test = test[touches(test, cities)]
    return train.copy(), test.copy()


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def metrics(actual, predicted) -> dict[str, float]:
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    err = predicted - actual
    return {
        "MAE": float(np.mean(np.abs(err))),
        "MAPE_pct": float(np.mean(np.abs(err) / actual) * 100),
        "RMSE": float(np.sqrt(np.mean(err**2))),
    }


def suspect_mask(test: pd.DataFrame, reference_rule) -> np.ndarray:
    """Test rows whose price is suspect, judged by a rule fitted on all labelled data.

    This mask is only used to report a second set of metrics. It never changes what a
    model is trained on, so fitting the rule on all labelled rows is not leakage, and
    it gives every test and every candidate the same definition of a suspect price.
    """
    return reference_rule.flag(test).to_numpy()


@dataclass
class TestResult:
    candidate: Candidate
    split: str
    test: pd.DataFrame  # test rows with the prediction attached
    scores: dict
    n_train: int
    n_train_used: int


def run_test(candidate: Candidate, labelled: pd.DataFrame, split: str, reference_cleaner, reference_rule,
             distance_rule: str = "lane") -> TestResult:
    train, test = make_split(labelled, split)
    pipe = RatePipeline(candidate, distance_rule).fit(train)
    # Date-level inputs (daily means) use every load of the test period, as they would
    # for Nov-Dec: inputs only, never prices. This matters only for the unseen-city
    # test, whose rows are a subset of each date's loads.
    period = labelled.loc[in_period(labelled, config.SPLITS[split]["test"])].drop(columns=[config.TARGET])
    predicted = pipe.predict(test.drop(columns=[config.TARGET]), context=period)
    return score_predictions(candidate, split, test, predicted, reference_cleaner, reference_rule,
                             pipe.n_fit_rows_, pipe.n_model_rows_)


def score_predictions(candidate, split, test, predicted, reference_cleaner, reference_rule,
                      n_train=0, n_train_used=0) -> TestResult:
    """Attach predictions to the test rows and compute every metric (also used for ensembles)."""
    test = test.copy()
    test["predicted"] = predicted
    test["suspect"] = suspect_mask(reference_cleaner.transform(test), reference_rule)
    clean = ~test["suspect"].to_numpy()

    scores = {"split": split, "model": candidate.model, "treatment": candidate.treatment,
              "features": candidate.features.name, "n_test": len(test), "n_test_clean": int(clean.sum())}
    for label, mask in (("all", np.ones(len(test), bool)), ("clean", clean)):
        for k, v in metrics(test.loc[mask, config.TARGET], test.loc[mask, "predicted"]).items():
            scores[f"{k}_{label}"] = v
    scores["n_train"] = n_train
    scores["n_train_used"] = n_train_used
    return TestResult(candidate, split, test, scores, n_train, n_train_used)


# ---------------------------------------------------------------------------
# Seen and unseen lanes
# ---------------------------------------------------------------------------
LANE_MIX = ["lane and equipment seen 5+ times", "lane and equipment seen 1-4 times",
            "lane and equipment never seen, both cities seen", "touches a city never seen"]


def lane_mix(history: pd.DataFrame, frame: pd.DataFrame) -> pd.Series:
    """Category of each row of ``frame`` by how often its lane and equipment, and its
    cities, appear in ``history`` (the training rows of a test, or all labelled rows)."""
    cities = set(history["pickup"]) | set(history["delivery"])
    counts = history.groupby(["pickup", "delivery", "equipment"]).size()
    n = counts.reindex(pd.MultiIndex.from_frame(frame[["pickup", "delivery", "equipment"]])).fillna(0).to_numpy()
    new_city = ~(frame["pickup"].isin(cities) & frame["delivery"].isin(cities)).to_numpy()
    cat = np.where(new_city, LANE_MIX[3], np.where(n >= 5, LANE_MIX[0], np.where(n >= 1, LANE_MIX[1], LANE_MIX[2])))
    return pd.Series(cat, index=frame.index)


# ---------------------------------------------------------------------------
# "Close": paired bootstrap of the MAE difference, resampling whole days
# ---------------------------------------------------------------------------
def _daily_abs_error_diff(test_a: pd.DataFrame, test_b: pd.DataFrame):
    if not test_a.index.equals(test_b.index):
        raise ValueError("bootstrap needs the same test rows for both candidates")
    diff = (test_a["predicted"] - test_a[config.TARGET]).abs() - (test_b["predicted"] - test_b[config.TARGET]).abs()
    by_day = diff.groupby(test_a["date"]).agg(["sum", "size"])
    return float(diff.mean()), by_day["sum"].to_numpy(), by_day["size"].to_numpy()


def paired_day_bootstrap(test_a: pd.DataFrame, test_b: pd.DataFrame, rounds: int = config.BOOTSTRAP_ROUNDS,
                         seed: int = config.SEED) -> dict[str, float]:
    """95% interval of MAE(a) - MAE(b) on the same test rows, resampling days."""
    return paired_day_bootstrap_average([(test_a, test_b)], rounds, seed)


def paired_day_bootstrap_average(pairs, rounds: int = config.BOOTSTRAP_ROUNDS,
                                 seed: int = config.SEED) -> dict[str, float]:
    """95% interval of the average over several tests of MAE(a) - MAE(b).

    ``pairs`` holds one (test_a, test_b) per test: the same test rows predicted by two
    configurations. Each round resamples whole days, with replacement, inside each
    test separately (loads on the same day share market conditions, so their errors
    are not independent), recomputes each test's MAE difference and averages them
    with equal weight, as the choice rule does. Two configurations are "close" when
    the interval contains zero: the tests cannot tell them apart.
    """
    rng = np.random.default_rng(seed)
    point, boot = [], np.zeros(rounds)
    for test_a, test_b in pairs:
        mean_diff, sums, sizes = _daily_abs_error_diff(test_a, test_b)
        point.append(mean_diff)
        picks = rng.integers(0, len(sums), size=(rounds, len(sums)))
        boot += sums[picks].sum(axis=1) / sizes[picks].sum(axis=1)
    boot /= len(pairs)
    low, high = np.percentile(boot, [2.5, 97.5])
    return {"mae_diff": float(np.mean(point)), "ci_low": float(low), "ci_high": float(high),
            "close": bool(low <= 0 <= high)}


# ---------------------------------------------------------------------------
# Where the error comes from: the day's price level, or the load itself
# ---------------------------------------------------------------------------
def error_decomposition(test: pd.DataFrame) -> dict[str, float]:
    """Split the log error of rows without suspect prices into a day-level part and the rest.

    log error = log(predicted / actual). Its mean over each date is the day-level part
    (the whole day priced too high or too low); what remains is the within-day part.
    "MAE with a perfect daily level" removes the day-level part from every prediction:
    it is the error the model would still make if it knew each day's price level.
    """
    t = test[~test["suspect"]]
    log_err = np.log(t["predicted"] / t[config.TARGET])
    day = log_err.groupby(t["date"]).transform("mean")
    perfect_level = t["predicted"] * np.exp(-day)
    return {
        "rows": len(t),
        "log_error_std": float(log_err.std()),
        "day_level_std": float(day.std()),
        "within_day_std": float((log_err - day).std()),
        "day_level_share_of_variance_pct": float(100 * day.var() / log_err.var()),
        "mean_log_error_pct": float(100 * log_err.mean()),
        "MAE_clean": float((t["predicted"] - t[config.TARGET]).abs().mean()),
        "MAE_clean_with_perfect_daily_level": float((perfect_level - t[config.TARGET]).abs().mean()),
    }
