"""Checks that were tried and not adopted, kept so their numbers can be reproduced.

    python extra_checks.py      (about 5 minutes; writes results/extra_checks.csv)

1. Gradient boosting settings: four changes to the fixed settings in config.py.
2. Lane effects: one indicator per lane (pickup and delivery pair) in the linear part.
3. Quarter-end ramp: prices climbed through March, June and September by 2 to 4%.
   A calendar input (day of month / 31 in the last month of a quarter, else 0) tests
   whether that pattern carries over from the training quarters to the test ones.

Both on the main and stability tests, with suspect prices dropped and no optional
inputs (the configuration family the pipeline chose).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from freight_rates import config, features, models
from freight_rates.cleaning import InputCleaner, SuspectPriceRule
from freight_rates.data import load_labelled
from freight_rates.evaluation import run_test
from freight_rates.features import FeatureSet

NO_INPUTS = FeatureSet(False, False, trend=False)


class LinearWithLanes(models.LogLinearModel):
    """The linear model plus one indicator per lane (ridge-penalised)."""

    alpha = 3.0

    def _design(self, frame):
        X = super()._design(frame)
        X["lane"] = (frame["pickup"] + " > " + frame["delivery"]).to_numpy()
        return X

    def fit(self, frame, y_log):
        X = self._design(frame)
        numeric = [c for c in X.columns if c not in ("pickup", "delivery", "lane")]
        encode = ColumnTransformer([
            ("num", StandardScaler(), numeric),
            ("cat", OneHotEncoder(handle_unknown="ignore"), ["pickup", "delivery", "lane"]),
        ])
        self.pipe_ = make_pipeline(encode, Ridge(alpha=self.alpha)).fit(X, y_log)
        return self


class LinearWithLanesPlusBoosted(models.LinearPlusBoosted):
    def __init__(self, features, robust=False):
        super().__init__(features, robust)
        self.linear = LinearWithLanes(features, robust)


def with_quarter_end_ramp(frame, fs):
    out = features.optional_columns(frame, fs)
    month = frame["date"].dt.month
    out["quarter_end_ramp"] = np.where(month % 3 == 0, frame["date"].dt.day / 31.0, 0.0)
    return out


def main():
    labelled = load_labelled()
    ref_cleaner = InputCleaner().fit(labelled)
    ref_rule = SuspectPriceRule().fit(ref_cleaner.transform(labelled))
    rows = []

    def record(check, variant, model):
        for split in ("main", "stability"):
            s = run_test(models.Candidate(model, "drop", NO_INPUTS), labelled, split, ref_cleaner, ref_rule).scores
            rows.append({"check": check, "variant": variant, "model": model, "split": split,
                         "MAE_all": s["MAE_all"], "MAE_clean": s["MAE_clean"], "MAPE_pct_clean": s["MAPE_pct_clean"]})
            print(rows[-1], flush=True)

    fixed = dict(config.GBM_PARAMS)
    for variant, change in (("settings in config.py", {}), ("max_iter 800", {"max_iter": 800}),
                            ("max_leaf_nodes 63", {"max_leaf_nodes": 63}), ("min_samples_leaf 20", {"min_samples_leaf": 20}),
                            ("learning_rate 0.1", {"learning_rate": 0.1})):
        config.GBM_PARAMS.clear()
        config.GBM_PARAMS.update(fixed, **change)
        for model in ("gbm", "linear_gbm"):
            record("boosting settings", variant, model)
    config.GBM_PARAMS.clear()
    config.GBM_PARAMS.update(fixed)

    originals = dict(models.MODELS)
    models.MODELS.update(linear=LinearWithLanes, linear_gbm=LinearWithLanesPlusBoosted)
    for model in ("linear", "linear_gbm"):
        record("lane indicators in the linear part", "with lane indicators", model)
    models.MODELS.update(originals)

    original_columns = models.optional_columns
    models.optional_columns = with_quarter_end_ramp
    for model in ("linear", "linear_gbm"):
        record("quarter-end ramp input", "with quarter-end ramp", model)
    models.optional_columns = original_columns

    config.RESULTS_DIR.mkdir(exist_ok=True)
    pd.DataFrame(rows).round(4).to_csv(config.RESULTS_DIR / "extra_checks.csv", index=False, lineterminator="\n")


if __name__ == "__main__":
    main()
