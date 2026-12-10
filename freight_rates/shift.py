"""How different the Nov-Dec inputs are from the labelled inputs (task: shift check).

A classifier learns to tell labelled rows (Jan to Oct) from validation rows (Nov to
Dec) from the inputs alone. If it cannot (AUC near 0.5), the inputs look alike; the
inputs it relies on are the ones whose behaviour differs. It never chooses the model.

Rows of one date share every date-level input, so the folds are whole dates
(GroupKFold): a classifier that could see other rows of the same date would just
recognise the date. Calendar inputs that separate the periods by construction (the
date, month, time trend, early-year marker) are left out; day of week and day of
month are kept because both periods contain every value of them.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

from . import config

FEATURES = ["distance", "weight", "equipment_code", "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon",
            "day_of_week", "day_of_month", "quarter_end_week", "market_index", "market_index_daily_mean",
            "market_dev_trailing", "quote_signal", "quote_signal_daily_mean", "quote_signal_within_day"]


def _inputs(clean: pd.DataFrame) -> pd.DataFrame:
    from .features import quarter_end

    X = pd.DataFrame(index=clean.index)
    for c in ("distance", "weight", "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon", "market_index",
              "market_dev_trailing", "quote_signal", "quote_signal_within_day"):
        X[c] = clean[c]
    X["equipment_code"] = clean["equipment"].map({"Dry Van": 0, "Flatbed": 1, "Reefer": 2})
    X["day_of_week"] = clean["date"].dt.dayofweek
    X["day_of_month"] = clean["date"].dt.day
    X["quarter_end_week"] = quarter_end(clean["date"])
    X["market_index_daily_mean"] = clean.groupby("date")["market_index"].transform("mean")
    X["quote_signal_daily_mean"] = clean.groupby("date")["quote_signal"].transform("mean")
    return X[FEATURES]


def shift_check(labelled_clean: pd.DataFrame, validation_clean: pd.DataFrame):
    """Out-of-fold AUC, permutation importance (drop in AUC) and one-input AUCs."""
    X = pd.concat([_inputs(labelled_clean), _inputs(validation_clean)], ignore_index=True)
    y = np.r_[np.zeros(len(labelled_clean)), np.ones(len(validation_clean))]
    groups = pd.concat([labelled_clean["date"], validation_clean["date"]], ignore_index=True)
    oof = np.zeros(len(X))
    importance = pd.DataFrame(0.0, index=FEATURES, columns=["auc_drop_mean", "auc_drop_std"])
    folds = GroupKFold(n_splits=5)
    for train_idx, test_idx in folds.split(X, y, groups):
        clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, random_state=config.SEED)
        clf.fit(X.iloc[train_idx], y[train_idx])
        oof[test_idx] = clf.predict_proba(X.iloc[test_idx])[:, 1]
        perm = permutation_importance(clf, X.iloc[test_idx], y[test_idx], scoring="roc_auc", n_repeats=3,
                                      random_state=config.SEED)
        importance["auc_drop_mean"] += perm.importances_mean / folds.n_splits
        importance["auc_drop_std"] += perm.importances_std / folds.n_splits
    single = {}
    for f in FEATURES:
        auc = roc_auc_score(y, X[f].fillna(X[f].median()))
        single[f] = max(auc, 1 - auc)
    importance["one_input_auc"] = pd.Series(single)
    importance = importance.sort_values("auc_drop_mean", ascending=False).reset_index(names="input")
    summary = pd.DataFrame([{"rows_labelled": int((y == 0).sum()), "rows_nov_dec": int((y == 1).sum()),
                             "out_of_fold_auc": roc_auc_score(y, oof)}])
    return summary, importance


def similarity_by_test(labelled_clean: pd.DataFrame, validation_clean: pd.DataFrame, periods: dict) -> pd.DataFrame:
    """How well a classifier tells each test period's rows from Nov-Dec rows (lower AUC =
    more alike), and the mean of the two most separating inputs in each."""
    rows = []
    for name, (start, end) in periods.items():
        part = labelled_clean[labelled_clean["date"].between(pd.Timestamp(start), pd.Timestamp(end))]
        X = pd.concat([_inputs(part), _inputs(validation_clean)], ignore_index=True)
        y = np.r_[np.zeros(len(part)), np.ones(len(validation_clean))]
        groups = pd.concat([part["date"], validation_clean["date"]], ignore_index=True)
        oof = np.zeros(len(X))
        for train_idx, test_idx in GroupKFold(n_splits=5).split(X, y, groups):
            clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, random_state=config.SEED)
            clf.fit(X.iloc[train_idx], y[train_idx])
            oof[test_idx] = clf.predict_proba(X.iloc[test_idx])[:, 1]
        rows.append({"period": name, "rows": len(part), "auc_against_nov_dec": roc_auc_score(y, oof),
                     "market_index_mean": part["market_index"].mean(),
                     "quote_signal_daily_mean_std": part.groupby("date")["quote_signal"].mean().std()})
    rows.append({"period": "Nov-Dec", "rows": len(validation_clean), "auc_against_nov_dec": 0.5,
                 "market_index_mean": validation_clean["market_index"].mean(),
                 "quote_signal_daily_mean_std": validation_clean.groupby("date")["quote_signal"].mean().std()})
    return pd.DataFrame(rows)
