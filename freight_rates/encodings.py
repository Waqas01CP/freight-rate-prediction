"""Historical rate of the lane, the pickup city and the delivery city (the ``history`` input).

The encoded quantity is a load's *relative rate*: log rate per mile minus the median
log rate per mile of loads with the same equipment in the same distance band (20
bands of equal row count). Removing equipment and distance leaves what is specific
to where the load goes. For each lane, pickup city and delivery city the encoding is
the median relative rate of the training loads in that group (missing when the group
has fewer than ``MIN_ROWS`` loads; the trees handle missing values natively).

For linear_gbm the trees learn what the linear part leaves unexplained, so there
the encoded quantity is that residual (``relative=False``): the lane's and cities'
median residual.

These are learned from prices, so two rules prevent leakage:

* Only the training rows of a test (or all labelled rows for the final model) are
  used to build the tables applied to test or validation rows.
* A training row never sees its own price: its encoding comes from a table built on
  the other folds of a 5-fold split of the training rows (out-of-fold). The folds are
  shuffled within the training window, so a training row's encoding can draw on
  prices from later in that window, while a test row's uses only earlier months. The
  size of that difference is not measured. An in-fold
  encoding would include the row's own price, let the model learn to trust it, and
  flatter every test.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from . import config

GROUPS = {"lane": ["pickup", "delivery"], "pickup_city": ["pickup"], "delivery_city": ["delivery"]}
COLUMNS = [f"history_{g}" for g in GROUPS]
MIN_ROWS = 3
FOLDS = 5


class HistoryEncoder:
    def __init__(self, relative: bool = True):
        self.relative = relative

    def fit(self, frame: pd.DataFrame, target) -> "HistoryEncoder":
        """``target``: log price (relative=True) or the value to encode directly."""
        if self.relative:
            log_rpm = np.asarray(target) - np.log(frame["distance"].to_numpy())
            self.band_edges_ = np.unique(np.quantile(frame["distance"], np.linspace(0, 1, 21)))
            keys = pd.DataFrame({"equipment": frame["equipment"].to_numpy(),
                                 "band": self._band(frame["distance"]), "log_rpm": log_rpm})
            self.reference_ = keys.groupby(["equipment", "band"])["log_rpm"].median()
            value = log_rpm - self._reference(frame)
        else:
            value = np.asarray(target)
        data = frame[["pickup", "delivery"]].assign(relative=value)
        self.tables_ = {}
        for name, cols in GROUPS.items():
            stats = data.groupby(cols)["relative"].agg(["median", "size"])
            self.tables_[name] = stats.loc[stats["size"] >= MIN_ROWS, "median"]
        return self

    def _band(self, distance) -> np.ndarray:
        return np.clip(np.searchsorted(self.band_edges_, distance, side="right") - 1, 0, len(self.band_edges_) - 2)

    def _reference(self, frame) -> np.ndarray:
        key = pd.MultiIndex.from_arrays([frame["equipment"], self._band(frame["distance"])])
        ref = self.reference_.reindex(key).to_numpy()
        # an equipment and band never seen: fall back to the equipment's median
        fallback = frame["equipment"].map(self.reference_.groupby(level=0).median()).to_numpy()
        return np.where(np.isnan(ref), fallback, ref)

    def transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(index=frame.index)
        for name, cols in GROUPS.items():
            key = pd.MultiIndex.from_frame(frame[cols]) if len(cols) > 1 else frame[cols[0]]
            out[f"history_{name}"] = self.tables_[name].reindex(key).to_numpy()
        return out

    def out_of_fold(self, frame: pd.DataFrame, target) -> pd.DataFrame:
        """Encodings for the training rows, each from the folds it is not in."""
        out = pd.DataFrame(index=frame.index, columns=COLUMNS, dtype=float)
        y = np.asarray(target)
        for fit_idx, enc_idx in KFold(FOLDS, shuffle=True, random_state=config.SEED).split(frame):
            enc = HistoryEncoder(self.relative).fit(frame.iloc[fit_idx], y[fit_idx])
            out.iloc[enc_idx] = enc.transform(frame.iloc[enc_idx]).to_numpy()
        return out


def recency_weights(dates: pd.Series, half_life_days: int) -> np.ndarray | None:
    """0.5 ** (age / half-life), age in days before the last date. None if no weighting."""
    if not half_life_days:
        return None
    age = (dates.max() - dates).dt.days.to_numpy()
    return 0.5 ** (age / half_life_days)
