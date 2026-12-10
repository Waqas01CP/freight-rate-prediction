"""The candidate models and the pipeline that wraps cleaning around them.

All models learn log(price) and return log(price); ``RatePipeline`` turns that back
into dollars. ``robust=True`` switches each model to a loss that resists outliers
(one of the three treatments of suspect prices; the others drop or keep them).

* ``LaneMedianBaseline``  usual rate per mile of the lane times distance.
* ``LogLinearModel``      linear regression on log price.
* ``BoostedModel``        gradient boosting on log price, time trend as a plain input.
* ``LinearPlusBoosted``   linear regression first, then gradient boosting on what it
                          leaves unexplained. Trees cannot carry a trend beyond the last
                          month they saw; here the linear part carries it and the trees
                          only learn non-linear effects that do not depend on time.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import HuberRegressor, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import config
from .cleaning import InputCleaner, SuspectPriceRule
from .encodings import HistoryEncoder, recency_weights
from .features import FeatureSet, base_columns, optional_columns

TREATMENTS = ["drop", "robust", "keep"]


# ---------------------------------------------------------------------------
# Model 1: lane median baseline
# ---------------------------------------------------------------------------
class LaneMedianBaseline:
    """Median rate per mile of (pickup, delivery, equipment) times distance.

    Thin or unseen groups fall back to the lane's median adjusted for equipment, then
    to the equipment's median in the same distance band. Uses no time information, so
    it predicts every future month at the average level of the training months.
    """

    def __init__(self, features: FeatureSet, robust: bool = False):
        self.features = features  # unused: the baseline only looks at lane and distance

    def fit(self, frame: pd.DataFrame, y_log: pd.Series) -> "LaneMedianBaseline":
        rpm = np.exp(y_log) / frame["distance"]
        keys = frame[["pickup", "delivery", "equipment"]].assign(rpm=rpm)

        stats = keys.groupby(["pickup", "delivery", "equipment"])["rpm"].agg(["median", "size"])
        self.lane_eq_ = stats.loc[stats["size"] >= config.MIN_GROUP_ROWS, "median"]
        stats = keys.groupby(["pickup", "delivery"])["rpm"].agg(["median", "size"])
        self.lane_ = stats.loc[stats["size"] >= config.MIN_GROUP_ROWS, "median"]
        overall = rpm.median()
        self.equipment_factor_ = keys.groupby("equipment")["rpm"].median() / overall

        self.band_edges_ = np.unique(np.quantile(frame["distance"], np.linspace(0, 1, 11)))
        keys["band"] = self._band(frame["distance"])
        self.eq_band_ = keys.groupby(["equipment", "band"])["rpm"].median()
        return self

    def _band(self, distance):
        return np.clip(np.searchsorted(self.band_edges_, distance, side="right") - 1, 0, len(self.band_edges_) - 2)

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        idx = frame.index
        lane_eq = self.lane_eq_.reindex(pd.MultiIndex.from_frame(frame[["pickup", "delivery", "equipment"]]))
        lane = self.lane_.reindex(pd.MultiIndex.from_frame(frame[["pickup", "delivery"]]))
        lane = lane.to_numpy() * frame["equipment"].map(self.equipment_factor_).to_numpy()
        band = self.eq_band_.reindex(pd.MultiIndex.from_arrays([frame["equipment"], self._band(frame["distance"])]))
        rpm = pd.Series(lane_eq.to_numpy(), index=idx).fillna(pd.Series(lane, index=idx))
        rpm = rpm.fillna(pd.Series(band.to_numpy(), index=idx))
        return np.log(rpm.to_numpy() * frame["distance"].to_numpy())


# ---------------------------------------------------------------------------
# Model 2: linear regression on log price
# ---------------------------------------------------------------------------
class LogLinearModel:
    """Linear regression on log price.

    Inputs: log distance, equipment, weight and its flags, coordinates, day of week,
    the optional inputs of the feature set, and one indicator per pickup city and per
    delivery city. A city never seen in training gets no indicator, so its location
    effect comes from the coordinates alone. Ridge (squared loss) by default; Huber
    loss when robust, which caps the influence of rows with very large residuals.
    The ``history`` input is for tree models only and is ignored here; ``recency``
    weights the training rows.
    """

    def __init__(self, features: FeatureSet, robust: bool = False):
        self.features = features
        self.robust = robust

    def _design(self, frame: pd.DataFrame) -> pd.DataFrame:
        X = pd.concat([base_columns(frame), optional_columns(frame, self.features)], axis=1)
        X["pickup"] = frame["pickup"].to_numpy()
        X["delivery"] = frame["delivery"].to_numpy()
        return X

    def fit(self, frame: pd.DataFrame, y_log: pd.Series) -> "LogLinearModel":
        X = self._design(frame)
        numeric = [c for c in X.columns if c not in ("pickup", "delivery")]
        encode = ColumnTransformer(
            [
                ("num", StandardScaler(), numeric),
                ("city", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["pickup", "delivery"]),
            ]
        )
        regressor = (
            HuberRegressor(epsilon=1.35, alpha=1.0, max_iter=2000)
            if self.robust
            else Ridge(alpha=1.0)
        )
        self.pipe_ = make_pipeline(encode, regressor)
        weights = recency_weights(frame["date"], self.features.recency)
        fit_params = {} if weights is None else {f"{self.pipe_.steps[-1][0]}__sample_weight": weights}
        self.pipe_.fit(X, y_log, **fit_params)
        return self

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        return self.pipe_.predict(self._design(frame))


# ---------------------------------------------------------------------------
# Model 3: gradient boosting
# ---------------------------------------------------------------------------
def _boosting(robust: bool) -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(
        loss="absolute_error" if robust else "squared_error",
        random_state=config.SEED,
        **config.GBM_PARAMS,
    )


class _TreeInputs:
    """Design for the tree stage: base columns, optional inputs, and the lane and city
    history (out-of-fold for training rows, see encodings.py)."""

    def __init__(self, features: FeatureSet, relative: bool = True):
        self.features = features
        self.relative = relative

    def fit_transform(self, frame, target) -> pd.DataFrame:
        X = pd.concat([base_columns(frame), optional_columns(frame, self.features)], axis=1)
        if self.features.history:
            self.encoder_ = HistoryEncoder(self.relative).fit(frame, target)
            X = pd.concat([X, self.encoder_.out_of_fold(frame, target)], axis=1)
        return X

    def transform(self, frame) -> pd.DataFrame:
        X = pd.concat([base_columns(frame), optional_columns(frame, self.features)], axis=1)
        if self.features.history:
            X = pd.concat([X, self.encoder_.transform(frame)], axis=1)
        return X


class BoostedModel:
    """Gradient boosting on log price; date inputs are ordinary inputs to the trees."""

    def __init__(self, features: FeatureSet, robust: bool = False):
        self.features = features
        self.robust = robust

    def fit(self, frame, y_log):
        self.inputs_ = _TreeInputs(self.features)
        X = self.inputs_.fit_transform(frame, y_log)
        self.model_ = _boosting(self.robust).fit(X, y_log, sample_weight=recency_weights(frame["date"],
                                                                                          self.features.recency))
        return self

    def predict(self, frame):
        return self.model_.predict(self.inputs_.transform(frame))


class LinearPlusBoosted:
    """Linear model for the main effects and any date inputs, boosting for what is left.

    The boosting stage never sees an input built from the calendar date (trend,
    early-year or quarter-end marker), so its correction is the same in any month
    and only the linear part decides how the date moves the price.
    """

    def __init__(self, features: FeatureSet, robust: bool = False):
        self.features = features
        self.robust = robust
        self.linear = LogLinearModel(features, robust)
        self.no_dates = features.without_dates()

    def fit(self, frame, y_log):
        self.linear.fit(frame, y_log)
        residual = y_log - self.linear.predict(frame)
        self.inputs_ = _TreeInputs(self.no_dates, relative=False)
        X = self.inputs_.fit_transform(frame, residual)
        self.booster_ = _boosting(self.robust).fit(X, residual, sample_weight=recency_weights(
            frame["date"], self.features.recency))
        return self

    def predict(self, frame):
        return self.linear.predict(frame) + self.booster_.predict(self.inputs_.transform(frame))


MODELS = {
    "baseline": LaneMedianBaseline,
    "linear": LogLinearModel,
    "gbm": BoostedModel,
    "linear_gbm": LinearPlusBoosted,
}


# ---------------------------------------------------------------------------
# One candidate = model + suspect-price treatment + feature set
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Candidate:
    model: str
    treatment: str
    features: FeatureSet

    @property
    def name(self) -> str:
        return f"{self.model} | {self.treatment} | {self.features.name}"


class RatePipeline:
    """Cleaning, suspect-price treatment and model, fitted together on one frame.

    ``fit`` sees only the rows it is given; every learned value (repair values,
    suspect thresholds' reference rates, encodings, scalers, model weights) comes
    from them. ``predict`` never needs a price.
    """

    def __init__(self, candidate: Candidate, distance_rule: str = "lane"):
        self.candidate = candidate
        self.distance_rule = distance_rule

    def fit(self, labelled: pd.DataFrame) -> "RatePipeline":
        self.cleaner_ = InputCleaner(self.distance_rule).fit(labelled)
        clean = self.cleaner_.transform(labelled)
        self.suspect_rule_ = SuspectPriceRule().fit(clean)
        suspect = self.suspect_rule_.flag(clean)
        self.n_fit_rows_ = len(clean)
        self.n_suspect_in_fit_ = int(suspect.sum())
        if self.candidate.treatment == "drop":
            clean = clean[~suspect]
        robust = self.candidate.treatment == "robust"
        self.model_ = MODELS[self.candidate.model](self.candidate.features, robust)
        self.model_.fit(clean, np.log(clean[config.TARGET]))
        self.n_model_rows_ = len(clean)
        return self

    def predict(self, frame: pd.DataFrame, context: pd.DataFrame | None = None) -> np.ndarray:
        """``context``: extra input rows used only for date-level means (see cleaning.py)."""
        inputs = frame.drop(columns=[config.TARGET], errors="ignore")
        clean = self.cleaner_.transform(inputs, context)
        return np.exp(self.model_.predict(clean))
