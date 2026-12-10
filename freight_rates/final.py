"""Final model: trained on all labelled loads (Jan to Oct), predicting Nov to Dec.

Writes the two files Spotter's score.py checks:
* validation_predictions.csv          the template filled for all 12,000 loads
* data/december_chart_inputs.csv      the 31 chart rows, filled in place
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import config
from .models import Candidate, RatePipeline

DECEMBER_COLUMNS = ["pickup", "delivery", "distance", "equipment", "weight", "date", "predicted_rate"]


def december_market_fill(december: pd.DataFrame, validation: pd.DataFrame) -> pd.DataFrame:
    """The chart rows carry no market_index or quote_signal, so each December date
    gets that date's mean market_index and quote_signal over the validation loads of
    the same date (missing values ignored).
    Inputs only, never prices."""
    daily = validation.groupby("date").agg(
        market_index=("market_index", "mean"),
        market_index_loads=("market_index", "count"),
        quote_signal=("quote_signal", "mean"),
        quote_signal_loads=("quote_signal", "count"),
    )
    fill = daily.reindex(december["date"]).reset_index()
    if fill[["market_index", "quote_signal"]].isna().any().any():
        raise ValueError("a December date has no validation loads to take market inputs from")
    return fill


class EnsemblePipeline:
    """Fits every member on the same rows; predicts the mean of their predictions."""

    def __init__(self, members):
        self.members = members

    def fit(self, labelled: pd.DataFrame) -> "EnsemblePipeline":
        self.pipes_ = [RatePipeline(m).fit(labelled) for m in self.members]
        first = self.pipes_[0]
        self.cleaner_ = first.cleaner_
        self.n_fit_rows_, self.n_model_rows_, self.n_suspect_in_fit_ = (
            first.n_fit_rows_, first.n_model_rows_, first.n_suspect_in_fit_)
        return self

    def predict(self, frame: pd.DataFrame, context: pd.DataFrame | None = None) -> np.ndarray:
        return np.mean([p.predict(frame, context) for p in self.pipes_], axis=0)


def fit_final(candidate, labelled: pd.DataFrame):
    if getattr(candidate, "model", "") == "blend":
        from .blend import BlendPipeline  # imported here: blend.py builds on this module

        return BlendPipeline(candidate).fit(labelled)
    if getattr(candidate, "model", "") == "ensemble":
        return EnsemblePipeline(list(candidate.members)).fit(labelled)
    return RatePipeline(candidate).fit(labelled)


def predict_validation(pipe: RatePipeline, validation: pd.DataFrame) -> pd.DataFrame:
    template = pd.read_csv(config.TEMPLATE_CSV)
    if not template["load_id"].equals(validation["load_id"]):
        raise ValueError("template and validation load_ids differ")
    predicted = pipe.predict(validation)
    if not (np.isfinite(predicted).all() and (predicted > 0).all()):
        raise ValueError("final predictions must all be positive and finite")
    template["predicted_rate"] = np.round(predicted, 2)
    return template


def december_model_inputs(december: pd.DataFrame, fill: pd.DataFrame) -> pd.DataFrame:
    """The chart rows as the model receives them: the fixed inputs plus the date-mean fills above."""
    inputs = december.drop(columns=["predicted_rate"]).copy()
    inputs["market_index"] = fill["market_index"].to_numpy()
    inputs["quote_signal"] = fill["quote_signal"].to_numpy()
    return inputs


def predict_december(pipe: RatePipeline, december: pd.DataFrame, fill: pd.DataFrame,
                     validation: pd.DataFrame) -> pd.DataFrame:
    inputs = december_model_inputs(december, fill)
    # Coordinates are not in the chart file; the cleaner adds each city's coordinates
    # as seen in the labelled data. The validation loads are passed as context so
    # date-level inputs (the market_index deviation) see every Nov-Dec date.
    out = december.copy()
    out["predicted_rate"] = np.round(pipe.predict(inputs, context=validation), 2)
    out["date"] = out["date"].dt.strftime("%Y-%m-%d")
    return out[DECEMBER_COLUMNS]


def predict_without_quarter_end(pipe: RatePipeline, frame: pd.DataFrame, context: pd.DataFrame | None = None):
    """Predictions from the same fitted model with the quarter-end marker set to 0.

    Used only to report what the marker does to the December predictions; the
    submitted predictions keep it.
    """
    from . import features

    original = features.quarter_end
    features.quarter_end = lambda dates: pd.Series(0.0, index=dates.index)
    try:
        return pipe.predict(frame, context)
    finally:
        features.quarter_end = original
