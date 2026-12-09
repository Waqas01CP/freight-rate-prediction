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
    """Decision D5: each December date gets that date's mean market_index and
    quote_signal over the validation loads of the same date (missing values ignored).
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


def fit_final(candidate: Candidate, labelled: pd.DataFrame) -> RatePipeline:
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


def predict_december(pipe: RatePipeline, december: pd.DataFrame, fill: pd.DataFrame) -> pd.DataFrame:
    inputs = december.drop(columns=["predicted_rate"]).copy()
    inputs["market_index"] = fill["market_index"].to_numpy()
    inputs["quote_signal"] = fill["quote_signal"].to_numpy()
    # Coordinates are not in the chart file; the cleaner adds each city's coordinates
    # as seen in the labelled data.
    out = december.copy()
    out["predicted_rate"] = np.round(pipe.predict(inputs), 2)
    out["date"] = out["date"].dt.strftime("%Y-%m-%d")
    return out[DECEMBER_COLUMNS]
