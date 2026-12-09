"""Turning cleaned rows into model inputs.

Every model predicts log(price). Price is roughly distance times a rate per mile
times multiplicative effects (equipment, market, trend), so in logs those effects
add up and a linear model can learn them; errors also become relative, which suits
prices that range from about $100 to $10,000.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import config

EQUIPMENT = ["Dry Van", "Flatbed", "Reefer"]


@dataclass(frozen=True)
class FeatureSet:
    """Which optional inputs a model sees (decision D4)."""

    market_index: bool
    quote_signal: bool
    trend: bool = True

    @property
    def name(self) -> str:
        parts = ["trend" if self.trend else "no_trend"]
        if self.market_index:
            parts.append("market_index")
        if self.quote_signal:
            parts.append("quote_signal")
        return "+".join(parts)


def base_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """Numeric inputs shared by all models, built from a cleaned frame."""
    out = pd.DataFrame(index=frame.index)
    out["log_distance"] = np.log(frame["distance"])
    for eq in EQUIPMENT:
        out[f"eq_{eq}"] = (frame["equipment"] == eq).astype(int)
    out["weight_k"] = frame["weight"] / 1000.0
    out["weight_missing"] = frame["weight_missing"]
    out["weight_capped"] = frame["weight_capped"]
    for c in ("pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"):
        out[c] = frame[c]
    for d in range(7):
        out[f"dow_{d}"] = (frame["date"].dt.dayofweek == d).astype(int)
    return out


def trend_years(frame: pd.DataFrame) -> pd.Series:
    """Years since 1 Jan 2025: the explicit time-trend feature."""
    return (frame["date"] - pd.Timestamp(config.TREND_ORIGIN)).dt.days / 365.0


def optional_columns(frame: pd.DataFrame, fs: FeatureSet) -> pd.DataFrame:
    out = pd.DataFrame(index=frame.index)
    if fs.trend:
        out["trend_years"] = trend_years(frame)
    if fs.market_index:
        out["market_index"] = frame["market_index"]
    if fs.quote_signal:
        out["quote_signal"] = frame["quote_signal"]
    return out
