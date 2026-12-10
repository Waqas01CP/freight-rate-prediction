"""Turning cleaned rows into model inputs.

Every model predicts log(price). Price is roughly distance times a rate per mile
times multiplicative effects (equipment, market, date), so in logs those effects
add up and a linear model can learn them; errors also become relative, which suits
prices that range from about $100 to $10,000.

Optional inputs (each is kept only if it wins under the choice rule):

* ``trend``             years since 1 Jan 2025.
* ``market_index``      the index as given.
* ``quote_signal``      the signal as given.
* ``market_deviation``  "trailing" or "centred": the date's mean market_index minus
                        a 7-day mean of daily means (computed in cleaning.py). It keeps
                        the index's day-to-day movement and removes its level.
* ``early_year``        "jan_feb": 1 before 1 March, else 0. "ramp": 1 on 1 January
                        falling in a straight line to 0 on 1 March, else 0. Lets the
                        model learn the lower early-year level separately, so later
                        dates are predicted at the level from March on.
* ``quarter_end``       1 in the last 7 days of March, June, September and December.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from . import config

EQUIPMENT = ["Dry Van", "Flatbed", "Reefer"]


@dataclass(frozen=True)
class FeatureSet:
    """Which optional inputs a model sees."""

    market_index: bool
    quote_signal: bool
    trend: bool = True
    market_deviation: str = ""  # "", "trailing" or "centred"
    early_year: str = ""  # "", "jan_feb" or "ramp"
    quarter_end: bool = False

    @property
    def name(self) -> str:
        parts = ["trend" if self.trend else "no_trend"]
        if self.market_index:
            parts.append("market_index")
        if self.quote_signal:
            parts.append("quote_signal")
        if self.market_deviation:
            parts.append(f"market_dev_{self.market_deviation}")
        if self.early_year:
            parts.append(f"early_year_{self.early_year}")
        if self.quarter_end:
            parts.append("quarter_end")
        return "+".join(parts)

    @property
    def n_inputs(self) -> int:
        return sum(bool(v) for v in (self.trend, self.market_index, self.quote_signal,
                                     self.market_deviation, self.early_year, self.quarter_end))

    def without_newer_inputs(self) -> "FeatureSet":
        """Only trend, market_index and quote_signal (the stage 1 inputs)."""
        return replace(self, market_deviation="", early_year="", quarter_end=False)

    def with_newer_inputs_of(self, other: "FeatureSet") -> "FeatureSet":
        """This set's stage 1 inputs plus ``other``'s newer inputs."""
        return replace(self, market_deviation=other.market_deviation, early_year=other.early_year,
                       quarter_end=other.quarter_end)

    def without_dates(self) -> "FeatureSet":
        """The same set without the inputs built from the calendar date."""
        return replace(self, trend=False, early_year="", quarter_end=False)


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


def early_year(dates: pd.Series, form: str) -> pd.Series:
    end = pd.Timestamp(config.EARLY_YEAR_END)
    if form == "jan_feb":
        return (dates < end).astype(float)
    if form == "ramp":
        span = (end - pd.Timestamp(config.TREND_ORIGIN)).days
        return ((end - dates).dt.days / span).clip(lower=0.0)
    raise ValueError(form)


def quarter_end(dates: pd.Series) -> pd.Series:
    last_days = dates.dt.days_in_month - dates.dt.day < config.QUARTER_END_DAYS
    return ((dates.dt.month % 3 == 0) & last_days).astype(float)


def optional_columns(frame: pd.DataFrame, fs: FeatureSet) -> pd.DataFrame:
    out = pd.DataFrame(index=frame.index)
    if fs.trend:
        out["trend_years"] = trend_years(frame)
    if fs.market_index:
        out["market_index"] = frame["market_index"]
    if fs.quote_signal:
        out["quote_signal"] = frame["quote_signal"]
    if fs.market_deviation:
        out["market_deviation"] = frame[f"market_dev_{fs.market_deviation}"]
    if fs.early_year:
        out["early_year"] = early_year(frame["date"], fs.early_year)
    if fs.quarter_end:
        out["quarter_end"] = quarter_end(frame["date"])
    return out
