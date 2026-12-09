"""Loading the raw files and small helpers shared by every module."""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import config

EARTH_RADIUS_MILES = 3958.8


def load_labelled() -> pd.DataFrame:
    """Jan to Oct 2025 loads with their posted_rate (the target)."""
    return _read(config.TRAIN_TEST_CSV)


def load_validation() -> pd.DataFrame:
    """Nov to Dec 2025 loads that need a prediction (no posted_rate)."""
    return _read(config.VALIDATION_CSV)


def load_december_inputs() -> pd.DataFrame:
    """The 31 fixed December rows behind Spotter's chart (no coordinates or market inputs)."""
    return _read(config.DECEMBER_CSV)


def _read(path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    frame["date"] = pd.to_datetime(frame["date"])
    return frame


def haversine_miles(lat1, lon1, lat2, lon2) -> np.ndarray:
    """Straight-line (great-circle) distance in miles between two coordinate arrays."""
    lat1, lon1, lat2, lon2 = (np.radians(np.asarray(v, dtype=float)) for v in (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * EARTH_RADIUS_MILES * np.arcsin(np.sqrt(a))


def in_period(frame: pd.DataFrame, period: tuple[str, str]) -> pd.Series:
    """Boolean mask of rows whose date falls inside an inclusive (start, end) period."""
    start, end = (pd.Timestamp(d) for d in period)
    return frame["date"].between(start, end)


def touches(frame: pd.DataFrame, cities) -> pd.Series:
    """Rows whose pickup or delivery city is in ``cities``."""
    cities = set(cities)
    return frame["pickup"].isin(cities) | frame["delivery"].isin(cities)
