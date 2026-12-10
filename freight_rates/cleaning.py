"""Cleaning rules. Nothing is dropped here: bad inputs are repaired or filled and flagged.

Two objects, both fitted only on the rows they are given (the training part of a
test, or all labelled rows for the final model), so a test never leaks into them:

``InputCleaner``
    Repairs the inputs every row has, including validation rows:
    * distance: checked against the lane's median distance when the lane is known
      (invalid outside 0.6 to 1.6 times it), otherwise against the straight-line
      distance from the coordinates (invalid if shorter than the straight line or
      longer than 1.6 times it plus 70 miles). An invalid distance is replaced by the
      lane median, or for an unseen lane by the straight line times the typical ratio.
      No row in the data breaks this rule. A simpler rule (road over straight-line
      distance above 1.6) flags 111 labelled and 34 validation rows, but they are
      short lanes (median 51 straight-line miles against 807 for all rows) where the
      coordinates are imprecise relative to the trip, and on loads whose distance is
      off their lane's median, price moves with the recorded distance. So the
      recorded distance is kept. The pipeline measures both rules
      (results/decision_distance_rule.csv, results/data_quality_distance_evidence.csv).
    * weight: negative weights have the shape of the normal weight distribution once
      the sign is flipped, so the sign is flipped. Missing weights are filled with the
      equipment's median weight. Weights of exactly 47,500 look capped, so they keep
      their value but get a flag the models can use.
    * market_index and quote_signal: loads on the same date carry almost the same
      market_index, so a missing value is filled with that date's mean. This uses
      inputs only (never prices), so it may use the rows being predicted.
    * quote_signal within-day part (an optional model input): each load's value minus
      the mean over that date's loads, from the rows transformed and any context rows.
    * market_index daily deviation (an optional model input): the date's mean index
      minus the mean of the daily means over 7 days, one of each weekday, so it keeps
      the day-to-day movement and the weekly cycle and removes the level. "trailing"
      uses the date and the 6 before it; "centred" the 3 before and 3 after. Daily
      means come from the rows being transformed, from any context rows passed in
      (the validation loads, for the December chart) and, for dates those do not
      cover, from the rows the cleaner was fitted on. Inputs only, never prices. A
      date whose window is incomplete (the first 6 days of the data for trailing,
      the first and last 3 for centred) gets 0, meaning "no deviation".

``SuspectPriceRule``
    Flags labelled rows whose price looks corrupted: the rate per mile divided by a
    reference rate per mile is above 2.0 or below 0.5. The reference is the median
    of the same lane and equipment (5+ rows), else of the same lane (3+ rows) times
    the equipment's premium, else of the same equipment and distance band. On all
    labelled rows no ratio falls between 0.5 and 0.8 or between 1.3 and 2.0: the
    unflagged loads sit at 0.81 to 1.22 and the flagged ones below 0.5 or above 2.0
    (medians 0.29 and 3.34), so both thresholds sit in empty gaps and moving them
    within the gaps changes nothing.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import config
from .data import haversine_miles

LANE = ["pickup", "delivery"]
COORDS = ["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"]


class InputCleaner:
    """Learns repair values from one frame and applies them to any frame.

    ``distance_rule`` is "lane" (the rule used) or "straight_ratio" (the simpler rule
    proposed during exploration, kept only so the pipeline can show what it costs).
    """

    def __init__(self, distance_rule: str = "lane"):
        if distance_rule not in ("lane", "straight_ratio"):
            raise ValueError(distance_rule)
        self.distance_rule = distance_rule

    def fit(self, frame: pd.DataFrame) -> "InputCleaner":
        straight = haversine_miles(*(frame[c] for c in COORDS))
        ratio = frame["distance"] / straight
        plausible = ratio.between(config.MIN_ROAD_TO_STRAIGHT_RATIO, config.MAX_ROAD_TO_STRAIGHT_RATIO)

        self.typical_ratio_ = float(ratio[plausible].median())
        lane = frame.groupby(LANE)["distance"].agg(["median", "size"])
        if self.distance_rule == "straight_ratio":
            lane = frame[plausible].groupby(LANE)["distance"].agg(["median", "size"])
        self.lane_distance_ = lane.loc[lane["size"] >= config.MIN_LANE_ROWS, "median"]

        weight = frame["weight"].abs()
        usable_weight = weight.notna() & (weight > 0) & (weight != config.WEIGHT_CAP)
        self.weight_by_equipment_ = weight[usable_weight].groupby(frame.loc[usable_weight, "equipment"]).median()
        self.weight_median_ = float(weight[usable_weight].median())

        self.city_coords_ = _city_coordinates(frame)
        self.date_means_ = {
            col: frame.groupby("date")[col].mean() for col in ("market_index", "quote_signal")
        }
        self.overall_means_ = {col: float(frame[col].mean()) for col in ("market_index", "quote_signal")}
        return self

    def transform(self, frame: pd.DataFrame, context: pd.DataFrame | None = None) -> pd.DataFrame:
        """Repair ``frame``. ``context``: extra input rows used only for daily means."""
        out = frame.copy()
        self._fill_coordinates(out)
        self._repair_distance(out)
        self._repair_weight(out)
        for col in ("market_index", "quote_signal"):
            self._fill_by_date(out, col)
        self._market_deviation(out, context)
        self._quote_within_day(out, context)
        return out

    # -- individual rules -------------------------------------------------

    def _fill_coordinates(self, out: pd.DataFrame) -> None:
        """Rows without coordinates (the December chart rows) get their city's coordinates."""
        for end in ("pickup", "delivery"):
            for axis in ("lat", "lon"):
                col = f"{end}_{axis}"
                looked_up = out[end].map(self.city_coords_[axis])
                out[col] = out[col].fillna(looked_up) if col in out else looked_up
        missing = out[COORDS].isna().any(axis=1)
        if missing.any():
            raise ValueError(f"no coordinates known for {sorted(set(out.loc[missing, 'pickup']) | set(out.loc[missing, 'delivery']))}")

    def _repair_distance(self, out: pd.DataFrame) -> None:
        straight = out["straight_miles"] = haversine_miles(*(out[c] for c in COORDS))
        distance = out["distance"]
        lane_median = pd.Series(
            self.lane_distance_.reindex(pd.MultiIndex.from_frame(out[LANE])).to_numpy(), index=out.index
        )
        if self.distance_rule == "straight_ratio":
            bad = ~(distance / straight).between(config.MIN_ROAD_TO_STRAIGHT_RATIO, config.MAX_ROAD_TO_STRAIGHT_RATIO)
        else:
            to_lane = distance / lane_median
            lane_ok = to_lane.between(config.MIN_DISTANCE_TO_LANE, config.MAX_DISTANCE_TO_LANE)
            line_ok = (distance >= straight * config.MIN_ROAD_TO_STRAIGHT_RATIO) & (
                distance <= straight * config.MAX_ROAD_TO_STRAIGHT_RATIO + config.SHORT_HAUL_ALLOWANCE_MILES
            )
            bad = ~np.where(lane_median.notna(), lane_ok, line_ok)
            bad = pd.Series(bad, index=out.index) | distance.isna() | (distance <= 0)
        replacement = lane_median.fillna(out["straight_miles"] * self.typical_ratio_)
        out["distance_original"] = out["distance"]
        out["distance_repaired"] = bad.astype(int)
        out["distance_repair_source"] = np.where(
            ~bad, "", np.where(lane_median.notna(), "lane_median", "straight_line_x_typical_ratio")
        )
        out["distance"] = out["distance"].where(~bad, replacement)

    def _repair_weight(self, out: pd.DataFrame) -> None:
        weight = out["weight"]
        out["weight_negative"] = (weight < 0).astype(int)
        out["weight_missing"] = weight.isna().astype(int)
        weight = weight.abs()
        fill = out["equipment"].map(self.weight_by_equipment_).fillna(self.weight_median_)
        out["weight"] = weight.fillna(fill)
        out["weight_capped"] = (out["weight"] == config.WEIGHT_CAP).astype(int)

    def _fill_by_date(self, out: pd.DataFrame, col: str) -> None:
        if col not in out:
            out[col] = np.nan
        out[f"{col}_missing"] = out[col].isna().astype(int)
        # 1) mean of the same date among the rows being transformed (inputs only)
        same_date = out.groupby("date")[col].transform("mean")
        # 2) mean of the same date in the rows the cleaner was fitted on
        fitted_date = out["date"].map(self.date_means_[col])
        out[col] = out[col].fillna(same_date).fillna(fitted_date).fillna(self.overall_means_[col])


    def _market_deviation(self, out: pd.DataFrame, context: pd.DataFrame | None) -> None:
        daily = _rows_with_context(out, context, "market_index").groupby("date")["market_index"].mean()
        fitted = self.date_means_["market_index"]
        daily = daily.combine_first(fitted[~fitted.index.isin(daily.index)]).sort_index()
        daily = daily.asfreq("D")  # calendar days, so a window is always 7 days long
        window = config.MARKET_DEVIATION_WINDOW_DAYS
        means = {
            "trailing": daily.rolling(window, min_periods=window).mean(),
            "centred": daily.rolling(window, center=True, min_periods=window).mean(),
        }
        for kind, mean in means.items():
            deviation = (daily - mean).fillna(0.0)
            out[f"market_dev_{kind}"] = out["date"].map(deviation).to_numpy()


    @staticmethod
    def _quote_within_day(out: pd.DataFrame, context: pd.DataFrame | None) -> None:
        """Each load's quote_signal minus the mean over that date's loads (inputs only).

        The date's loads are the rows transformed plus any context rows for that date.
        """
        daily = _rows_with_context(out, context, "quote_signal").groupby("date")["quote_signal"].mean()
        out["quote_signal_within_day"] = out["quote_signal"] - out["date"].map(daily)


def _rows_with_context(out: pd.DataFrame, context: pd.DataFrame | None, column: str) -> pd.DataFrame:
    """The rows being transformed plus the context rows, each load counted once.

    Context rows whose load_id is already among the transformed rows are left out, so
    a frame passed together with a context that contains it is not counted twice.
    """
    rows = out[["date", column]]
    if context is None:
        return rows
    extra = context
    if "load_id" in context and "load_id" in out:
        extra = context[~context["load_id"].isin(out["load_id"])]
    return pd.concat([rows, extra[["date", column]]])


def _city_coordinates(frame: pd.DataFrame) -> pd.DataFrame:
    """One (lat, lon) per city, taken from both pickup and delivery columns."""
    parts = []
    for end in ("pickup", "delivery"):
        part = frame[[end, f"{end}_lat", f"{end}_lon"]].dropna()
        part.columns = ["city", "lat", "lon"]
        parts.append(part)
    return pd.concat(parts).groupby("city")[["lat", "lon"]].median()


class SuspectPriceRule:
    """Flags prices far from the usual rate per mile of their lane and equipment."""

    def fit(self, cleaned: pd.DataFrame) -> "SuspectPriceRule":
        rpm = cleaned[config.TARGET] / cleaned["distance"]
        keys = cleaned[LANE + ["equipment"]].assign(rpm=rpm)

        # 1) same lane and equipment, if the group has enough rows for a stable median
        lane_eq = keys.groupby(LANE + ["equipment"])["rpm"].agg(["median", "size"])
        self.lane_equipment_ = lane_eq.loc[lane_eq["size"] >= config.MIN_GROUP_ROWS, "median"]
        # 2) same lane, any equipment, scaled by the equipment's usual premium
        lane = keys.groupby(LANE)["rpm"].agg(["median", "size"])
        self.lane_ = lane.loc[lane["size"] >= config.MIN_LANE_ROWS, "median"]
        self.equipment_factor_ = keys.groupby("equipment")["rpm"].median() / rpm.median()
        # 3) same equipment and distance band (20 bands of equal row count)
        self.band_edges_ = np.unique(np.quantile(cleaned["distance"], np.linspace(0, 1, 21)))
        band = self._band(cleaned["distance"])
        self.equipment_band_ = keys.assign(band=band).groupby(["equipment", "band"])["rpm"].median()
        return self

    def _band(self, distance: pd.Series) -> np.ndarray:
        return np.clip(np.searchsorted(self.band_edges_, distance, side="right") - 1, 0, len(self.band_edges_) - 2)

    def reference_rpm(self, cleaned: pd.DataFrame) -> pd.Series:
        idx = cleaned.index
        lane_eq = self.lane_equipment_.reindex(pd.MultiIndex.from_frame(cleaned[LANE + ["equipment"]]))
        lane = self.lane_.reindex(pd.MultiIndex.from_frame(cleaned[LANE])).to_numpy()
        lane = lane * cleaned["equipment"].map(self.equipment_factor_).to_numpy()
        band_key = pd.MultiIndex.from_arrays([cleaned["equipment"], self._band(cleaned["distance"])])
        band = self.equipment_band_.reindex(band_key)
        return (pd.Series(lane_eq.to_numpy(), index=idx)
                .fillna(pd.Series(lane, index=idx))
                .fillna(pd.Series(band.to_numpy(), index=idx)))

    def reference_level(self, cleaned: pd.DataFrame) -> pd.Series:
        """Which reference each row was judged against (for the cleaning report)."""
        lane_eq = self.lane_equipment_.reindex(pd.MultiIndex.from_frame(cleaned[LANE + ["equipment"]])).notna()
        lane = self.lane_.reindex(pd.MultiIndex.from_frame(cleaned[LANE])).notna()
        return pd.Series(np.where(lane_eq.to_numpy(), "lane_and_equipment",
                                  np.where(lane.to_numpy(), "lane", "equipment_and_distance_band")),
                         index=cleaned.index)

    def ratio(self, cleaned: pd.DataFrame) -> pd.Series:
        """Rate per mile relative to the usual rate of the same lane and equipment."""
        return cleaned[config.TARGET] / cleaned["distance"] / self.reference_rpm(cleaned)

    def flag(self, cleaned: pd.DataFrame) -> pd.Series:
        r = self.ratio(cleaned)
        return (r > config.SUSPECT_HIGH_RATIO) | (r < config.SUSPECT_LOW_RATIO)
