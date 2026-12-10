"""Measurements of the data problems, written to results/ so every cleaning count is traceable.

The cleaner and suspect-price rule used here are fitted on all labelled rows: these
numbers describe the data, they do not feed any test.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import config
from .cleaning import InputCleaner, SuspectPriceRule


def cleaning_summary(labelled, validation, cleaner: InputCleaner, rule: SuspectPriceRule) -> pd.DataFrame:
    """One row per rule: how many labelled and validation rows it touched."""
    rows = []
    frames = {"labelled": cleaner.transform(labelled), "validation": cleaner.transform(validation)}
    raw = {"labelled": labelled, "validation": validation}
    for name, out in frames.items():
        r = raw[name]
        counts = {
            "rows": len(r),
            "weight missing (filled with equipment median, flagged)": int(out["weight_missing"].sum()),
            "weight negative (sign flipped, flagged)": int(out["weight_negative"].sum()),
            f"weight exactly {config.WEIGHT_CAP:,.0f} (kept, flagged as capped)": int(out["weight_capped"].sum()),
            "market_index missing (filled with same-date mean)": int(out["market_index_missing"].sum()),
            "quote_signal missing": int(out["quote_signal_missing"].sum()),
            "distance invalid under the lane rule (repaired)": int(out["distance_repaired"].sum()),
            "distance over 1.6 x straight line (kept: prices follow it)": int(
                (r["distance"] > config.MAX_ROAD_TO_STRAIGHT_RATIO * out["straight_miles"]).sum()),
            "rows dropped": 0,
        }
        if name == "labelled":
            ratio = rule.ratio(out)
            counts["suspect price, high (rate per mile > 2.0 x reference)"] = int((ratio > config.SUSPECT_HIGH_RATIO).sum())
            counts["suspect price, low (rate per mile < 0.5 x reference)"] = int((ratio < config.SUSPECT_LOW_RATIO).sum())
        for rule_name, n in counts.items():
            rows.append({"file": name, "rule": rule_name, "rows": n, "share_pct": round(100 * n / len(r), 3)})
    return pd.DataFrame(rows)


def suspect_ratio_histogram(labelled_clean, rule) -> pd.DataFrame:
    """Counts of rate-per-mile / reference in bins: shows the empty gaps the thresholds sit in."""
    ratio = rule.ratio(labelled_clean)
    bins = [0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 1.05, 1.1, 1.15, 1.2, 1.3, 1.5, 2.0,
            2.5, 3, 3.5, 4, 5, 10]
    counts = pd.cut(ratio, bins).value_counts().sort_index()
    out = pd.DataFrame({"ratio_bin": counts.index.astype(str), "rows": counts.to_numpy()})
    out["flagged"] = [(iv.left >= config.SUSPECT_HIGH_RATIO) or (iv.right <= config.SUSPECT_LOW_RATIO)
                      for iv in counts.index]
    return out


def suspect_spread(labelled_clean, rule) -> dict[str, pd.DataFrame]:
    """Share of suspect prices by equipment, month, distance band and weight band."""
    flag = rule.flag(labelled_clean)
    f = labelled_clean.assign(suspect=flag)
    groups = {
        "equipment": f["equipment"],
        "month": f["date"].dt.strftime("%Y-%m"),
        "distance_band": pd.qcut(f["distance"], 5).astype(str),
        "weight_band": pd.qcut(f["weight"], 5, duplicates="drop").astype(str),
        "reference_level": rule.reference_level(labelled_clean),
    }
    out = {}
    for name, key in groups.items():
        g = f.groupby(key)["suspect"].agg(rows="size", suspect="sum")
        g["suspect_pct"] = (100 * g["suspect"] / g["rows"]).round(2)
        out[name] = g.reset_index().rename(columns={key.name if key.name else "index": name})
    ratio = rule.ratio(labelled_clean)
    lanes = labelled_clean.loc[flag, ["pickup", "delivery"]].drop_duplicates()
    out["overview"] = pd.DataFrame([
        {"measure": "suspect rows", "value": int(flag.sum())},
        {"measure": "suspect share of labelled rows (%)", "value": round(100 * flag.mean(), 3)},
        {"measure": "distinct lanes with a suspect row", "value": len(lanes)},
        {"measure": "median ratio of high suspects", "value": round(float(ratio[ratio > config.SUSPECT_HIGH_RATIO].median()), 3)},
        {"measure": "median ratio of low suspects", "value": round(float(ratio[ratio < config.SUSPECT_LOW_RATIO].median()), 3)},
        {"measure": "ratio range of unflagged rows, min", "value": round(float(ratio[~flag].min()), 3)},
        {"measure": "ratio range of unflagged rows, max", "value": round(float(ratio[~flag].max()), 3)},
        {"measure": "unflagged rows within 0.87 to 1.10 (%)", "value": round(100 * float(ratio[~flag].between(0.87, 1.10).mean()), 2)},
        {"measure": "rows with ratio between 0.5 and 0.8 or between 1.3 and 2.0",
         "value": int((ratio.between(0.5, 0.8) | ratio.between(1.3, 2.0)).sum())},
    ])
    return out


def distance_evidence(labelled, cleaner) -> pd.DataFrame:
    """Why distances above 1.6 x the straight line are kept.

    For those rows, compare (a) distance over the lane's median distance with (b) price
    over the lane-and-equipment median price. If the distance were wrong, the price
    would not follow it.
    """
    out = cleaner.transform(labelled)
    lane_med = out.groupby(["pickup", "delivery"])["distance"].transform("median")
    price_med = out.groupby(["pickup", "delivery", "equipment"])[config.TARGET].transform("median")
    ratio_straight = out["distance"] / out["straight_miles"]
    high = ratio_straight > config.MAX_ROAD_TO_STRAIGHT_RATIO
    d = np.log(out["distance"] / lane_med)
    p = np.log(out[config.TARGET] / price_med)
    off_lane = (out["distance"] / lane_med - 1).abs() > 0.05
    rows = [
        {"measure": "rows over 1.6 x straight line", "value": int(high.sum())},
        {"measure": "their median straight-line miles", "value": round(float(out.loc[high, "straight_miles"].median()), 1)},
        {"measure": "all rows: median straight-line miles", "value": round(float(out["straight_miles"].median()), 1)},
        {"measure": "their median distance / lane median distance", "value": round(float((out["distance"] / lane_med)[high].median()), 4)},
        {"measure": "all rows: distance / lane median, min", "value": round(float((out["distance"] / lane_med).min()), 4)},
        {"measure": "all rows: distance / lane median, max", "value": round(float((out["distance"] / lane_med).max()), 4)},
        {"measure": "rows more than 5% off their lane median distance", "value": int(off_lane.sum())},
        {"measure": "those rows: correlation of log distance gap and log price gap",
         "value": round(float(np.corrcoef(d[off_lane], p[off_lane])[0, 1]), 3)},
        {"measure": "those rows: slope of log price gap on log distance gap",
         "value": round(float(np.polyfit(d[off_lane], p[off_lane], 1)[0]), 3)},
        {"measure": "shortest distance in labelled data (miles)", "value": float(labelled["distance"].min())},
        {"measure": "labelled rows at exactly the shortest distance", "value": int((labelled["distance"] == labelled["distance"].min()).sum())},
    ]
    return pd.DataFrame(rows)


def market_inputs_by_month(labelled_clean, validation_clean, rule) -> pd.DataFrame:
    """Monthly price level against the market inputs, and how quote_signal relates to price.

    relative_price is the rate per mile over the reference rate of the lane (suspect
    rows excluded). quote_signal_corr_within_day is the correlation of quote_signal with
    each load's price relative to its own day's average, so day-level effects drop out.
    """
    clean = labelled_clean[~rule.flag(labelled_clean)].copy()
    clean["relative_price"] = clean[config.TARGET] / clean["distance"] / rule.reference_rpm(clean)
    clean["month"] = clean["date"].dt.strftime("%Y-%m")
    day_mean = clean.groupby("date")["relative_price"].transform("mean")
    clean["within_day"] = np.log(clean["relative_price"] / day_mean)

    def summarise(f, with_price):
        row = {
            "loads": len(f),
            "market_index_mean": f["market_index"].mean(),
            "quote_signal_mean": f["quote_signal"].mean(),
            "quote_signal_within_day_std": f.groupby("date")["quote_signal"].std().mean(),
            "quote_signal_daily_mean_std": f.groupby("date")["quote_signal"].mean().std(),
        }
        if with_price:
            row["relative_price_mean"] = f["relative_price"].mean()
            row["quote_signal_corr_within_day"] = np.corrcoef(f["within_day"], f["quote_signal"])[0, 1]
        return row

    rows = [{"month": m, "file": "labelled", **summarise(f, True)} for m, f in clean.groupby("month")]
    v = validation_clean.assign(month=validation_clean["date"].dt.strftime("%Y-%m"))
    rows += [{"month": m, "file": "validation", **summarise(f, False)} for m, f in v.groupby("month")]
    return pd.DataFrame(rows).round(4)


def _daily_relative_price(labelled_clean, rule) -> pd.DataFrame:
    """Daily mean of each load's rate per mile over its reference rate (suspect rows out),
    with the market inputs of the day. The reference is fitted on all labelled rows: this
    is a description of the data, not a test."""
    clean = labelled_clean[~rule.flag(labelled_clean)].copy()
    clean["relative_price"] = clean[config.TARGET] / clean["distance"] / rule.reference_rpm(clean)
    daily = clean.groupby("date").agg(
        relative_price=("relative_price", "mean"), market_index=("market_index", "mean"),
        market_dev_trailing=("market_dev_trailing", "mean"), market_dev_centred=("market_dev_centred", "mean"),
    )
    daily["month"] = daily.index.strftime("%Y-%m")
    daily["weekday"] = daily.index.dayofweek
    return daily


def market_index_daily_evidence(labelled_clean, rule) -> pd.DataFrame:
    """How the daily mean price level moves with market_index: its level against its
    day-to-day movement. Correlations use the log of the daily relative price."""
    d = _daily_relative_price(labelled_clean, rule)
    lp = np.log(d["relative_price"])

    def within_month(s):
        return s - s.groupby(d["month"]).transform("mean")

    weekday_price = lp.groupby(d["weekday"]).transform("mean")
    rows = [
        ("days", len(d)),
        ("corr: daily price level vs daily market_index", lp.corr(d["market_index"])),
        ("corr within month (both minus their month mean): price vs market_index",
         within_month(lp).corr(within_month(d["market_index"]))),
        ("corr: price vs market_index deviation, trailing 7 days", lp.corr(d["market_dev_trailing"])),
        ("corr: price vs market_index deviation, centred 7 days", lp.corr(d["market_dev_centred"])),
        ("corr: price minus its weekday mean vs trailing deviation",
         (lp - weekday_price).corr(d["market_dev_trailing"])),
        ("corr: price minus its weekday mean vs centred deviation",
         (lp - weekday_price).corr(d["market_dev_centred"])),
        ("std of daily market_index", d["market_index"].std()),
        ("std of trailing deviation", d["market_dev_trailing"].std()),
    ]
    out = pd.DataFrame(rows, columns=["measure", "value"])
    weekday = d.groupby("weekday")[["relative_price", "market_dev_trailing"]].mean().reset_index()
    weekday["measure"] = "weekday " + weekday["weekday"].map(dict(enumerate(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])))
    extra = pd.concat([
        weekday.assign(value=weekday["relative_price"], measure=weekday["measure"] + ": mean relative price"),
        weekday.assign(value=weekday["market_dev_trailing"], measure=weekday["measure"] + ": mean trailing deviation"),
    ])[["measure", "value"]]
    return pd.concat([out, extra], ignore_index=True)


def quarter_end_evidence(labelled_clean, rule) -> pd.DataFrame:
    """Price level in the last 7 days of each labelled quarter-end month against the rest
    of that month and the first 7 days of the next one, with the weekday cycle divided
    out (a 7-day block holds each weekday once; the rest of the month does not)."""
    d = _daily_relative_price(labelled_clean, rule)
    weekday_factor = d.groupby("weekday")["relative_price"].transform("mean") / d["relative_price"].mean()
    level = d["relative_price"] / weekday_factor
    rows = []
    for month in (3, 6, 9):
        start = pd.Timestamp(2025, month, 1)
        last = start + pd.offsets.MonthEnd(0)
        week_start = last - pd.Timedelta(days=config.QUARTER_END_DAYS - 1)
        nxt = last + pd.Timedelta(days=1)
        early = level[(level.index >= start) & (level.index < week_start)].mean()
        final = level[(level.index >= week_start) & (level.index <= last)].mean()
        after = level[(level.index >= nxt) & (level.index < nxt + pd.Timedelta(days=7))].mean()
        rows.append({"quarter_end_month": start.strftime("%Y-%m"), "rest_of_month": early,
                     "last_7_days": final, "change_pct": 100 * (final / early - 1),
                     "first_7_days_next_month": after})
    return pd.DataFrame(rows)


def _weekday_adjusted_level(labelled_clean, rule) -> pd.Series:
    d = _daily_relative_price(labelled_clean, rule)
    factor = d.groupby("weekday")["relative_price"].transform("mean") / d["relative_price"].mean()
    return d["relative_price"] / factor


def quote_signal_evidence(labelled_clean, validation_clean, rule) -> pd.DataFrame:
    """Measurements behind the decision to exclude raw quote_signal (README, "Two exceptions")."""
    rows = []
    level = _weekday_adjusted_level(labelled_clean, rule)
    for name, frame in (("labelled", labelled_clean), ("Nov-Dec", validation_clean)):
        daily = frame.groupby("date")["quote_signal"].mean()
        rows.append({"measure": f"{name}: std of daily mean quote_signal", "value": daily.std()})
    daily_qs = labelled_clean.groupby("date")["quote_signal"].mean()
    rows.append({"measure": "labelled: corr of daily mean quote_signal with daily price level (weekday adjusted)",
                 "value": daily_qs.corr(level.reindex(daily_qs.index))})
    for name, frame, months in (("labelled", labelled_clean, (3, 6, 9)), ("Nov-Dec", validation_clean, (12,))):
        daily = frame.groupby("date")["quote_signal"].mean()
        for m in months:
            month = daily[daily.index.month == m]
            cut = month.index.max() - pd.Timedelta(days=config.QUARTER_END_DAYS - 1)
            rows.append({"measure": f"{name} 2025-{m:02d}: daily mean quote_signal, rest of month",
                         "value": month[month.index < cut].mean()})
            rows.append({"measure": f"{name} 2025-{m:02d}: daily mean quote_signal, last 7 days",
                         "value": month[month.index >= cut].mean()})
    # within-day part against within-day price, by month
    clean = labelled_clean[~rule.flag(labelled_clean)].copy()
    rel = np.log(clean[config.TARGET] / clean["distance"] / rule.reference_rpm(clean))
    rel_wd = rel - rel.groupby(clean["date"]).transform("mean")
    qs_wd = clean["quote_signal"] - clean.groupby("date")["quote_signal"].transform("mean")
    for month, idx in clean.groupby(clean["date"].dt.strftime("%Y-%m")).groups.items():
        rows.append({"measure": f"labelled {month}: corr of within-day quote_signal with within-day price",
                     "value": qs_wd.loc[idx].corr(rel_wd.loc[idx])})
    return pd.DataFrame(rows)


def other_claims_evidence(labelled_clean, validation_clean, rule) -> pd.DataFrame:
    """Daily volume, city imbalance and input shift between labelled and Nov-Dec."""
    rows = []
    level = _weekday_adjusted_level(labelled_clean, rule)
    for name, frame in (("labelled", labelled_clean), ("Nov-Dec", validation_clean)):
        rows.append({"measure": f"{name}: loads per day", "value": frame.groupby("date").size().mean()})
    volume = labelled_clean.groupby("date").size()
    weekday = volume.groupby(volume.index.dayofweek).transform("mean")
    rows.append({"measure": "labelled: corr of weekday-adjusted daily load count with daily price level",
                 "value": (volume / weekday).corr(level.reindex(volume.index))})
    # city imbalance: per city and month, (outbound - inbound) / (outbound + inbound)
    # against the mean relative price of the city's outbound loads
    clean = labelled_clean[~rule.flag(labelled_clean)].copy()
    clean["rel"] = np.log(clean[config.TARGET] / clean["distance"] / rule.reference_rpm(clean))
    clean["month"] = clean["date"].dt.to_period("M")
    out = clean.groupby(["pickup", "month"]).agg(outbound=("rel", "size"), premium=("rel", "mean"))
    inb = clean.groupby(["delivery", "month"]).size().rename("inbound")
    inb.index = inb.index.set_names(["pickup", "month"])
    cm = out.join(inb, how="inner")
    imbalance = (cm["outbound"] - cm["inbound"]) / (cm["outbound"] + cm["inbound"])
    rows.append({"measure": "labelled: corr of city-month imbalance with city outbound price premium",
                 "value": imbalance.corr(cm["premium"])})
    rows.append({"measure": "labelled: city-months in that correlation", "value": len(cm)})
    for col in ("distance", "weight", "market_index", "quote_signal"):
        for name, frame in (("labelled", labelled_clean), ("Nov-Dec", validation_clean)):
            rows.append({"measure": f"{name}: {col} mean", "value": frame[col].mean()})
            rows.append({"measure": f"{name}: {col} std", "value": frame[col].std()})
    for eq in ("Dry Van", "Flatbed", "Reefer"):
        for name, frame in (("labelled", labelled_clean), ("Nov-Dec", validation_clean)):
            rows.append({"measure": f"{name}: share {eq} (%)", "value": 100 * (frame["equipment"] == eq).mean()})
    return pd.DataFrame(rows)


def quarter_end_march_only(labelled) -> pd.DataFrame:
    """The March quarter end measured with nothing from later months.

    March is the one quarter end inside every forward test's training window. Here the
    cleaner, the suspect-price rule (lane reference rates) and the weekday cycle are
    all fitted on January to April rows only, the training window of the earliest
    forward test, so no June or September price enters the measurement.
    """
    window = labelled[labelled["date"] < pd.Timestamp("2025-05-01")]
    cleaner = InputCleaner().fit(window)
    clean = cleaner.transform(window)
    rule = SuspectPriceRule().fit(clean)
    d = _daily_relative_price(clean, rule)
    weekday_factor = d.groupby("weekday")["relative_price"].transform("mean") / d["relative_price"].mean()
    level = d["relative_price"] / weekday_factor
    start, last = pd.Timestamp(2025, 3, 1), pd.Timestamp(2025, 3, 31)
    week_start = last - pd.Timedelta(days=config.QUARTER_END_DAYS - 1)
    early = level[(level.index >= start) & (level.index < week_start)].mean()
    final = level[(level.index >= week_start) & (level.index <= last)].mean()
    after = level[(level.index >= pd.Timestamp(2025, 4, 1)) & (level.index < pd.Timestamp(2025, 4, 8))].mean()
    return pd.DataFrame([{"fitted_on": "2025-01-01 to 2025-04-30", "quarter_end_month": "2025-03",
                          "rest_of_month": early, "last_7_days": final, "change_pct": 100 * (final / early - 1),
                          "first_7_days_next_month": after}])
