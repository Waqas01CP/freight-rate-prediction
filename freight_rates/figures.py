"""Figures for the report. Each function writes one PNG into figures/."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config

INK = "#1F2D33"
MAIN = "#0B6E7F"
ACCENT = "#D1495B"
MUTED = "#9DAFB3"
EQUIPMENT_COLORS = {"Dry Van": "#0B6E7F", "Flatbed": "#E0A458", "Reefer": "#5B7DB1"}


def _save(fig, name):
    config.FIGURES_DIR.mkdir(exist_ok=True)
    fig.savefig(config.FIGURES_DIR / name, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(color="#E3E9EB", linewidth=0.7)
    ax.set_axisbelow(True)


def predicted_vs_actual(test: pd.DataFrame, title: str, name="predicted_vs_actual_sep_oct_test.png"):
    fig, ax = plt.subplots(figsize=(6.4, 6.0))
    normal = ~test["suspect"]
    ax.scatter(test.loc[normal, config.TARGET], test.loc[normal, "predicted"], s=4, alpha=0.35, color=MAIN,
               label=f"normal price ({normal.sum():,} loads)")
    ax.scatter(test.loc[~normal, config.TARGET], test.loc[~normal, "predicted"], s=10, alpha=0.8, color=ACCENT,
               label=f"suspect price ({(~normal).sum():,} loads)")
    lo, hi = 50, test[[config.TARGET, "predicted"]].max().max() * 1.2
    ax.plot([lo, hi], [lo, hi], color=INK, linewidth=1, label="perfect prediction")
    ax.set_xscale("log"), ax.set_yscale("log")
    ax.set_xlim(lo, hi), ax.set_ylim(lo, hi)
    ax.set_xlabel("Actual posted rate ($, log scale)")
    ax.set_ylabel("Predicted rate ($, log scale)")
    ax.set_title(title, loc="left", fontsize=11)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    _style(ax)
    _save(fig, name)


def error_by_week(tests: dict[str, dict[str, pd.DataFrame]], name="error_by_week.png"):
    """MAE per week (rows without suspect prices): one panel per test, one line per configuration."""
    fig, axes = plt.subplots(1, len(tests), figsize=(15, 4.4), sharey=True)
    colors = [MAIN, ACCENT, "#E0A458", "#5B7DB1"]
    for ax, (test_name, series) in zip(np.atleast_1d(axes), tests.items()):
        for (label, test), color in zip(series.items(), colors):
            t = test[~test["suspect"]]
            err = (t["predicted"] - t[config.TARGET]).abs()
            weekly = err.groupby(t["date"].dt.to_period("W").dt.start_time).mean()
            ax.plot(weekly.index, weekly.to_numpy(), marker="o", markersize=3, color=color, label=label)
        ax.set_title(test_name, loc="left", fontsize=11)
        ax.set_xlabel("Week starting")
        ax.tick_params(axis="x", rotation=35)
        _style(ax)
    np.atleast_1d(axes)[0].set_ylabel("Mean absolute error ($), suspect prices excluded")
    np.atleast_1d(axes)[0].legend(frameon=False, fontsize=8)
    _save(fig, name)


def error_by_month(table: pd.DataFrame, name="error_by_month.png"):
    """Bar chart of MAE per test month for the chosen model and the baseline."""
    fig, ax = plt.subplots(figsize=(7.5, 4))
    pivot = table.pivot(index="month", columns="model", values="MAE_clean")
    pivot = pivot[[c for c in ("chosen", "baseline", "best with a time trend") if c in pivot.columns]]
    x = np.arange(len(pivot))
    width = 0.8 / len(pivot.columns)
    for i, (col, color) in enumerate(zip(pivot.columns, [MAIN, ACCENT, "#E0A458", "#5B7DB1"])):
        ax.bar(x + i * width - 0.4 + width / 2, pivot[col], width, color=color, label=col)
    ax.set_xticks(x, pivot.index)
    ax.set_ylabel("Mean absolute error ($)")
    ax.set_title("Error by month of the three forward tests (suspect prices excluded)", loc="left", fontsize=11)
    ax.legend(frameon=False, fontsize=8)
    _style(ax)
    _save(fig, name)


def suspect_prices(ratio: pd.Series, name="suspect_prices.png"):
    fig, ax = plt.subplots(figsize=(8, 4))
    bins = np.logspace(np.log10(0.08), np.log10(10), 120)
    ax.hist(ratio, bins=bins, color=MAIN)
    for x in (config.SUSPECT_LOW_RATIO, config.SUSPECT_HIGH_RATIO):
        ax.axvline(x, color=ACCENT, linestyle="--", linewidth=1)
    ax.set_xscale("log"), ax.set_yscale("log")
    ax.set_xlabel("Rate per mile / usual rate per mile of the same lane and equipment (log scale)")
    ax.set_ylabel("Loads (log scale)")
    flagged = int(((ratio > config.SUSPECT_HIGH_RATIO) | (ratio < config.SUSPECT_LOW_RATIO)).sum())
    ax.set_title(f"Suspect prices: {flagged:,} loads outside the dashed lines, with empty gaps on both sides",
                 loc="left", fontsize=11)
    _style(ax)
    _save(fig, name)


def distance_check(clean: pd.DataFrame, name="distance_check.png"):
    """Left: road vs straight-line distance. Right: on short lanes, price follows the recorded distance."""
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.4))
    ratio = clean["distance"] / clean["straight_miles"]
    high = ratio > config.MAX_ROAD_TO_STRAIGHT_RATIO
    a1.scatter(clean.loc[~high, "straight_miles"], clean.loc[~high, "distance"], s=2, alpha=0.3, color=MAIN,
               label="up to 1.6 x straight line")
    a1.scatter(clean.loc[high, "straight_miles"], clean.loc[high, "distance"], s=10, color=ACCENT,
               label=f"over 1.6 x straight line ({high.sum()} loads)")
    a1.set_xscale("log"), a1.set_yscale("log")
    a1.set_xlabel("Straight-line miles from coordinates (log)")
    a1.set_ylabel("Recorded distance (log)")
    a1.set_title("High ratios occur only on short lanes", loc="left", fontsize=11)
    a1.legend(frameon=False, fontsize=8)
    _style(a1)

    lane_med = clean.groupby(["pickup", "delivery"])["distance"].transform("median")
    price_med = clean.groupby(["pickup", "delivery", "equipment"])[config.TARGET].transform("median")
    d = clean["distance"] / lane_med
    p = clean[config.TARGET] / price_med
    keep = p.between(0.6, 1.6)  # hide suspect prices so the pattern is visible
    a2.scatter(d[keep], p[keep], s=2, alpha=0.25, color=MAIN)
    a2.scatter(d[keep & high], p[keep & high], s=10, color=ACCENT)
    a2.plot([0.7, 1.35], [0.7, 1.35], color=INK, linewidth=1)
    a2.set_xlabel("Distance / lane median distance")
    a2.set_ylabel("Price / lane-and-equipment median price")
    a2.set_title("Price follows the recorded distance", loc="left", fontsize=11)
    _style(a2)
    _save(fig, name)


def weight_problems(labelled: pd.DataFrame, name="weight_problems.png"):
    fig, ax = plt.subplots(figsize=(8, 4))
    w = labelled["weight"]
    bins = np.arange(-50_000, 50_001, 1000)
    ax.hist(w[w > 0], bins=bins, color=MAIN, label="positive weights")
    ax.hist(w[w < 0], bins=bins, color=ACCENT, label=f"negative weights ({(w < 0).sum()})")
    ax.hist(-w[w < 0], bins=bins, histtype="step", color=ACCENT, linestyle="--", label="negative weights, sign flipped")
    ax.annotate(f"{(w == config.WEIGHT_CAP).sum():,} loads at exactly {config.WEIGHT_CAP:,.0f} lb",
                xy=(config.WEIGHT_CAP, (w == config.WEIGHT_CAP).sum()), xytext=(-45_000, (w == config.WEIGHT_CAP).sum() * 1.3),
                arrowprops={"arrowstyle": "->", "color": INK}, fontsize=8)
    ax.set_xlabel("Weight (lb)")
    ax.set_ylabel("Loads")
    ax.set_title(f"Weight: {w.isna().sum()} missing, negative values mirror the normal shape, a spike at the cap",
                 loc="left", fontsize=10)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    _style(ax)
    _save(fig, name)


def market_and_price(monthly: pd.DataFrame, name="price_level_and_market_index.png"):
    lab = monthly[monthly["file"] == "labelled"]
    val = monthly[monthly["file"] == "validation"]
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.plot(lab["month"], lab["relative_price_mean"], marker="o", color=MAIN, label="price relative to lane's usual rate")
    ax.set_ylabel("Mean relative price", color=MAIN)
    ax2 = ax.twinx()
    ax2.plot(lab["month"], lab["market_index_mean"], marker="s", color=ACCENT, label="market_index (labelled)")
    ax2.plot(val["month"], val["market_index_mean"], marker="s", color=ACCENT, linestyle="--",
             label="market_index (Nov to Dec, to predict)")
    ax2.set_ylabel("Mean market_index", color=ACCENT)
    ax.set_title("Monthly price level against market_index", loc="left", fontsize=11)
    lines = ax.get_lines() + ax2.get_lines()
    ax.legend(lines, [l.get_label() for l in lines], frameon=False, fontsize=8, loc="upper left")
    ax.spines[["top"]].set_visible(False), ax2.spines[["top"]].set_visible(False)
    ax.tick_params(axis="x", rotation=35)
    _save(fig, name)


def quote_signal_by_month(monthly: pd.DataFrame, name="quote_signal_by_month.png"):
    lab = monthly[monthly["file"] == "labelled"]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    colors = [MAIN if v > 0 else ACCENT for v in lab["quote_signal_corr_within_day"]]
    ax.bar(lab["month"], lab["quote_signal_corr_within_day"], color=colors)
    ax.axhline(0, color=INK, linewidth=0.8)
    ax.set_ylabel("Correlation with price (within day)")
    ax.set_title("quote_signal's link to price changes sign from month to month", loc="left", fontsize=11)
    ax.tick_params(axis="x", rotation=35)
    _style(ax)
    _save(fig, name)


def rate_per_mile_check(sep_oct: pd.DataFrame, nov_dec: pd.DataFrame, name="rate_per_mile_check.png"):
    """Box plots of rate per mile by equipment: Sep to Oct actual against Nov to Dec predicted."""
    fig, ax = plt.subplots(figsize=(8, 4))
    data, labels, colors = [], [], []
    for eq in ("Dry Van", "Flatbed", "Reefer"):
        a = sep_oct.loc[sep_oct["equipment"] == eq]
        b = nov_dec.loc[nov_dec["equipment"] == eq]
        data += [a[config.TARGET] / a["distance"], b["predicted_rate"] / b["distance"]]
        labels += [f"{eq}\nSep-Oct actual", f"{eq}\nNov-Dec predicted"]
        colors += [MUTED, EQUIPMENT_COLORS[eq]]
    bp = ax.boxplot(data, patch_artist=True, showfliers=False, widths=0.6, medianprops={"color": INK})
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
    ax.set_xticks(range(1, len(labels) + 1), labels, fontsize=7)
    ax.set_ylabel("Rate per mile ($)")
    ax.set_title("Rate per mile: Sep to Oct actual against Nov to Dec predicted", loc="left", fontsize=11)
    _style(ax)
    _save(fig, name)


def december_chart(december: pd.DataFrame, record: pd.DataFrame, name="december_predictions_and_inputs.png"):
    """The 31 chart predictions, with the date-level input the model uses (if any)."""
    fig, ax = plt.subplots(figsize=(9, 4))
    dates = pd.to_datetime(december["date"])
    ax.plot(dates, december["predicted_rate"], marker="o", markersize=3, color=MAIN, label="predicted rate")
    ax.set_ylabel("Predicted rate ($)", color=MAIN)
    dev_cols = [c for c in record.columns if c.startswith("market_dev_")]
    ax2 = ax.twinx()
    if dev_cols:
        ax2.plot(dates, record[dev_cols[0]], color=ACCENT, linestyle="--",
                 label=f"market_index deviation ({dev_cols[0].removeprefix('market_dev_')} 7 days)")
        ax2.set_ylabel("market_index deviation", color=ACCENT)
    else:
        ax2.plot(dates, record["market_index_filled"], color=ACCENT, linestyle="--",
                 label="market_index filled from validation (not a model input)")
        ax2.set_ylabel("market_index", color=ACCENT)
    if "quarter_end_marker" in record:
        marked = dates[record["quarter_end_marker"].to_numpy() > 0]
        if len(marked):
            ax.axvspan(marked.min(), marked.max(), color=MUTED, alpha=0.25, label="quarter-end marker")
    ax.set_title("December chart rows: prediction and its date-level input", loc="left", fontsize=11)
    handles = ax.get_lines() + ax2.get_lines() + [p for p in ax.patches]
    ax.legend(handles, [h.get_label() for h in handles], frameon=False, fontsize=8, loc="upper left")
    ax.spines[["top"]].set_visible(False), ax2.spines[["top"]].set_visible(False)
    fig.autofmt_xdate()
    _save(fig, name)


def blend_weight_curve(curve: pd.DataFrame, chosen: float, name="blend_weight_curve.png"):
    """MAE (all rows) of the final blend at every weight on the index member."""
    fig, ax = plt.subplots(figsize=(11, 4.6))
    lines = [("sep_oct_MAE", "Sep-Oct (used to set the weight)", MAIN, "-"), ("oct_after_sep_MAE", "Jan-Sep to Oct (used to set the weight)", MAIN, "--"),
             ("oct_skip_sep_MAE", "Jan-Aug to Oct (report only)", MAIN, ":"),
             ("unseen_city_MAE", "Unseen cities", "#5B7DB1", "-"),
             ("three_test_average_MAE", "Average of the three forward tests", ACCENT, "-")]
    for col, label, color, style in lines:
        ax.plot(curve["weight_on_index"], curve[col], color=color, linestyle=style, marker="o", markersize=3,
                label=label)
    ax.axvline(chosen, color=INK, linewidth=1)
    ax.annotate(f"chosen weight {chosen:g}", xy=(chosen, ax.get_ylim()[1]), xytext=(chosen + 0.02, ax.get_ylim()[1]),
                fontsize=8, va="top")
    ax.set_xlabel("Weight on the index member (0 = no-index member only, 1 = index member only)")
    ax.set_ylabel("MAE, all rows ($)")
    ax.set_title("Final blend: error against the weight on the index member", loc="left", fontsize=11)
    ax.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    _style(ax)
    _save(fig, name)
