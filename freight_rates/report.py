"""Writes results/RESULTS.md: every table behind the README, in one readable file.

All numbers are read from the objects run_pipeline.py has just produced or from the
CSV files it has just written, so this file cannot disagree with them.
"""

from __future__ import annotations

import datetime as dt

import pandas as pd

from . import config

METRIC_COLS = ["MAE", "MAPE_pct", "RMSE"]
SHORT = {"may_jun": "May-Jun", "jul_aug": "Jul-Aug", "sep_oct": "Sep-Oct", "unseen_city": "Unseen cities"}


def md_table(frame: pd.DataFrame, digits: int = 2) -> str:
    def fmt(v):
        if str(v) in ("True", "False"):
            return "yes" if str(v) == "True" else ""
        if isinstance(v, float):
            if v != v:  # NaN
                return ""
            if v.is_integer() and abs(v) >= 1 and digits > 2:
                return f"{int(v):,}"
            return f"{v:,.{digits}f}"
        if isinstance(v, int):
            return f"{v:,}"
        return str(v)

    cols = list(frame.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, row in frame.iterrows():
        lines.append("| " + " | ".join(fmt(row[c]) for c in cols) + " |")
    return "\n".join(lines)


def _decision_view(table: pd.DataFrame, option: str) -> pd.DataFrame:
    cols = {option: option,
            "average_MAE_all": "Avg MAE", "average_MAE_clean": "Avg MAE (no suspect)",
            "average_MAPE_pct_all": "Avg MAPE %", "average_MAPE_pct_clean": "Avg MAPE % (no suspect)",
            "average_RMSE_all": "Avg RMSE", "average_RMSE_clean": "Avg RMSE (no suspect)"}
    for s in config.FORWARD_TESTS + ["unseen_city"]:
        cols[f"{s}_MAE_all"] = f"{SHORT[s]} MAE"
    cols.update(average_MAE_diff_vs_chosen="Avg MAE minus chosen", ci_low="95% low", ci_high="95% high",
                chosen="Chosen")
    return table[list(cols)].rename(columns=cols)


def write_results_markdown(path, *, runner, chosen, stage1_choice, compare, selection, decisions, month_table,
                           chosen_record, december, coords, environment, cities, predictions, n_stage1, n_stage2,
                           n_extra):
    res = config.RESULTS_DIR

    def read(name):
        return pd.read_csv(res / name)

    dq, hist = read("data_quality_cleaning_counts.csv"), read("data_quality_suspect_ratio_histogram.csv")
    overview = read("data_quality_suspect_by_overview.csv")
    dist_ev, dist_rule = read("data_quality_distance_evidence.csv"), read("decision_distance_rule.csv")
    rpm, monthly = read("check_rate_per_mile_by_equipment.csv"), read("data_quality_market_inputs_by_month.csv")
    design = read("tests_design.csv").fillna("")
    mi_daily, quarter = read("data_quality_market_index_daily.csv"), read("data_quality_quarter_end.csv")
    decomposition = read("error_decomposition.csv")

    headline = []
    for label, cand in compare.items():
        row = {"": label, "configuration": cand.name}
        for s in config.FORWARD_TESTS:
            row[f"{SHORT[s]} MAE"] = runner.get(s, cand).scores["MAE_all"]
        row["Average MAE"] = runner.average(cand)
        row["Average MAE (no suspect)"] = runner.average(cand, part="clean")
        row["Average MAPE % (no suspect)"] = runner.average(cand, "MAPE_pct", "clean")
        row["Unseen cities MAE"] = runner.get("unseen_city", cand).scores["MAE_all"]
        headline.append(row)

    out = []
    w = out.append
    w("# Results")
    w("")
    w(f"Produced by `python run_pipeline.py` on {dt.date.today().isoformat()} with Python {environment['python']}, "
      f"numpy {environment['numpy']}, pandas {environment['pandas']}, scikit-learn {environment['scikit-learn']}, "
      f"scipy {environment['scipy']}, matplotlib {environment['matplotlib']}, seed {environment['seed']}. "
      "Every table here is also a CSV file in this folder.")
    w("")
    w("Terms used throughout:")
    w("")
    w("- **MAE, MAPE, RMSE**: mean absolute error in dollars, mean absolute percentage error, root mean squared "
      "error in dollars, between predicted and posted rate.")
    w("- **All rows / no suspect**: every metric is computed twice, on all test rows and on test rows whose price "
      "is not suspect (about 1.4% of prices look corrupted, see Data problems). No test row is ever dropped from "
      "prediction; the second figure only leaves the suspect prices out of the average.")
    w("- **Forward tests**: train on earlier months, test on the two months after. **Avg** = the plain average over "
      "the three forward tests, which is what the choice rule uses.")
    w("")
    w("## Chosen configuration")
    w("")
    f = chosen.features
    w(f"- Model: **{chosen.model}**. Suspect prices: **{chosen.treatment}**. Optional inputs: "
      f"time trend **{'yes' if f.trend else 'no'}**, market_index **{'yes' if f.market_index else 'no'}**, "
      f"quote_signal **{'yes' if f.quote_signal else 'no'}**, market_index daily deviation "
      f"**{f.market_deviation or 'no'}**, early-year marker **{f.early_year or 'no'}**, quarter-end marker "
      f"**{'yes' if f.quarter_end else 'no'}**.")
    w(f"- All inputs: {chosen_record['inputs']}.")
    w(f"- Final training: {chosen_record['trained_on_rows']:,} labelled loads, {chosen_record['suspect_rows_in_training']} "
      f"with suspect prices, {chosen_record['rows_used_after_treatment']:,} used by the model.")
    w(f"- {chosen_record['configurations_compared']} configurations compared: {n_stage1} in stage 1, {n_stage2} in "
      f"stage 2, and {n_extra} more that the decision tables below ran (stage 3). Stage 1 choice: "
      f"{stage1_choice.name}.")
    w("")
    w("## Headline numbers")
    w("")
    w(md_table(pd.DataFrame(headline)))
    w("")
    w("\"Best with a time trend\" is what the same choice rule picks among the stage 1 configurations that carry a "
      "time trend; it is shown as evidence for leaving the trend out.")
    w("")
    w("## Tests")
    w("")
    w(md_table(design))
    w("")
    w(f"Held-out cities in the unseen-city test (seed {config.SEED}): {', '.join(cities)}. Everything a model learns "
      "(repair values, lane medians, suspect-price references, scalers, encodings, weights) is fitted on the "
      "training part of each test only.")
    w("")
    w("## How the configuration was chosen")
    w("")
    w("1. **Lowest average MAE** on all test rows over the three forward tests, with equal weight.")
    w("2. **Close means simpler.** Two configurations are close when the 95% interval of the difference in their "
      "average MAE contains zero. The interval comes from a paired bootstrap: 2,000 rounds, each resampling whole "
      "days with replacement inside each forward test separately (loads on the same day share market conditions, "
      "so their errors are not independent), recomputing each test's MAE difference and averaging the three. The "
      "contenders are the leader and every configuration close to it. A contender that another contender beats "
      "(interval entirely above zero) is out, because closeness is not transitive and a measurably better option "
      "should never lose to a worse one. The simplest remaining contender wins: model first (baseline, linear, gbm, "
      "linear_gbm), then fewer optional inputs, then treatment (keep, drop, robust), then lower average MAE.")
    w("3. The unseen-city test is reported for every configuration and never used to choose.")
    w("4. Every configuration that was run takes part. The decision tables below hold all but one choice at the "
      "chosen configuration, which can run configurations neither stage had (stage 3); the choice is then repeated "
      "until it adds none.")
    w("")
    w("Stage 1 ran 4 models x 3 treatments x every combination of time trend, market_index and quote_signal. "
      "Stage 2 added the three newer inputs (market_index daily deviation, early-year marker, quarter-end marker) "
      "in every combination to two starting points, the stage 1 choice and linear_gbm | drop | no_trend (the "
      "choice of an earlier rule that used only the Jul-Aug and Sep-Oct tests), for the three learned models with "
      "each starting point's treatment. Not run: the newer inputs with any other combination of time trend, "
      "market_index and quote_signal, or with other treatments, except where a decision table below needed them.")
    w("")
    top = selection.head(15)[["stage", "model", "treatment", "features", "may_jun_MAE", "jul_aug_MAE", "sep_oct_MAE",
                              "average_MAE", "diff_vs_leader", "ci_low", "ci_high", "close_to_leader",
                              "beaten_by_a_contender", "chosen"]]
    w(f"Top 15 of {len(selection)} by average MAE (all of them in selection.csv):")
    w("")
    w(md_table(top))
    w("")
    titles = {
        "models": ("model", "Models"),
        "suspect_prices": ("suspect_price_treatment", "Suspect prices: drop from training, robust loss, or keep"),
        "market_inputs_and_trend": ("inputs", "Time trend, market_index and quote_signal"),
        "newer_inputs": ("inputs", "Newer inputs: market_index daily deviation, early-year marker, quarter-end marker"),
    }
    for key, (option, title) in titles.items():
        t = decisions[key]
        winners = {m: t.loc[t[f"lowest_average_{m}"], option].tolist() for m in METRIC_COLS}
        agree = len({tuple(v) for v in winners.values()}) == 1
        w(f"## {title}")
        w("")
        w("Other choices held at the chosen configuration. \"Avg MAE minus chosen\" has its 95% day-block bootstrap "
          f"interval. Full metrics for every test: decision_{key}.csv.")
        w("")
        w(md_table(_decision_view(t, option)))
        w("")
        w(f"Lowest average on all rows: MAE {winners['MAE']}, MAPE {winners['MAPE_pct']}, RMSE {winners['RMSE']}. "
          f"The three metrics {'agree' if agree else 'disagree, so MAE decides'}.")
        w("")
    w("## market_index: level against daily movement")
    w("")
    w("Daily mean of each load's rate per mile over its lane's usual rate (suspect prices out), against the daily "
      "mean market_index and its deviation from a 7-day mean (data_quality_market_index_daily.csv):")
    w("")
    w(md_table(mi_daily, 4))
    w("")
    w("## Quarter ends")
    w("")
    w("Daily price level with the weekday cycle divided out (data_quality_quarter_end.csv):")
    w("")
    w(md_table(quarter, 4))
    w("")
    w("## Where the error comes from")
    w("")
    w("The log error of rows without suspect prices split into a day-level part (the "
      "mean error of each date: the whole day priced too high or too low) and the within-day part. \"MAE with a "
      "perfect daily level\" removes the day-level part from every prediction. Shown for the chosen configuration, "
      "the previous choice (linear_gbm | drop | no_trend) and the baseline (error_decomposition.csv):")
    w("")
    w(md_table(decomposition, 4))
    w("")
    w("## Error by test month")
    w("")
    w(md_table(month_table.drop(columns=["configuration"])))
    w("")
    w("## Data problems")
    w("")
    w(md_table(dq))
    w("")
    w("### Suspect prices")
    w("")
    w(md_table(overview, 3))
    w("")
    w("Rate per mile over the reference rate (lane and equipment, else lane, else equipment and distance band):")
    w("")
    w(md_table(hist))
    w("")
    w("Spread by equipment, month, distance and weight band: data_quality_suspect_by_*.csv.")
    w("")
    w("### Distance")
    w("")
    w(md_table(dist_ev, 3))
    w("")
    w("The rule used against the simpler straight-line rule, chosen configuration:")
    w("")
    w(md_table(dist_rule[["distance_rule", "split", "MAE_all", "MAE_clean", "MAPE_pct_clean", "RMSE_clean"]]))
    w("")
    w("### Market inputs by month")
    w("")
    w(md_table(monthly, 4))
    w("")
    w("## December chart")
    w("")
    w("The chart rows have no coordinates, market_index or quote_signal. Coordinates come from the labelled data; "
      "each date's market_index and quote_signal is the mean over that date's validation loads (inputs only). The "
      "model uses them only if its inputs include them.")
    w("")
    w(md_table(coords, 5))
    w("")
    keep = [c for c in ("date", "predicted_rate", "market_index_filled", "market_index_from_loads",
                        "quote_signal_filled", "quote_signal_from_loads", "market_dev_trailing", "market_dev_centred",
                        "quarter_end_marker", "predicted_rate_without_quarter_end_marker") if c in december]
    view = december[keep].copy()
    for c in ("predicted_rate", "predicted_rate_without_quarter_end_marker"):
        if c in view:
            view[c] = view[c].map(lambda v: f"{v:,.2f}")
    for c in keep[2:]:
        if c == "predicted_rate_without_quarter_end_marker":
            continue
        if c.endswith("_loads") or c == "quarter_end_marker":
            view[c] = view[c].map(lambda v: f"{int(v)}")
        else:
            view[c] = view[c].map(lambda v: f"{v:.4f}")
    w(md_table(view))
    w("")
    qe_path = res / "check_quarter_end_marker_in_december.csv"
    if qe_path.exists():
        w("What the quarter-end marker does to the validation loads of 25 to 31 December (same fitted model, "
          "marker set to 0 for comparison; check_quarter_end_marker_in_december.csv):")
        w("")
        w(md_table(pd.read_csv(qe_path), 3))
        w("")
    w("## Predictions against recent prices")
    w("")
    w(md_table(rpm, 3))
    w("")
    w(f"Validation predictions: {len(predictions):,} rows, min {predictions['predicted_rate'].min():,.2f}, "
      f"median {predictions['predicted_rate'].median():,.2f}, max {predictions['predicted_rate'].max():,.2f}.")
    w("")
    path.write_text("\n".join(out) + "\n", encoding="utf-8", newline="\n")
