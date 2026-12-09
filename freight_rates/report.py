"""Writes results/RESULTS.md: every table the report needs, in one readable file.

All numbers are read from the objects run_pipeline.py has just produced, so the file
can never disagree with the CSV files next to it.
"""

from __future__ import annotations

import datetime as dt

import pandas as pd

from . import config

METRIC_COLS = ["MAE", "MAPE_pct", "RMSE"]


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
    keep = [option]
    rename = {}
    for split, label in (("main", "Main"), ("stability", "Stability"), ("unseen_city", "Unseen city")):
        for m, short in (("MAE", "MAE"), ("MAPE_pct", "MAPE %"), ("RMSE", "RMSE")):
            for part, suffix in (("all", "all rows"), ("clean", "no suspect")):
                if split != "main" and m != "MAE":
                    continue
                col = f"{split}_{m}_{part}"
                keep.append(col)
                rename[col] = f"{label} {short} ({suffix})"
    keep += ["main_MAE_diff_vs_chosen", "main_ci_low", "main_ci_high", "chosen"]
    rename.update(main_MAE_diff_vs_chosen="Main MAE minus chosen", main_ci_low="95% low",
                  main_ci_high="95% high", chosen="Chosen")
    return table[keep].rename(columns=rename)


def write_results_markdown(path, *, runner, chosen, trend_choice, selection, decisions, month_table, chosen_record,
                           december, coords, environment, cities, predictions, alt_predictions, alt_december):
    res = config.RESULTS_DIR
    dq = pd.read_csv(res / "data_quality_cleaning_counts.csv")
    hist = pd.read_csv(res / "data_quality_suspect_ratio_histogram.csv")
    overview = pd.read_csv(res / "data_quality_suspect_by_overview.csv")
    dist_ev = pd.read_csv(res / "data_quality_distance_evidence.csv")
    dist_rule = pd.read_csv(res / "decision_distance_rule.csv")
    rpm = pd.read_csv(res / "check_rate_per_mile_by_equipment.csv")
    monthly = pd.read_csv(res / "data_quality_market_inputs_by_month.csv")
    design = pd.read_csv(res / "tests_design.csv").fillna("")

    baseline = next(c for (s, c) in runner.results if s == "main" and c.model == "baseline"
                    and c.treatment == ("drop" if chosen.treatment == "robust" else chosen.treatment))
    headline = []
    for label, cand in (("Chosen: " + chosen.name, chosen), ("Baseline: " + baseline.name, baseline),
                        ("Trend required: " + trend_choice.name, trend_choice)):
        row = {"configuration": label}
        for split in ("main", "stability", "unseen_city"):
            s = runner.get(split, cand).scores
            row[f"{split} MAE"] = s["MAE_all"]
            row[f"{split} MAE (no suspect)"] = s["MAE_clean"]
            row[f"{split} MAPE % (no suspect)"] = s["MAPE_pct_clean"]
        headline.append(row)

    sel_view = selection.head(15)[["model", "treatment", "features", "main_MAE", "stability_MAE", "eligible",
                                   "close_to_leader", "main_leader", "chosen"]]

    out = []
    w = out.append
    w("# Results")
    w("")
    w(f"Produced by `python run_pipeline.py` on {dt.date.today().isoformat()} with Python {environment['python']}, "
      f"numpy {environment['numpy']}, pandas {environment['pandas']}, scikit-learn {environment['scikit-learn']}, "
      f"matplotlib {environment['matplotlib']}, seed {environment['seed']}. Every table below is also a CSV file in "
      "this folder. Money is in dollars. \"No suspect\" means test rows with a suspect price left out of the "
      "metric only; no test row is ever dropped from prediction.")
    w("")
    w("## Chosen configuration")
    w("")
    w(f"- Model: **{chosen.model}**; suspect prices: **{chosen.treatment}**; time trend: "
      f"**{'yes' if chosen.features.trend else 'no'}**; market_index: **{'yes' if chosen.features.market_index else 'no'}**; "
      f"quote_signal: **{'yes' if chosen.features.quote_signal else 'no'}**.")
    w(f"- Inputs: {chosen_record['inputs']}.")
    w(f"- Final training: {chosen_record['trained_on_rows']:,} labelled loads, {chosen_record['suspect_rows_in_training']} "
      f"with suspect prices, {chosen_record['rows_used_after_treatment']:,} used by the model.")
    w(f"- If every configuration had to carry a time trend, the same rule would choose: {trend_choice.name}.")
    w("")
    w("## Headline numbers")
    w("")
    w(md_table(pd.DataFrame(headline)))
    w("")
    w("## Tests (D1)")
    w("")
    w(md_table(design))
    w("")
    w(f"Held-out cities (seed {config.SEED}): {', '.join(cities)}.")
    w("")
    w("## How the configuration was chosen")
    w("")
    w("1. Stability test vetoes: a configuration is eligible only if its MAE on the stability test is not clearly "
      "worse than the best one there (95% paired bootstrap interval of the difference, resampling whole days, "
      "reaches zero or below).")
    w("2. Main test ranks: among eligible configurations the lowest MAE on all test rows leads.")
    w("3. Close means simpler: among eligible configurations whose main-test MAE is close to the leader's (the "
      "interval of the difference contains zero), the simplest is chosen: model first (baseline, linear, gbm, "
      "linear_gbm), then fewer optional inputs, then treatment (keep, drop, robust).")
    w("")
    w(f"Top 15 of {len(selection)} configurations (eligible first, then by main-test MAE); full list in selection.csv:")
    w("")
    w(md_table(sel_view))
    w("")
    for key, option, title in (("D6", "model", "D6: models"), ("D3", "suspect_price_treatment", "D3: suspect prices"),
                               ("D4", "features", "D4: market_index, quote_signal and the time trend")):
        t = decisions[key]
        agree = len({tuple(t.index[t[f"main_lowest_{m}"]]) for m in METRIC_COLS}) == 1
        winners = {m: t.loc[t[f"main_lowest_{m}"], option].tolist() for m in METRIC_COLS}
        w(f"## {title}")
        w("")
        w("Other choices held at the chosen configuration. \"Main MAE minus chosen\" is on all main-test rows, with its "
          "95% day-block bootstrap interval.")
        w("")
        w(md_table(_decision_view(t, option)))
        w("")
        w(f"Lowest on the main test, all rows: MAE {winners['MAE']}, MAPE {winners['MAPE_pct']}, RMSE {winners['RMSE']}. "
          f"The three metrics {'agree' if agree else 'disagree, so MAE decides'}.")
        w("")
    w("## Distance rule")
    w("")
    w(md_table(dist_ev, 3))
    w("")
    w(md_table(dist_rule[["distance_rule", "split", "MAE_all", "MAE_clean", "MAPE_pct_clean", "RMSE_clean"]]))
    w("")
    w("## Error by test month")
    w("")
    w(md_table(month_table.drop(columns=["configuration"])))
    w("")
    w("## Cleaning counts")
    w("")
    w(md_table(dq))
    w("")
    w("## Suspect prices")
    w("")
    w(md_table(overview, 3))
    w("")
    w("Rate per mile divided by the reference rate (lane and equipment, else lane, else equipment and distance band):")
    w("")
    w(md_table(hist))
    w("")
    w("Spread by equipment, month, distance and weight band: data_quality_suspect_by_*.csv.")
    w("")
    w("## Market inputs by month")
    w("")
    w(md_table(monthly, 4))
    w("")
    w("## December chart (D5)")
    w("")
    w("market_index and quote_signal for each December date are the mean of that date's validation loads (inputs only); "
      "the model uses them only if its inputs include them. Coordinates come from the labelled data:")
    w("")
    w(md_table(coords, 5))
    w("")
    dec_view = december[["date", "predicted_rate", "market_index_filled", "market_index_from_loads",
                         "quote_signal_filled", "quote_signal_from_loads"]].copy()
    dec_view["predicted_rate_if_trend_required"] = alt_december["predicted_rate"].to_numpy()
    for col in ("predicted_rate", "predicted_rate_if_trend_required"):
        dec_view[col] = dec_view[col].map(lambda v: f"{v:,.2f}")
    for col in ("market_index_filled", "quote_signal_filled"):
        dec_view[col] = dec_view[col].map(lambda v: f"{v:.4f}")
    w(md_table(dec_view))
    w("")
    w("## Predictions against recent prices")
    w("")
    w(md_table(rpm, 3))
    w("")
    w(f"Validation predictions: {len(predictions):,} rows, min {predictions['predicted_rate'].min():,.2f}, "
      f"median {predictions['predicted_rate'].median():,.2f}, max {predictions['predicted_rate'].max():,.2f}. "
      f"With the trend required they would differ by a median of "
      f"{100 * ((alt_predictions['predicted_rate'] / predictions['predicted_rate']) - 1).median():.2f}%.")
    w("")
    path.write_text("\n".join(out) + "\n", encoding="utf-8", newline="\n")
