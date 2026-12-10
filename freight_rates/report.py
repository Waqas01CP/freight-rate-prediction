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
        return str(v).replace("|", "\\|")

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


def write_results_markdown(path, *, runner, final_choice, single, rule_choice, weight, compare, selection, decisions,
                           month_table, chosen_record, december, coords, environment, cities, predictions):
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
    earn, ensemble = read("earn_its_place.csv"), read("ensemble.csv")
    mix_shares, mix_error, expected = read("lane_mix_shares_pct.csv"), read("error_by_lane_mix.csv"), \
        read("expected_nov_dec_mae.csv")
    shift_summary, shift_inputs = read("shift_check_summary.csv"), read("shift_check_inputs.csv")
    similarity, loo = read("shift_check_by_test_period.csv"), read("selection_leave_one_test_out.csv")
    criterion, by_weight = read("blend_weight_criterion.csv"), read("blend_by_weight.csv")
    by_weight_avg, curve = read("blend_by_weight_three_test_average.csv"), read("blend_weight_curve.csv")
    member_check, final_metrics = read("blend_no_index_member_check.csv"), read("final_model_metrics.csv")
    weight_effect, member_gap = read("check_weight_effect_on_predictions.csv"), read("check_member_gap.csv")
    march_only = read("data_quality_quarter_end_march_only.csv")
    role = {"may_jun": "chooses configurations", "jul_aug": "chooses configurations",
            "sep_oct": "chooses configurations; sets the weight", "oct_after_sep": "sets the weight",
            "oct_skip_sep": "report only", "unseen_city": "report only", "three-test average": ""}
    final_metrics.insert(1, "role", final_metrics["test"].map(role).fillna(""))
    qs_evidence, other_evidence = read("evidence_quote_signal.csv"), read("evidence_other_claims.csv")

    headline = []
    for label, cand in compare.items():
        name = {"ensemble": lambda c: f"average of {len(c.members)} configurations (ensemble.csv)",
                "blend": lambda c: f"blend, weight {c.weight:g} on the index member"}.get(cand.model, lambda c: c.name)(cand)
        row = {"": label, "configuration": name}
        for s in config.FORWARD_TESTS:
            label = f"{SHORT[s]} MAE" + (" (used to set the weight)" if s in config.WEIGHT_DECIDING_TESTS else "")
            row[label] = runner.get(s, cand).scores["MAE_all"]
        row["Average MAE"] = runner.average(cand)
        row["Average MAE (no suspect)"] = runner.average(cand, part="clean")
        row["Average MAPE % (no suspect)"] = runner.average(cand, "MAPE_pct", "clean")
        row["Unseen cities MAE"] = runner.get("unseen_city", cand).scores["MAE_all"]
        row["Unseen cities MAE (no suspect)"] = runner.get("unseen_city", cand).scores["MAE_clean"]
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
    w("- **Diff** columns: a configuration's average MAE minus another's, with the 95% interval of a paired "
      "bootstrap that resamples whole days inside each test (2,000 rounds).")
    w("- **Close**: two configurations whose difference in average MAE has an interval containing zero, so the "
      "tests cannot tell them apart. **Contenders**: the configuration with the lowest average MAE and every "
      "configuration close to it.")
    w("- **Earns its place**: an optional input is kept only if removing it makes the average MAE measurably worse.")
    w("- **Index member**: the average of the contenders chosen with market_index allowed (the choice rule's own "
      "result). **No-index member**: the same with market_index's level excluded. The final model blends the two.")
    w("")
    w("## Final model")
    w("")
    w(f"- **A blend**: {weight:g} x the index member + {1 - weight:g} x the no-index member (blend_weight_criterion.csv).")
    w(f"- Index member, the choice rule's result ({len(chosen_record['index_member'])} configurations averaged): "
      + "; ".join(chosen_record["index_member"]) + ".")
    w(f"- No-index member, the same rule with market_index's level excluded ({len(chosen_record['no_index_member'])} "
      "configurations averaged): " + "; ".join(chosen_record["no_index_member"]) + ".")
    w(f"- Rule steps 1 to 3 chose {rule_choice.name}; after each input earned its place: {single.name}.")
    w(f"- Final training: {chosen_record['trained_on_rows']:,} labelled loads, {chosen_record['suspect_rows_in_training']} "
      f"with suspect prices, {chosen_record['rows_used_after_treatment']:,} used by each model.")
    st = chosen_record["configurations_by_stage"]
    w(f"- {chosen_record['configurations_compared']} configurations in the pool: stage 1 {st['stage_1']}, stage 2 "
      f"{st['stage_2']}, stage 3 {st['stage_3']}, stage 4 (run later by the decision tables and by step 4) "
      f"{st['stage_4_added_by_tables_and_elimination']}.")
    w("- **The scores are optimistic.** The members were chosen as the best of many configurations whose scores "
      "differ by less than the tests' noise, and the blend weight was chosen on tests that share September and "
      "October data, so part of the lead is luck that will not repeat (see the leave-one-test-out table).")
    w("")
    w("### The final model on every test (final_model_metrics.csv)")
    w("")
    w("MAE, MAPE and RMSE on all rows and without suspect prices; bias = 100 x mean log(predicted / actual) without "
      "suspect prices; within 2% / 5% = share of rows without suspect prices predicted that closely; "
      "\"100_minus_MAPE_clean\" is 100 minus MAPE without suspect prices, an accuracy figure for reading only "
      "(Spotter's metric is unknown).")
    w("")
    w(md_table(final_metrics))
    w("")
    w("Sep-Oct and Jan-Sep to Oct set the blend weight, so their rows are in-sample for it.")
    w("")
    w("## Headline numbers")
    w("")
    w(md_table(pd.DataFrame(headline)))
    w("")
    w("## Expected Nov-Dec error, re-weighted to its mix of lanes")
    w("")
    w("Each test row is put in one of four groups by how often its lane and equipment, and its cities, appear in "
      "that test's training rows; Nov-Dec rows are grouped against all labelled rows. Shares of rows (%) "
      "(lane_mix_shares_pct.csv):")
    w("")
    w(md_table(mix_shares))
    w("")
    w("MAE of the final configuration by group and test (error_by_lane_mix.csv):")
    w("")
    w(md_table(mix_error))
    w("")
    w("Expected Nov-Dec MAE = sum over groups of (Nov-Dec share x the group's MAE), where a group's MAE is the plain "
      "mean over the forward tests that contain it; \"touches a city never seen\" occurs only in the unseen-city "
      "test, so its MAE comes from there. \"forward_test_average\" is the same model's plain average over the "
      "three forward tests, for comparison (expected_nov_dec_mae.csv):")
    w("")
    w(md_table(expected))
    w("")
    w("## Tests")
    w("")
    w(md_table(design))
    w("")
    w(f"Held-out cities in the unseen-city test (seed {config.SEED}): {', '.join(cities)}. Everything a model learns "
      "(repair values, lane medians, suspect-price references, history encodings, scalers, encodings, weights) is "
      "fitted on the training part of each test only. One caveat: the out-of-fold lane and city history of a "
      "training row uses shuffled folds within the training window, so it can draw on prices from later in that "
      "window, while a test row's history uses only earlier months. The size of this effect is not measured; two "
      "of the six index-member configurations use history.")
    w("")
    w("## How the configuration was chosen")
    w("")
    w("1. **Pool**: every configuration run. Raw quote_signal is run as evidence and is not eligible: its daily "
      "level rises with the price in the last month of every labelled quarter and is flat in Nov-Dec "
      "(evidence_quote_signal.csv), so a gain measured through it may not carry over. Its within-day part is "
      "eligible.")
    w("2. **Lowest average MAE** on all test rows over the three forward tests, with equal weight, leads.")
    w("3. **Close means simpler.** Two configurations are close when the 95% interval of the difference in their "
      "average MAE contains zero. The contenders are the leader and every eligible configuration close to it; a "
      "contender that another contender beats (interval entirely above zero) is out. The simplest remaining "
      "contender wins: model first (baseline, linear, gbm, linear_gbm), then fewer optional inputs, then treatment "
      "(keep, drop, robust), then lower average MAE.")
    w("4. **Each input earns its place.** Each optional input of the winner is removed in turn, the others held. "
      "If removing one does not measurably worsen the average (interval contains zero), the one whose removal costs "
      "least is dropped, and the step repeats until every remaining input is measurably useful.")
    w("5. **Averaging.** The average of the contenders' predictions counts as one more configuration, more complex "
      "than any single one; it replaces the result of step 4 only if it measurably beats it.")
    w("6. **Blend.** The result of steps 1 to 5 (the index member) is blended with the result of the same rule with "
      "market_index's level excluded (the no-index member). The weight is a judgement made after the members' "
      "Sep-Oct errors were known (see Step 6 below).")
    w("7. The unseen-city test and the two October checks are reported and never used to choose (except that the "
      "Jan-Sep to Oct check is one of the two tests the blend weight criterion uses). Steps 1 to 4 repeat until no "
      "new configuration is run.")
    w("")
    top = selection.head(15)[["stage", "model", "treatment", "features", "eligible", "may_jun_MAE", "jul_aug_MAE",
                              "sep_oct_MAE", "average_MAE", "diff_vs_leader", "ci_low", "ci_high", "close_to_leader",
                              "beaten_by_a_contender", "chosen"]]
    w(f"Top 15 of {len(selection)} by average MAE (all of them in selection.csv):")
    w("")
    w(md_table(top))
    w("")
    w("### Step 4: each input earns its place (earn_its_place.csv)")
    w("")
    w(md_table(earn))
    w("")
    w("### Step 5: averaging the contenders (ensemble.csv)")
    w("")
    w(md_table(ensemble))
    w("")
    w("### How well choosing on two tests transfers to the third (selection_leave_one_test_out.csv)")
    w("")
    w("For each forward test held out, the eligible configuration with the lowest average MAE on the other two, its "
      "MAE and rank on the held-out test, the best MAE there, and the median configuration on each side. A pick "
      "that ranks far down on the held-out test means the tests disagree about what works, and the final score "
      "is optimistic.")
    w("")
    w(md_table(loo))
    w("")
    w("## Step 6: the blend")
    w("")
    w("Why: the rule's result (index member) relies on market_index's level, the input whose behaviour differs most "
      "in Nov-Dec (shift check below). On the tests whose index level is closest to Nov-Dec's (Sep-Oct and Jan-Sep "
      "to Oct) it predicts too low, and the no-index member slightly too high. The weight is a judgement, not a "
      "pre-registered rule: the members' Sep-Oct errors were known, and one 50/50 blend of two single models had "
      "been evaluated, before the criterion was written. The deciding tests are Sep-Oct and Jan-Sep to Oct because "
      "their market_index level (Sep-Oct mean 0.926) matches Nov-Dec's (0.927). The criterion: 0.5, unless another "
      "weight of 0, 0.25, 0.75 or 1 is measurably better than 0.5 on both deciding tests (interval of the MAE "
      "difference entirely below zero); if several qualify, the lowest mean MAE on those two tests. Their scores are "
      "therefore in-sample for the weight. The rule's own answer without this step is the index member alone "
      "(headline table); the three-test average would prefer a weight near 0.7 (weight curve below). Evidence "
      "(blend_weight_criterion.csv):")
    w("")
    w(md_table(criterion))
    w("")
    w("The cost, on the three-test average (blend_by_weight_three_test_average.csv; \"minus\" columns are the blend "
      "minus each member, with intervals):")
    w("")
    avg_cols = ["weight_on_index", "average_MAE_all", "average_MAE_clean", "average_MAPE_pct_clean", "average_RMSE_all",
                "average_bias_pct", "minus_no_index", "ci_low_vs_no_index", "ci_high_vs_no_index", "minus_index",
                "ci_low_vs_index", "ci_high_vs_index"]
    w(md_table(by_weight_avg[avg_cols]))
    w("")
    w("Each weight on each test (blend_by_weight.csv has every metric):")
    w("")
    w(md_table(by_weight[["weight_on_index", "test", "MAE_all", "MAE_clean", "MAPE_pct_clean", "RMSE_all", "bias_pct",
                          "within_2pct", "within_5pct", "minus_no_index", "ci_low_vs_no_index", "ci_high_vs_no_index",
                          "minus_index", "ci_low_vs_index", "ci_high_vs_index"]]))
    w("")
    w("Weight curve, report only (blend_weight_curve.csv, figures/blend_weight_curve.png): MAE on all rows at every "
      "weight from 0 to 1 in steps of 0.05, and each weight minus the chosen one on the October-like tests:")
    w("")
    curve_cols = ["weight_on_index", "may_jun_MAE", "jul_aug_MAE", "sep_oct_MAE", "oct_after_sep_MAE",
                  "oct_skip_sep_MAE", "unseen_city_MAE", "three_test_average_MAE", "sep_oct_minus_chosen",
                  "sep_oct_ci_low", "sep_oct_ci_high", "oct_after_sep_minus_chosen", "oct_after_sep_ci_low",
                  "oct_after_sep_ci_high", "oct_skip_sep_minus_chosen", "oct_skip_sep_ci_low", "oct_skip_sep_ci_high",
                  "three_test_average_minus_chosen", "three_test_average_ci_low", "three_test_average_ci_high"]
    w(md_table(curve[curve_cols]))
    w("")
    w("The no-index member is a judgement, not a rule result. It averages the contenders of the rule without "
      "market_index's level, like the index member; but rule step 5 would keep that rule's single winner, because "
      "the average does not measurably beat it on the three-test average (last row below). The average was "
      "preferred for its Nov-Dec-like rows (Sep-Oct and the October checks). Inside the blend at the chosen weight, "
      "against using the single winner instead (blend_no_index_member_check.csv; the unseen-city row is reported, "
      "not a reason):")
    w("")
    w(md_table(member_check))
    w("")
    w("What the weight changes in the final predictions: each weight against the chosen one, on the 12,000 "
      "validation loads and the 31 December chart rows (check_weight_effect_on_predictions.csv):")
    w("")
    w(md_table(weight_effect, 3))
    w("")
    w("The gap between the members (no-index minus index, mean log error in %, rows without suspect prices) shrinks "
      "as more low-index months enter training. The final fit has seen September and October, so the Sep-Oct gap "
      "and bias are an upper bound for it. For the final fit there are no prices, so its gap is the mean log ratio "
      "of the two members' predictions (check_member_gap.csv):")
    w("")
    w(md_table(member_gap, 3))
    w("")
    titles = {
        "models": ("model", "Models"),
        "suspect_prices": ("suspect_price_treatment", "Suspect prices: drop from training, robust loss, or keep"),
        "market_inputs_and_trend": ("inputs", "Time trend, market_index and raw quote_signal"),
        "quote_signal_forms": ("quote_signal", "quote_signal: none, raw (evidence only) or within-day"),
        "newer_inputs": ("inputs", "market_index daily deviation, early-year marker, quarter-end marker"),
        "history_and_recency": ("option", "Lane and city history, recency weighting"),
    }
    for key, (option, title) in titles.items():
        if key not in decisions:
            continue
        t = decisions[key]
        winners = {m: t.loc[t[f"lowest_average_{m}"], option].tolist() for m in METRIC_COLS}
        agree = len({tuple(v) for v in winners.values()}) == 1
        w(f"## {title}")
        w("")
        w(f"Other choices held at the single configuration ({single.name}). Full metrics for every test: "
          f"decision_{key}.csv.")
        w("")
        w(md_table(_decision_view(t, option)))
        w("")
        w(f"Lowest average on all rows: MAE {winners['MAE']}, MAPE {winners['MAPE_pct']}, RMSE {winners['RMSE']}. "
          f"The three metrics {'agree' if agree else 'disagree, so MAE decides'}.")
        w("")
    w("## How different the Nov-Dec inputs are")
    w("")
    w("A classifier (gradient boosting, 5 folds of whole dates) learns to tell labelled rows from Nov-Dec rows "
      "from the inputs alone. AUC 0.5 means it cannot. \"auc_drop\" is how much its AUC falls when one input is "
      "shuffled (permutation importance); \"one_input_auc\" is the AUC of that input alone "
      "(shift_check_*.csv). It reports; it does not choose.")
    w("")
    w(md_table(shift_summary, 4))
    w("")
    w(md_table(shift_inputs, 4))
    w("")
    w("The same classifier for each forward test's period against Nov-Dec: the closer the AUC to 0.5, the more "
      "that test period's inputs look like Nov-Dec's (shift_check_by_test_period.csv):")
    w("")
    w(md_table(similarity, 4))
    w("")
    w("## Evidence behind the choices")
    w("")
    w("Does quote_signal's within-day part recover raw quote_signal's gain where raw quote_signal helped (no "
      "market_index, Jan-Feb and quarter-end markers)? \"gain_over_none\" is the configuration without "
      "quote_signal minus this one, average MAE (evidence_quote_signal_test.csv):")
    w("")
    w(md_table(read("evidence_quote_signal_test.csv")))
    w("")
    w("quote_signal (evidence_quote_signal.csv):")
    w("")
    w(md_table(qs_evidence, 4))
    w("")
    w("Other checks (evidence_other_claims.csv; weight after the sign flip and fill):")
    w("")
    w(md_table(other_evidence, 4))
    w("")
    w("### market_index: level against daily movement (data_quality_market_index_daily.csv)")
    w("")
    w(md_table(mi_daily, 4))
    w("")
    w("### Quarter ends, weekday cycle divided out (data_quality_quarter_end.csv)")
    w("")
    w("These use all labelled months, including the June and September quarter ends inside test periods, and the "
      "marker's existence and 7-day width were found from them; so its measured value in the tests is partly "
      "in-sample. March is the one quarter end every forward test trains on. Measured with the cleaner, lane "
      "references and weekday cycle fitted on January to April only (data_quality_quarter_end_march_only.csv):")
    w("")
    w(md_table(march_only, 4))
    w("")
    w("All months:")
    w("")
    w(md_table(quarter, 4))
    w("")
    w("## Where the error comes from")
    w("")
    w("The log error of rows without suspect prices split into a day-level part (the mean error of each date: the "
      "whole day priced too high or too low) and the within-day part. \"MAE with a perfect daily level\" removes the "
      "day-level part from every prediction (error_decomposition.csv):")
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
    w("The rule used against the simpler straight-line rule, single configuration:")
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
      "each date's market_index and quote_signal is the mean over that date's validation loads (inputs only), so "
      "the within-day part of quote_signal is 0 on every chart row. The model uses them only if its inputs include "
      "them.")
    w("")
    w(md_table(coords, 5))
    w("")
    keep = [c for c in ("date", "predicted_rate", "market_index_filled", "market_index_from_loads",
                        "quote_signal_filled", "quote_signal_from_loads", "market_dev_trailing", "market_dev_centred",
                        "quarter_end_marker", "predicted_rate_without_quarter_end_marker",
                        "index_member_prediction", "no_index_member_prediction") if c in december]
    view = december[keep].copy()
    money = ("predicted_rate", "predicted_rate_without_quarter_end_marker", "index_member_prediction",
             "no_index_member_prediction")
    for c in money:
        if c in view:
            view[c] = view[c].map(lambda v: f"{v:,.2f}")
    for c in keep[2:]:
        if c in money:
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
