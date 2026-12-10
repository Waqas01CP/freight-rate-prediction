"""From the raw data files to both prediction files, every result table and every figure.

    python run_pipeline.py

Steps:
 1. Measure the data problems and the claims the choices rest on (results/data_quality_*.csv,
    results/evidence_*.csv), and how different the Nov-Dec inputs are (results/shift_*.csv).
 2. Run the configurations on the four tests, in stages (results/all_test_results.csv).
 3. Choose: lowest average MAE, close means simpler, each input earns its place, then
    averaging (results/selection.csv, results/earn_its_place.csv, results/ensemble.csv),
    and lay out each decision (results/decision_*.csv).
 4. Train the final configuration on all labelled loads and predict validation.csv and
    the December chart rows (validation_predictions.csv, data/december_chart_inputs.csv).
 5. Expected Nov-Dec error re-weighted to its mix of seen and unseen lanes, checks
    against recent prices, the error split and the figures.
 6. Write results/RESULTS.md, a readable summary of all of the above.

Runtime is about 25 to 50 minutes on a laptop (results/run_log.txt), most of it in step 2.
"""

from __future__ import annotations

import json
import platform
import sys
import time
from dataclasses import replace
from importlib.metadata import version

import numpy as np
import pandas as pd

from freight_rates import config, data_quality, figures
from freight_rates.cleaning import InputCleaner, SuspectPriceRule
from freight_rates.data import in_period, load_december_inputs, load_labelled, load_validation
from freight_rates.evaluation import (LANE_MIX, error_decomposition, held_out_cities, lane_mix, make_split,
                                      run_test)
from freight_rates.blend import REPORT_TESTS, blend_by_weight, choose_weight, weight_curve
from freight_rates.blend import metrics as blend_metrics
from freight_rates.experiments import (ALL_TESTS, BASE_FEATURE_SETS, BASELINE_FEATURES, Blend, Ensemble,
                                       ExperimentRunner, broader_grid, candidate_grid, choose, date_market_grid,
                                       decision_table, earn_its_place, eligible, leave_one_test_out, metrics_agree,
                                       new_input_options)
from freight_rates.features import FeatureSet, quarter_end
from freight_rates.final import (december_market_fill, december_model_inputs, fit_final, predict_december,
                                 predict_validation, predict_without_quarter_end)
from freight_rates.models import Candidate
from freight_rates.report import write_results_markdown
from freight_rates.shift import shift_check, similarity_by_test

RESULTS = config.RESULTS_DIR
MAX_CHOICE_ROUNDS = 6


class Log:
    """Prints and keeps every line for results/run_log.txt."""

    def __init__(self):
        self.lines = []

    def __call__(self, text=""):
        print(text, flush=True)
        self.lines.append(str(text))

    def save(self):
        (RESULTS / "run_log.txt").write_text("\n".join(self.lines) + "\n", encoding="utf-8", newline="\n")


def save(frame: pd.DataFrame, name: str, round_to=4):
    frame.round(round_to).to_csv(RESULTS / name, index=False, lineterminator="\n")


def write_json(name: str, data: dict):
    (RESULTS / name).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8", newline="\n")


def main():
    started = time.time()
    RESULTS.mkdir(exist_ok=True)
    config.FIGURES_DIR.mkdir(exist_ok=True)
    # written only when the final model uses the quarter-end marker
    (RESULTS / "check_quarter_end_marker_in_december.csv").unlink(missing_ok=True)
    log = Log()
    log("Command: python run_pipeline.py")
    environment = {
        "python": sys.version.split()[0], "platform": platform.platform(),
        **{pkg: version(pkg) for pkg in ("numpy", "pandas", "scikit-learn", "scipy", "matplotlib")},
        "seed": config.SEED,
    }
    write_json("environment.json", environment)
    log(f"Environment: {environment}")

    labelled, validation, december = load_labelled(), load_validation(), load_december_inputs()
    log(f"Loaded {len(labelled):,} labelled, {len(validation):,} validation, {len(december)} December rows")

    # ------------------------------------------------------------------ 1. data and evidence
    # Fitted on all labelled rows: these describe the data and define, once, which
    # test rows count as suspect when reporting metrics without them. They never
    # change what a model is trained on.
    ref_cleaner = InputCleaner().fit(labelled)
    labelled_clean = ref_cleaner.transform(labelled)
    ref_rule = SuspectPriceRule().fit(labelled_clean)
    validation_clean = ref_cleaner.transform(validation)

    save(data_quality.cleaning_summary(labelled, validation, ref_cleaner, ref_rule), "data_quality_cleaning_counts.csv")
    save(data_quality.suspect_ratio_histogram(labelled_clean, ref_rule), "data_quality_suspect_ratio_histogram.csv")
    for name, table in data_quality.suspect_spread(labelled_clean, ref_rule).items():
        save(table, f"data_quality_suspect_by_{name}.csv")
    save(data_quality.distance_evidence(labelled, ref_cleaner), "data_quality_distance_evidence.csv")
    monthly = data_quality.market_inputs_by_month(labelled_clean, validation_clean, ref_rule)
    save(monthly, "data_quality_market_inputs_by_month.csv")
    save(data_quality.market_index_daily_evidence(labelled_clean, ref_rule), "data_quality_market_index_daily.csv")
    save(data_quality.quarter_end_evidence(labelled_clean, ref_rule), "data_quality_quarter_end.csv")
    save(data_quality.quarter_end_march_only(labelled), "data_quality_quarter_end_march_only.csv")
    save(data_quality.quote_signal_evidence(labelled_clean, validation_clean, ref_rule), "evidence_quote_signal.csv")
    save(data_quality.other_claims_evidence(labelled_clean, validation_clean, ref_rule), "evidence_other_claims.csv")
    shift_summary, shift_importance = shift_check(labelled_clean, validation_clean)
    save(shift_summary, "shift_check_summary.csv")
    save(shift_importance, "shift_check_inputs.csv")
    save(similarity_by_test(labelled_clean, validation_clean,
                            {f"{s} test period": config.SPLITS[s]["test"] for s in config.FORWARD_TESTS}),
         "shift_check_by_test_period.csv")
    log(f"Shift check: out-of-fold AUC {shift_summary['out_of_fold_auc'].iloc[0]:.3f}")
    log(f"Suspect prices in labelled data: {int(ref_rule.flag(labelled_clean).sum())}")

    cities = held_out_cities(labelled)
    split_rows, mix_shares = [], []
    for split in ALL_TESTS + config.REPORT_ONLY_TESTS:
        train, test = make_split(labelled, split)
        split_rows.append({"test": split, "description": config.TEST_LABELS[split],
                           "train_period": " to ".join(config.SPLITS[split]["train"]),
                           "test_period": " to ".join(config.SPLITS[split]["test"]),
                           "train_rows": len(train), "test_rows": len(test),
                           "used_to_choose": "configuration" if split in config.FORWARD_TESTS else
                           "blend weight" if split in config.WEIGHT_DECIDING_TESTS else "no",
                           "held_out_cities": ", ".join(cities) if split == "unseen_city" else ""})
        shares = lane_mix(train, test).value_counts(normalize=True)
        mix_shares.append({"rows": split, **{k: 100 * shares.get(k, 0.0) for k in LANE_MIX}})
    shares = lane_mix(labelled, validation).value_counts(normalize=True)
    mix_shares.append({"rows": "Nov-Dec against all labelled", **{k: 100 * shares.get(k, 0.0) for k in LANE_MIX}})
    save(pd.DataFrame(split_rows), "tests_design.csv")
    save(pd.DataFrame(mix_shares), "lane_mix_shares_pct.csv")
    log(f"Unseen-city test holds out (seed {config.SEED}): {', '.join(cities)}")

    # ------------------------------------------------------------------ 2. tests
    runner = ExperimentRunner(labelled, ref_cleaner, ref_rule, log)
    stage1 = candidate_grid()
    for split in ALL_TESTS:
        log(f"Stage 1: {len(stage1)} configurations on the {split} test")
        runner.run(stage1, split)
    stage1_choice, _, _ = choose(runner, stage1)
    log(f"Stage 1 choice: {stage1_choice.name}")

    stage2 = [c for c in date_market_grid(stage1_choice.treatment) if c not in stage1]
    for split in ALL_TESTS:
        log(f"Stage 2: {len(stage2)} configurations on the {split} test")
        runner.run(stage2, split)
    first_choice, _, _ = choose(runner, stage1 + stage2)
    log(f"Choice after stage 2: {first_choice.name}")

    stage3 = [c for c in broader_grid(first_choice) if c not in stage1 + stage2]
    for split in ALL_TESTS:
        log(f"Stage 3: {len(stage3)} configurations (history, recency) on the {split} test")
        runner.run(stage3, split)

    # ------------------------------------------------------------------ 3. choice
    # Steps 1 to 4 of the rule are repeated until no configuration is run that is not
    # already in the pool (the decision tables and step 4 may run new ones). The same
    # rule with market_index's level also excluded runs alongside: it gives the
    # no-index member of the final blend (step 6), and its runs join the pool too.
    pool = stage1 + stage2 + stage3
    for round_ in range(1, MAX_CHOICE_ROUNDS + 1):
        rule_choice, selection, contenders = choose(runner, pool)
        single, earn_steps = earn_its_place(runner, rule_choice)
        decisions = _decision_tables(runner, single)
        alt_rule, _, alt_contenders = choose(runner, pool, _no_market_level)
        alt_single, _ = earn_its_place(runner, alt_rule)
        extra = [c for (split, c) in runner.results
                 if split == config.FORWARD_TESTS[0] and c not in pool and not isinstance(c, (Ensemble, Blend))]
        log(f"Choice round {round_}: rule {rule_choice.name}; after inputs earn their place {single.name}; "
            f"{len(extra)} new configurations")
        if not extra:
            break
        pool += extra
    else:
        log(f"The choice did not settle within {MAX_CHOICE_ROUNDS} rounds; the last round is reported")

    stage_of = {c: 1 if c in stage1 else 2 if c in stage2 else 3 if c in stage3 else 4 for c in pool}
    selection.insert(0, "stage", [stage_of[c] for c in _candidates(selection, pool)])
    save(selection, "selection.csv")
    save(earn_steps, "earn_its_place.csv")
    save(leave_one_test_out(runner, pool), "selection_leave_one_test_out.csv")

    # Step 5: the average of the contenders' predictions, against the single configuration.
    ensemble_rows = []
    index_member = _with_ensemble(runner, single, contenders, ensemble_rows, "rule")
    log(f"Rule's result (index member): {index_member.name}")

    # Step 6: the blend. The rule's result relies on market_index's level, whose
    # behaviour differs most in Nov-Dec, and it predicts too low on the tests whose index
    # level is closest to Nov-Dec's. The no-index member is built the same way as the
    # index member (the average of the contenders) from the rule with market_index's
    # level excluded. The weight comes from the criterion fixed in freight_rates/blend.py.
    no_index_member = Ensemble(tuple(sorted(alt_contenders, key=lambda c: c.name))) \
        if len(alt_contenders) > 1 else alt_contenders[0]
    ensemble_rows.append({"rule": "market_index level excluded (no-index member of the blend)",
                          "configuration": no_index_member.name,
                          "members": len(getattr(no_index_member, "members", [no_index_member])),
                          **{f"{s}_MAE": runner.get(s, no_index_member).scores["MAE_all"] for s in ALL_TESTS},
                          "average_MAE": runner.average(no_index_member),
                          "average_MAE_clean": runner.average(no_index_member, part="clean"),
                          "single_choice": alt_single.name, "single_average_MAE": runner.average(alt_single)})
    save(pd.DataFrame(ensemble_rows), "ensemble.csv")
    weight, criterion = choose_weight(runner, no_index_member, index_member)
    final_choice = Blend(no_index_member, index_member, weight)
    save(criterion, "blend_weight_criterion.csv")
    by_weight, by_weight_avg = blend_by_weight(runner, no_index_member, index_member)
    save(by_weight, "blend_by_weight.csv")
    save(by_weight_avg, "blend_by_weight_three_test_average.csv")
    curve = weight_curve(runner, no_index_member, index_member, weight)
    save(curve, "blend_weight_curve.csv")
    # The no-index member as an average of contenders, against the single no-index winner,
    # inside the blend at the chosen weight.
    member_rows = []
    other = Blend(alt_single, index_member, weight)
    for split in config.WEIGHT_DECIDING_TESTS + ["oct_skip_sep", "unseen_city"]:
        b = runner.bootstrap_one(split, final_choice, other)
        member_rows.append({"test": split, "final_MAE": runner.get(split, final_choice).scores["MAE_all"],
                            "with_single_no_index_MAE": runner.get(split, other).scores["MAE_all"],
                            "final_minus_other": b["mae_diff"], "ci_low": b["ci_low"], "ci_high": b["ci_high"]})
    b = runner.bootstrap(final_choice, other)
    member_rows.append({"test": "three-test average", "final_MAE": runner.average(final_choice),
                        "with_single_no_index_MAE": runner.average(other), "final_minus_other": b["mae_diff"],
                        "ci_low": b["ci_low"], "ci_high": b["ci_high"]})
    save(pd.DataFrame(member_rows), "blend_no_index_member_check.csv")
    final_rows = [{"test": s, **blend_metrics(runner.get(s, final_choice).test)} for s in REPORT_TESTS]
    fwd = [r for r in final_rows if r["test"] in config.FORWARD_TESTS]
    final_rows.append({"test": "three-test average", **{k: np.mean([r[k] for r in fwd]) for k in fwd[0] if k != "test"}})
    save(pd.DataFrame(final_rows), "final_model_metrics.csv")
    log(f"Blend weight on the index member: {weight}")
    log(f"Final configuration: {final_choice.name}")

    # Evidence for excluding raw quote_signal: where raw quote_signal helped (no
    # market_index, Jan-Feb and quarter-end markers), does its within-day part alone
    # recover the gain? Configurations from stage 2, nothing new is run.
    qs_rows = []
    for model in ("gbm", "linear_gbm"):
        base = FeatureSet(False, False, trend=False, early_year="jan_feb", quarter_end=True)
        forms = {"none": base, "raw": replace(base, quote_signal=True), "within-day": replace(base, quote_within_day=True)}
        none = Candidate(model, "drop", forms["none"])
        for label, fs in forms.items():
            cand = Candidate(model, "drop", fs)
            b = runner.bootstrap(none, cand) if label != "none" else {"mae_diff": 0.0, "ci_low": 0.0, "ci_high": 0.0}
            qs_rows.append({"model": model, "quote_signal": label, "configuration": cand.name,
                            **{f"{t}_MAE": runner.get(t, cand).scores["MAE_all"] for t in ALL_TESTS},
                            "average_MAE": runner.average(cand),
                            "gain_over_none": b["mae_diff"], "ci_low": b["ci_low"], "ci_high": b["ci_high"]})
    save(pd.DataFrame(qs_rows), "evidence_quote_signal_test.csv")

    for name, table in decisions.items():
        save(table, f"decision_{name}.csv")
        log(f"decision_{name}: average MAE, MAPE and RMSE agree: {metrics_agree(table)}")

    trend_best, _, _ = choose(runner, [c for c in stage1 if c.features.trend])
    baseline = Candidate("baseline", "drop", BASELINE_FEATURES)
    compare = {"final": final_choice, "index member (the rule's result)": index_member,
               "no-index member (rule without market_index level)": no_index_member,
               "baseline": baseline, "best with a time trend": trend_best}
    for split in config.REPORT_ONLY_TESTS:  # report-only October checks, for every row of the comparison
        runner.run(list(compare.values()), split)
    save(runner.all_scores(), "all_test_results.csv")

    # Distance rule: the rule used against the simpler straight-line rule (single configuration).
    dist_rows = []
    for rule in ("lane", "straight_ratio"):
        for split in config.FORWARD_TESTS:
            res = run_test(single, labelled, split, ref_cleaner, ref_rule, distance_rule=rule)
            dist_rows.append({"distance_rule": rule, **res.scores})
    save(pd.DataFrame(dist_rows), "decision_distance_rule.csv")

    # Error by month, where the error comes from, and by seen and unseen lanes.
    month_rows, decomposition_rows, mix_rows = [], [], []
    figure_compare = {k: compare[k] for k in ("final", "baseline", "best with a time trend")}
    for split in ALL_TESTS + config.REPORT_ONLY_TESTS:
        train, _ = make_split(labelled, split)
        for label, cand in compare.items():
            t = runner.get(split, cand).test
            for month, f in t.groupby(t["date"].dt.strftime("%Y-%m")):
                c = f[~f["suspect"]]
                month_rows.append({
                    "test": split, "month": month, "model": label, "configuration": cand.name,
                    "MAE_all": (f["predicted"] - f[config.TARGET]).abs().mean(),
                    "MAE_clean": (c["predicted"] - c[config.TARGET]).abs().mean(),
                    "mean_signed_error_pct_clean": 100 * ((c["predicted"] - c[config.TARGET]) / c[config.TARGET]).mean(),
                })
            decomposition_rows.append({"test": split, "model": label, "configuration": cand.name,
                                       **error_decomposition(t)})
        if split in config.REPORT_ONLY_TESTS:
            continue
        t = runner.get(split, final_choice).test
        cat = lane_mix(train, t)
        for k in LANE_MIX:
            f = t[cat == k]
            if len(f):
                c = f[~f["suspect"]]
                mix_rows.append({"test": split, "lane_mix": k, "rows": len(f),
                                 "MAE_all": (f["predicted"] - f[config.TARGET]).abs().mean(),
                                 "MAE_clean": (c["predicted"] - c[config.TARGET]).abs().mean()})
    month_table = pd.DataFrame(month_rows)
    save(month_table, "error_by_test_month.csv")
    save(pd.DataFrame(decomposition_rows), "error_decomposition.csv")
    mix_table = pd.DataFrame(mix_rows)
    save(mix_table, "error_by_lane_mix.csv")
    save(_expected_nov_dec(mix_table, mix_shares[-1]), "expected_nov_dec_mae.csv")

    # ------------------------------------------------------------------ 4. final model
    log("Training the final configuration on all labelled loads (Jan to Oct 2025)")
    final = fit_final(final_choice, labelled)
    predictions = predict_validation(final, validation)
    predictions.to_csv(config.PREDICTIONS_CSV, index=False, lineterminator="\n")
    fill = december_market_fill(december, validation)
    december_out = predict_december(final, december, fill, validation)
    december_out.to_csv(config.DECEMBER_CSV, index=False, lineterminator="\n")
    coords = final.cleaner_.city_coords_.loc[["Lexington", "Fort Wayne"]].reset_index()
    chart_inputs = december_model_inputs(december, fill)
    december_inputs = final.cleaner_.transform(chart_inputs, context=validation)
    december_record = december_out.copy()
    december_record["market_index_filled"] = fill["market_index"].to_numpy()
    december_record["market_index_from_loads"] = fill["market_index_loads"].to_numpy()
    december_record["quote_signal_filled"] = fill["quote_signal"].to_numpy()
    december_record["quote_signal_from_loads"] = fill["quote_signal_loads"].to_numpy()
    members = _configurations(final_choice)
    december_record["index_member_prediction"] = np.round(final.index_.predict(chart_inputs, context=validation), 2)
    december_record["no_index_member_prediction"] = np.round(
        final.no_index_.predict(chart_inputs, context=validation), 2)
    for kind in sorted({m.features.market_deviation for m in members} - {""}):
        december_record[f"market_dev_{kind}"] = december_inputs[f"market_dev_{kind}"].to_numpy()
    if any(m.features.quarter_end for m in members):
        december_record["quarter_end_marker"] = quarter_end(december_inputs["date"]).to_numpy()
        # What the marker does: the same fitted model with the marker set to 0.
        december_record["predicted_rate_without_quarter_end_marker"] = predict_without_quarter_end(
            final, chart_inputs, context=validation).round(2)
        late = validation["date"].dt.day > validation["date"].dt.days_in_month - config.QUARTER_END_DAYS
        late &= validation["date"].dt.month == 12
        without = predict_without_quarter_end(final, validation[late], context=validation)
        with_marker = predictions.loc[late.to_numpy(), "predicted_rate"].to_numpy()
        change = 100 * (with_marker / without - 1)
        save(pd.DataFrame([{"validation_loads_25_to_31_dec": int(late.sum()),
                            "mean_change_pct": change.mean(), "median_change_pct": pd.Series(change).median(),
                            "min_change_pct": change.min(), "max_change_pct": change.max()}]),
             "check_quarter_end_marker_in_december.csv")
    december_record["inputs_used_by_model"] = _inputs_used(final_choice)
    save(december_record, "december_predictions_and_fills.csv")
    save(coords, "december_coordinates_used.csv", round_to=5)
    log(f"Wrote {config.PREDICTIONS_CSV.name} ({len(predictions):,} rows) and {config.DECEMBER_CSV.name}")

    # Report only, nothing submitted changes. (1) What the weight decision moves in the
    # final predictions. (2) The gap between the members (no-index minus index, mean
    # log error) as more low-index months enter training: on the tests, and in the
    # final fit, which has seen September and October.
    v_index, v_no = final.index_.predict(validation), final.no_index_.predict(validation)
    c_index = final.index_.predict(chart_inputs, context=validation)
    c_no = final.no_index_.predict(chart_inputs, context=validation)
    chosen_v, chosen_c = weight * v_index + (1 - weight) * v_no, weight * c_index + (1 - weight) * c_no
    effect_rows = []
    for w in (0.0, 0.5, 0.7, 1.0):
        v = w * v_index + (1 - w) * v_no
        c = w * c_index + (1 - w) * c_no
        dv, dc = 100 * (v / chosen_v - 1), 100 * (c / chosen_c - 1)
        effect_rows.append({"weight_on_index": w, "against_weight": weight,
                            "validation_signed_median_pct": np.median(dv), "validation_signed_mean_pct": dv.mean(),
                            "validation_absolute_median_pct": np.median(np.abs(dv)),
                            "validation_absolute_p95_pct": np.percentile(np.abs(dv), 95),
                            "validation_absolute_max_pct": np.abs(dv).max(),
                            "december_chart_mean_change_dollars": (c - chosen_c).mean(),
                            "december_chart_mean_change_pct": dc.mean()})
    save(pd.DataFrame(effect_rows), "check_weight_effect_on_predictions.csv")
    gap_rows = []
    for split in REPORT_TESTS:
        i = error_decomposition(runner.get(split, index_member).test)["mean_log_error_pct"]
        n = error_decomposition(runner.get(split, no_index_member).test)["mean_log_error_pct"]
        gap_rows.append({"where": split, "trained_on": " to ".join(config.SPLITS[split]["train"]),
                         "index_member_mean_log_error_pct": i, "no_index_member_mean_log_error_pct": n,
                         "gap_no_index_minus_index_pct": n - i})
    for where, a, b in (("final fit: 12,000 validation loads", v_no, v_index),
                        ("final fit: 31 December chart rows", c_no, c_index)):
        gap_rows.append({"where": where, "trained_on": "2025-01-01 to 2025-10-31",
                         "gap_no_index_minus_index_pct": 100 * np.log(a / b).mean()})
    save(pd.DataFrame(gap_rows), "check_member_gap.csv")

    # ------------------------------------------------------------------ 5. checks and figures
    sep_oct = labelled_clean[in_period(labelled_clean, ("2025-09-01", "2025-10-31"))]
    sep_oct = sep_oct[~ref_rule.flag(sep_oct)]
    nov_dec = validation_clean.assign(predicted_rate=predictions["predicted_rate"].to_numpy())
    save(_rpm_check(sep_oct, nov_dec, ref_rule), "check_rate_per_mile_by_equipment.csv")

    latest = runner.get(config.LATEST_TEST, final_choice).test
    figures.predicted_vs_actual(latest, f"{config.TEST_LABELS[config.LATEST_TEST]} test: final configuration")
    figures.error_by_week({
        config.TEST_LABELS[split]: {label: runner.get(split, cand).test for label, cand in figure_compare.items()}
        for split in config.FORWARD_TESTS
    })
    figures.error_by_month(month_table[month_table["test"].isin(config.FORWARD_TESTS)
                                       & month_table["model"].isin(figure_compare)])
    figures.suspect_prices(ref_rule.ratio(labelled_clean))
    figures.distance_check(labelled_clean)
    figures.weight_problems(labelled)
    figures.market_and_price(monthly)
    figures.quote_signal_by_month(monthly)
    figures.rate_per_mile_check(sep_oct, nov_dec)
    figures.december_chart(december_out, december_record)
    figures.blend_weight_curve(curve, weight)

    # ------------------------------------------------------------------ 6. summary
    chosen_record = {
        "name": final_choice.name, "weight_on_index_member": weight,
        "index_member": [c.name for c in _configurations(index_member)],
        "no_index_member": [c.name for c in _configurations(no_index_member)],
        "rule_choice_before_inputs_earn_their_place": rule_choice.name,
        "single_configuration_after_inputs_earn_their_place": single.name,
        "inputs": _inputs_used(final_choice), "stage_1_choice": stage1_choice.name,
        "trained_on_rows": final.n_fit_rows_, "rows_used_after_treatment": final.n_model_rows_,
        "suspect_rows_in_training": final.n_suspect_in_fit_, "configurations_compared": len(pool),
        "configurations_by_stage": {"stage_1": len(stage1), "stage_2": len(stage2), "stage_3": len(stage3),
                                    "stage_4_added_by_tables_and_elimination":
                                        len(pool) - len(stage1) - len(stage2) - len(stage3)},
    }
    write_json("chosen_configuration.json", chosen_record)
    write_results_markdown(
        RESULTS / "RESULTS.md", runner=runner, final_choice=final_choice, single=single, rule_choice=rule_choice,
        weight=weight,
        compare=compare, selection=selection, decisions=decisions, month_table=month_table,
        chosen_record=chosen_record, december=december_record, coords=coords, environment=environment,
        cities=cities, predictions=predictions,
    )
    log(f"Finished in {time.time() - started:.0f} s")
    log.save()


def _no_market_level(c) -> bool:
    """Eligible under the rule and without market_index's level (its daily deviation is allowed)."""
    return eligible(c) and not c.features.market_index


def _with_ensemble(runner, single, contenders, rows: list, label: str):
    """Rule step 5: the contenders' average replaces ``single`` only if it measurably beats it."""
    ensemble = Ensemble(tuple(sorted(contenders, key=lambda c: c.name)))
    if len(ensemble.members) < 2:
        rows.append({"rule": label, "configuration": "not formed: fewer than 2 contenders",
                     "members": len(ensemble.members), "single_choice": single.name, "ensemble_adopted": False})
        return single
    b = runner.bootstrap(single, ensemble)  # single minus ensemble
    adopt = b["ci_low"] > 0
    rows.append({"rule": label, "configuration": ensemble.name, "members": len(ensemble.members),
                 **{f"{s}_MAE": runner.get(s, ensemble).scores["MAE_all"] for s in ALL_TESTS},
                 "average_MAE": runner.average(ensemble), "average_MAE_clean": runner.average(ensemble, part="clean"),
                 "single_choice": single.name, "single_average_MAE": runner.average(single),
                 "single_minus_ensemble": b["mae_diff"], "ci_low": b["ci_low"], "ci_high": b["ci_high"],
                 "ensemble_adopted": adopt})
    return ensemble if adopt else single


def _decision_tables(runner, chosen: Candidate) -> dict:
    """One table per decision, other choices held at ``chosen`` (a single configuration)."""
    learned = chosen if chosen.model != "baseline" else Candidate("gbm", "drop", BASELINE_FEATURES)
    fs, model, treat = learned.features, learned.model, learned.treatment
    quote_forms = {"no quote_signal": replace(fs, quote_signal=False, quote_within_day=False),
                   "raw quote_signal (evidence only)": replace(fs, quote_signal=True, quote_within_day=False),
                   "quote_signal within-day": replace(fs, quote_signal=False, quote_within_day=True)}
    broader = {f"history {'on' if h else 'off'}, recency {r or 'off'}": replace(fs, history=h, recency=r)
               for h in (False, True) for r in (0, 180, 365)}
    # every combination of daily deviation, early-year and quarter-end markers, with the
    # chosen configuration's other inputs and options kept
    newer = [fs] + [replace(o, quote_within_day=fs.quote_within_day, history=fs.history, recency=fs.recency)
                    for o in new_input_options(fs)]
    return {
        "models": decision_table(runner, {
            "baseline": Candidate("baseline", "drop", BASELINE_FEATURES),
            **{m: Candidate(m, treat, fs) for m in ("linear", "gbm", "linear_gbm")},
        }, chosen, "model"),
        "suspect_prices": decision_table(runner, {
            t: Candidate(model, t, fs) for t in ("keep", "drop", "robust")
        }, chosen, "suspect_price_treatment"),
        "market_inputs_and_trend": decision_table(runner, {
            base.name: Candidate(model, treat, base.with_newer_inputs_of(fs))
            for base in sorted(BASE_FEATURE_SETS, key=lambda f: (not f.trend, f.market_index, f.quote_signal))
        }, chosen, "inputs"),
        "quote_signal_forms": decision_table(runner, {
            label: Candidate(model, treat, f) for label, f in quote_forms.items()
        }, chosen, "quote_signal"),
        "newer_inputs": decision_table(runner, {
            f.name: Candidate(model, treat, f) for f in dict.fromkeys(newer)
        }, chosen, "inputs"),
        "history_and_recency": decision_table(runner, {
            label: Candidate(model, treat, f) for label, f in broader.items()
        }, chosen, "option"),
    }


def _candidates(selection, candidates):
    by_name = {c.name: c for c in candidates}
    return [by_name[f"{m} | {t} | {f}"] for m, t, f in zip(selection["model"], selection["treatment"], selection["features"])]


def _expected_nov_dec(mix_table: pd.DataFrame, nov_dec_shares: dict) -> pd.DataFrame:
    """Expected Nov-Dec MAE: each lane-mix category's MAE, weighted by its Nov-Dec share.

    A category's MAE is the plain mean of its MAE over the forward tests that contain
    it; "touches a city never seen" occurs only in the unseen-city test, so its MAE
    comes from there.
    """
    rows = []
    forward = mix_table[mix_table["test"].isin(config.FORWARD_TESTS)]
    for part in ("all", "clean"):
        total, detail = 0.0, {}
        for k in LANE_MIX:
            source = forward[forward["lane_mix"] == k]
            if source.empty:
                source = mix_table[(mix_table["lane_mix"] == k) & (mix_table["test"] == "unseen_city")]
            detail[k] = source[f"MAE_{part}"].mean()
            total += nov_dec_shares[k] / 100 * detail[k]
        per_test = [np.average(g[f"MAE_{part}"], weights=g["rows"]) for _, g in forward.groupby("test")]
        rows.append({"metric": f"MAE_{part}", **{f"{k} (MAE)": v for k, v in detail.items()},
                     "expected_nov_dec": total, "forward_test_average": float(np.mean(per_test))})
    return pd.DataFrame(rows)


def _configurations(c) -> list:
    """The single configurations inside a configuration, an Ensemble or a Blend."""
    if isinstance(c, Blend):
        return _configurations(c.index) + _configurations(c.no_index)
    if isinstance(c, Ensemble):
        return list(c.members)
    return [c]


def _inputs_used(c) -> str:
    if isinstance(c, Blend):
        return (f"{c.weight:g} x index member [{_inputs_used(c.index)}] + {1 - c.weight:g} x no-index member "
                f"[{_inputs_used(c.no_index)}]")
    if isinstance(c, Ensemble):
        return "average of " + "; ".join(f"[{m.name}: {_inputs_used(m)}]" for m in c.members)
    if c.model == "baseline":
        return "lane (pickup, delivery, equipment) median rate per mile, distance"
    base = ("log distance, equipment, weight, weight missing flag, weight capped flag, "
            "pickup and delivery coordinates, day of week")
    if c.model in ("linear", "linear_gbm"):
        base += ", pickup city, delivery city (linear part)"
    f = c.features
    extra = [n for n, used in (
        ("time trend", f.trend), ("market_index", f.market_index), ("quote_signal", f.quote_signal),
        (f"market_index daily deviation ({f.market_deviation} 7 days)", f.market_deviation),
        (f"early-year marker ({f.early_year})", f.early_year), ("quarter-end marker (last 7 days)", f.quarter_end),
        ("quote_signal within-day", f.quote_within_day), ("lane and city history", f.history),
        (f"recency weighting (half-life {f.recency} days)", f.recency),
    ) if used]
    return base + (", " + ", ".join(extra) if extra else "")


def _rpm_check(sep_oct, nov_dec, rule) -> pd.DataFrame:
    """Rate per mile by equipment, and the level relative to each lane's usual rate.

    The relative level removes differences in the mix of lanes and distances between
    the two periods, so a shift there is a shift in price level.
    """
    rows = []
    for eq in ("Dry Van", "Flatbed", "Reefer"):
        a = sep_oct.loc[sep_oct["equipment"] == eq]
        rpm = a[config.TARGET] / a["distance"]
        rows.append({"equipment": eq, "what": "Sep to Oct actual (suspect prices excluded)", **_describe(rpm),
                     "mean_relative_to_lane_rate": (rpm / rule.reference_rpm(a)).mean()})
        b = nov_dec.loc[nov_dec["equipment"] == eq]
        rpm = b["predicted_rate"] / b["distance"]
        rows.append({"equipment": eq, "what": "Nov to Dec predicted", **_describe(rpm),
                     "mean_relative_to_lane_rate": (rpm / rule.reference_rpm(b)).mean()})
    return pd.DataFrame(rows)


def _describe(s: pd.Series) -> dict:
    return {"loads": len(s), "mean": s.mean(), "median": s.median(), "p10": s.quantile(0.1), "p90": s.quantile(0.9)}


if __name__ == "__main__":
    main()
