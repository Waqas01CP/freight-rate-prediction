"""From the raw data files to both prediction files, every result table and every figure.

    python run_pipeline.py

Steps:
 1. Measure the data problems (results/data_quality_*.csv).
 2. Run every configuration on the four tests, in two stages (results/all_test_results.csv).
 3. Choose the configuration (results/selection.csv) and lay out each decision
    (results/decision_*.csv).
 4. Train the chosen configuration on all labelled loads and predict validation.csv and
    the December chart rows (validation_predictions.csv, data/december_chart_inputs.csv).
 5. Check the predictions against recent actual prices, split the error into its
    day-level and within-day parts, and draw the figures.
 6. Write results/RESULTS.md, a readable summary of all of the above.

Runtime is 30 to 50 minutes on a laptop (results/run_log.txt), almost all of it in step 2.
"""

from __future__ import annotations

import json
import platform
import sys
import time
from importlib.metadata import version

import pandas as pd

from freight_rates import config, data_quality, figures
from freight_rates.cleaning import InputCleaner, SuspectPriceRule
from freight_rates.data import in_period, load_december_inputs, load_labelled, load_validation
from freight_rates.evaluation import error_decomposition, held_out_cities, make_split, run_test
from freight_rates.experiments import (ALL_TESTS, BASE_FEATURE_SETS, BASELINE_FEATURES, ExperimentRunner,
                                       PREVIOUS_CHOICE, candidate_grid, choose, decision_table, metrics_agree,
                                       new_input_grid, new_input_options)
from freight_rates.features import quarter_end
from freight_rates.final import (december_market_fill, december_model_inputs, fit_final, predict_december,
                                 predict_validation, predict_without_quarter_end)
from freight_rates.models import Candidate
from freight_rates.report import write_results_markdown

RESULTS = config.RESULTS_DIR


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

    # ------------------------------------------------------------------ 1. data quality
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
    log(f"Suspect prices in labelled data: {int(ref_rule.flag(labelled_clean).sum())}")

    cities = held_out_cities(labelled)
    split_rows = []
    for split in ALL_TESTS:
        train, test = make_split(labelled, split)
        split_rows.append({"test": split, "description": config.TEST_LABELS[split],
                           "train_period": " to ".join(config.SPLITS[split]["train"]),
                           "test_period": " to ".join(config.SPLITS[split]["test"]),
                           "train_rows": len(train), "test_rows": len(test),
                           "used_to_choose": split in config.FORWARD_TESTS,
                           "held_out_cities": ", ".join(cities) if split == "unseen_city" else ""})
    save(pd.DataFrame(split_rows), "tests_design.csv")
    log(f"Unseen-city test holds out (seed {config.SEED}): {', '.join(cities)}")

    # ------------------------------------------------------------------ 2. all tests
    runner = ExperimentRunner(labelled, ref_cleaner, ref_rule, log)
    stage1 = candidate_grid()
    for split in ALL_TESTS:
        log(f"Stage 1: {len(stage1)} configurations on the {split} test")
        runner.run(stage1, split)
    stage1_choice, _ = choose(runner, stage1)
    log(f"Stage 1 choice: {stage1_choice.name}")

    stage2 = new_input_grid([stage1_choice, PREVIOUS_CHOICE])
    for split in ALL_TESTS:
        log(f"Stage 2: {len(stage2)} configurations with the newer inputs on the {split} test")
        runner.run(stage2, split)

    # ------------------------------------------------------------------ 3. decisions
    # The decision tables below may run a few configurations that are in neither
    # stage (other choices held at the chosen one). Every configuration that has
    # been run takes part in the choice, so the choice is repeated until it no longer
    # adds any.
    pool = stage1 + stage2
    while True:
        chosen, selection = choose(runner, pool)
        decisions = _decision_tables(runner, chosen, stage1_choice)
        extra = [c for (split, c) in runner.results if split == config.FORWARD_TESTS[0] and c not in pool]
        if not extra:
            break
        log(f"Adding {len(extra)} configurations run by the decision tables to the choice")
        pool += extra
    selection.insert(0, "stage", [1 if c in stage1 else 2 if c in stage2 else 3
                                  for c in _candidates(selection, pool)])
    save(selection, "selection.csv")
    log(f"Chosen configuration: {chosen.name}")

    # Context for the "time trend" evidence: the best configuration that carries one.
    trend_best, _ = choose(runner, [c for c in stage1 if c.features.trend])
    baseline = Candidate("baseline", "drop" if chosen.treatment == "robust" else chosen.treatment, BASELINE_FEATURES)
    for name, table in decisions.items():
        save(table, f"decision_{name}.csv")
        log(f"decision_{name}: average MAE, MAPE and RMSE agree: {metrics_agree(table)}")
    save(runner.all_scores(), "all_test_results.csv")

    # Distance rule: the rule used against the simpler straight-line rule.
    dist_rows = []
    for rule in ("lane", "straight_ratio"):
        for split in config.FORWARD_TESTS:
            res = run_test(chosen, labelled, split, ref_cleaner, ref_rule, distance_rule=rule)
            dist_rows.append({"distance_rule": rule, **res.scores})
    save(pd.DataFrame(dist_rows), "decision_distance_rule.csv")

    # Error by test month and where the error comes from.
    compare = {"chosen": chosen, "baseline": baseline, "best with a time trend": trend_best}
    month_rows, decomposition_rows = [], []
    for split in ALL_TESTS:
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
        for label, cand in (("chosen", chosen), ("previous choice", PREVIOUS_CHOICE), ("baseline", baseline)):
            decomposition_rows.append({"test": split, "model": label, "configuration": cand.name,
                                       **error_decomposition(runner.get(split, cand).test)})
    month_table = pd.DataFrame(month_rows)
    save(month_table, "error_by_test_month.csv")
    save(pd.DataFrame(decomposition_rows), "error_decomposition.csv")

    # ------------------------------------------------------------------ 4. final model
    log("Training the chosen configuration on all labelled loads (Jan to Oct 2025)")
    final = fit_final(chosen, labelled)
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
    if chosen.features.market_deviation:
        col = f"market_dev_{chosen.features.market_deviation}"
        december_record[col] = december_inputs[col].to_numpy()
    if chosen.features.quarter_end:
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
    december_record["inputs_used_by_model"] = _inputs_used(chosen)
    save(december_record, "december_predictions_and_fills.csv")
    save(coords, "december_coordinates_used.csv", round_to=5)
    log(f"Wrote {config.PREDICTIONS_CSV.name} ({len(predictions):,} rows) and {config.DECEMBER_CSV.name}")

    # ------------------------------------------------------------------ 5. checks and figures
    sep_oct = labelled_clean[in_period(labelled_clean, ("2025-09-01", "2025-10-31"))]
    sep_oct = sep_oct[~ref_rule.flag(sep_oct)]
    nov_dec = validation_clean.assign(predicted_rate=predictions["predicted_rate"].to_numpy())
    save(_rpm_check(sep_oct, nov_dec, ref_rule), "check_rate_per_mile_by_equipment.csv")

    latest = runner.get(config.LATEST_TEST, chosen).test
    figures.predicted_vs_actual(latest, f"{config.TEST_LABELS[config.LATEST_TEST]} test: {chosen.name}")
    figures.error_by_week({
        config.TEST_LABELS[split]: {label: runner.get(split, cand).test for label, cand in compare.items()}
        for split in config.FORWARD_TESTS
    })
    figures.error_by_month(month_table[month_table["test"].isin(config.FORWARD_TESTS)])
    figures.suspect_prices(ref_rule.ratio(labelled_clean))
    figures.distance_check(labelled_clean)
    figures.weight_problems(labelled)
    figures.market_and_price(monthly)
    figures.quote_signal_by_month(monthly)
    figures.rate_per_mile_check(sep_oct, nov_dec)
    figures.december_chart(december_out, december_record)

    # ------------------------------------------------------------------ 6. summary
    chosen_record = {
        "name": chosen.name, "model": chosen.model, "suspect_price_treatment": chosen.treatment,
        "time_trend": chosen.features.trend, "market_index": chosen.features.market_index,
        "quote_signal": chosen.features.quote_signal, "market_index_deviation": chosen.features.market_deviation or None,
        "early_year_marker": chosen.features.early_year or None, "quarter_end_marker": chosen.features.quarter_end,
        "inputs": _inputs_used(chosen), "stage_1_choice": stage1_choice.name,
        "trained_on_rows": final.n_fit_rows_, "rows_used_after_treatment": final.n_model_rows_,
        "suspect_rows_in_training": final.n_suspect_in_fit_,
        "configurations_compared": len(pool),
        "configurations_by_stage": {"stage_1": len(stage1), "stage_2": len(stage2),
                                    "added_by_decision_tables": len(pool) - len(stage1) - len(stage2)},
    }
    write_json("chosen_configuration.json", chosen_record)
    write_results_markdown(
        RESULTS / "RESULTS.md", runner=runner, chosen=chosen, stage1_choice=stage1_choice, compare=compare,
        selection=selection, decisions=decisions, month_table=month_table, chosen_record=chosen_record,
        december=december_record, coords=coords, environment=environment, cities=cities, predictions=predictions,
        n_stage1=len(stage1), n_stage2=len(stage2), n_extra=len(pool) - len(stage1) - len(stage2),
    )
    log(f"Finished in {time.time() - started:.0f} s")
    log.save()


def _decision_tables(runner, chosen, stage1_choice) -> dict:
    """One table per decision, other choices held at the chosen configuration."""
    baseline = Candidate("baseline", "drop" if chosen.treatment == "robust" else chosen.treatment, BASELINE_FEATURES)
    learned = chosen if chosen.model != "baseline" else Candidate("linear", "drop", BASELINE_FEATURES)
    core = learned.features.without_newer_inputs()
    return {
        "models": decision_table(runner, {
            "baseline": baseline,
            **{m: Candidate(m, chosen.treatment, chosen.features) for m in ("linear", "gbm", "linear_gbm")},
        }, chosen, "model"),
        "suspect_prices": decision_table(runner, {
            t: Candidate(learned.model, t, learned.features) for t in ("keep", "drop", "robust")
        }, chosen, "suspect_price_treatment"),
        "market_inputs_and_trend": decision_table(runner, {
            fs.name: Candidate(learned.model, learned.treatment, fs.with_newer_inputs_of(learned.features))
            for fs in sorted(BASE_FEATURE_SETS, key=lambda f: (not f.trend, f.market_index, f.quote_signal))
        }, chosen, "inputs"),
        "newer_inputs": decision_table(runner, {
            fs.name: Candidate(learned.model, learned.treatment, fs) for fs in [core] + new_input_options(core)
        }, chosen, "inputs"),
    }


def _candidates(selection, candidates):
    by_name = {c.name: c for c in candidates}
    return [by_name[f"{m} | {t} | {f}"] for m, t, f in zip(selection["model"], selection["treatment"], selection["features"])]


def _inputs_used(c: Candidate) -> str:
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
