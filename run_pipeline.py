"""From the raw data files to both prediction files, every result table and every figure.

    python run_pipeline.py

Steps:
 1. Measure the data problems (results/data_quality_*.csv).
 2. Run every configuration on the three tests (results/all_test_results.csv).
 3. Choose the configuration (results/selection.csv) and lay out each decision
    (results/decision_*.csv).
 4. Train the chosen configuration on all labelled loads and predict validation.csv and
    the December chart rows (validation_predictions.csv, data/december_chart_inputs.csv).
 5. Check the predictions against recent actual prices and draw the figures.
 6. Write results/RESULTS.md, a readable summary of all of the above.

Runtime is roughly 15 to 25 minutes on a laptop, almost all of it in step 2.
"""

from __future__ import annotations

import json
import platform
import sys
import time
from importlib.metadata import version

import numpy as np
import pandas as pd

from freight_rates import config, data_quality, figures
from freight_rates.cleaning import InputCleaner, SuspectPriceRule
from freight_rates.data import in_period, load_december_inputs, load_labelled, load_validation
from freight_rates.evaluation import held_out_cities, make_split, run_test
from freight_rates.experiments import (BASELINE_FEATURES, SPLITS, ExperimentRunner, candidate_grid, choose,
                                       decision_table, metrics_agree)
from freight_rates.features import FeatureSet
from freight_rates.final import december_market_fill, fit_final, predict_december, predict_validation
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
        (RESULTS / "run_log.txt").write_text("\n".join(self.lines) + "\n", encoding="utf-8")


def save(frame: pd.DataFrame, name: str, round_to=4):
    frame.round(round_to).to_csv(RESULTS / name, index=False, lineterminator="\n")


def main():
    started = time.time()
    RESULTS.mkdir(exist_ok=True)
    config.FIGURES_DIR.mkdir(exist_ok=True)
    log = Log()
    log("Command: python run_pipeline.py")
    environment = {
        "python": sys.version.split()[0], "platform": platform.platform(),
        **{pkg: version(pkg) for pkg in ("numpy", "pandas", "scikit-learn", "matplotlib")},
        "seed": config.SEED,
    }
    (RESULTS / "environment.json").write_text(json.dumps(environment, indent=2))
    log(f"Environment: {environment}")

    labelled, validation, december = load_labelled(), load_validation(), load_december_inputs()
    log(f"Loaded {len(labelled):,} labelled, {len(validation):,} validation, {len(december)} December rows")

    # ------------------------------------------------------------------ 1. data quality
    # Fitted on all labelled rows: these describe the data and define, once, which
    # test rows count as suspect when reporting metrics without them.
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
    log(f"Suspect prices in labelled data: {int(ref_rule.flag(labelled_clean).sum())}")

    cities = held_out_cities(labelled)
    split_rows = []
    for split in SPLITS:
        train, test = make_split(labelled, split)
        split_rows.append({"test": split, "train_period": " to ".join(config.SPLITS[split]["train"]),
                           "test_period": " to ".join(config.SPLITS[split]["test"]),
                           "train_rows": len(train), "test_rows": len(test),
                           "held_out_cities": ", ".join(cities) if split == "unseen_city" else ""})
    save(pd.DataFrame(split_rows), "tests_design.csv")
    log(f"Unseen-city test holds out (seed {config.SEED}): {', '.join(cities)}")

    # ------------------------------------------------------------------ 2. all tests
    grid = candidate_grid()
    if "--quick" in sys.argv:  # smoke run for development: a handful of configurations
        grid = [c for c in grid if c.treatment == "drop" and not c.features.quote_signal
                and c.model in ("baseline", "linear", "gbm")]
    runner = ExperimentRunner(labelled, ref_cleaner, ref_rule, log)
    for split in SPLITS:
        log(f"Running {len(grid)} configurations on the {split} test")
        runner.run(grid, split)
    save(runner.all_scores(), "all_test_results.csv")

    # ------------------------------------------------------------------ 3. decisions
    chosen, selection = choose(runner, grid)
    save(selection, "selection.csv")
    log(f"Chosen configuration: {chosen.name}")

    # The same rule restricted to configurations with a time trend, as D4 framed the
    # comparison; reported so the effect of that framing is visible.
    trend_only = [c for c in grid if c.model == "baseline" or c.features.trend]
    trend_choice, trend_selection = choose(runner, trend_only)
    save(trend_selection, "selection_with_trend_required.csv")
    log(f"Choice if every configuration must carry the time trend: {trend_choice.name}")

    baseline_treatment = "drop" if chosen.treatment == "robust" else chosen.treatment
    d6 = decision_table(runner, {
        "baseline": Candidate("baseline", baseline_treatment, BASELINE_FEATURES),
        **{m: Candidate(m, chosen.treatment, chosen.features) for m in ("linear", "gbm", "linear_gbm")},
    }, chosen if chosen.model != "baseline" else Candidate("baseline", baseline_treatment, BASELINE_FEATURES), "model")
    treatments = ("keep", "drop") if chosen.model == "baseline" else ("keep", "drop", "robust")
    d3 = decision_table(runner, {t: Candidate(chosen.model, t, chosen.features) for t in treatments}, chosen,
                        "suspect_price_treatment")
    feature_model = chosen if chosen.model != "baseline" else Candidate("linear", "drop", BASELINE_FEATURES)
    d4 = decision_table(runner, {
        fs.name: Candidate(feature_model.model, feature_model.treatment, fs)
        for fs in sorted({FeatureSet(mi, qs, t) for t in (True, False) for mi in (False, True) for qs in (False, True)},
                         key=lambda f: (not f.trend, f.market_index, f.quote_signal))
    }, chosen if chosen.model != "baseline" else feature_model, "features")
    for name, table in (("D6_models", d6), ("D3_suspect_prices", d3), ("D4_market_inputs", d4)):
        save(table, f"decision_{name}.csv")
        log(f"{name}: MAE, MAPE and RMSE agree on the main test: {metrics_agree(table)}")

    # Distance rule: the rule used against the simpler straight-line rule.
    dist_rows = []
    for rule in ("lane", "straight_ratio"):
        for split in ("main", "stability"):
            res = run_test(chosen, labelled, split, ref_cleaner, ref_rule, distance_rule=rule)
            dist_rows.append({"distance_rule": rule, **res.scores})
    save(pd.DataFrame(dist_rows), "decision_distance_rule.csv")

    # Error by test month, chosen configuration against the baseline and the trend choice.
    month_rows = []
    compare = {"chosen": chosen, "baseline": Candidate("baseline", baseline_treatment, BASELINE_FEATURES),
               "trend required": trend_choice}
    for split in ("main", "stability"):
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
    month_table = pd.DataFrame(month_rows)
    save(month_table, "error_by_test_month.csv")

    # ------------------------------------------------------------------ 4. final model
    log("Training the chosen configuration on all labelled loads (Jan to Oct 2025)")
    final = fit_final(chosen, labelled)
    predictions = predict_validation(final, validation)
    predictions.to_csv(config.PREDICTIONS_CSV, index=False, lineterminator="\n")
    fill = december_market_fill(december, validation)
    december_out = predict_december(final, december, fill)
    december_out.to_csv(config.DECEMBER_CSV, index=False, lineterminator="\n")
    coords = final.cleaner_.city_coords_.loc[["Lexington", "Fort Wayne"]].reset_index()
    december_record = december_out.copy()
    december_record["market_index_filled"] = fill["market_index"].to_numpy()
    december_record["market_index_from_loads"] = fill["market_index_loads"].to_numpy()
    december_record["quote_signal_filled"] = fill["quote_signal"].to_numpy()
    december_record["quote_signal_from_loads"] = fill["quote_signal_loads"].to_numpy()
    december_record["inputs_used_by_model"] = _inputs_used(chosen)
    save(december_record, "december_predictions_and_fills.csv")
    save(coords, "december_coordinates_used.csv")
    log(f"Wrote {config.PREDICTIONS_CSV.name} ({len(predictions):,} rows) and {config.DECEMBER_CSV.name}")

    # Same steps for the configuration D4's framing would give, kept out of the
    # submission files so the two can be compared.
    alt = fit_final(trend_choice, labelled)
    alt_dir = RESULTS / "alternative_trend_required"
    alt_dir.mkdir(exist_ok=True)
    alt_pred = predict_validation(alt, validation)
    alt_pred.to_csv(alt_dir / "validation_predictions.csv", index=False, lineterminator="\n")
    alt_dec = predict_december(alt, december, fill)
    alt_dec.to_csv(alt_dir / "december_chart_inputs.csv", index=False, lineterminator="\n")

    # ------------------------------------------------------------------ 5. checks and figures
    sep_oct = labelled_clean[in_period(labelled_clean, ("2025-09-01", "2025-10-31"))]
    sep_oct = sep_oct[~ref_rule.flag(sep_oct)]
    nov_dec = validation_clean.assign(predicted_rate=predictions["predicted_rate"].to_numpy())
    nov_dec_alt = validation_clean.assign(predicted_rate=alt_pred["predicted_rate"].to_numpy())
    save(_rpm_check(sep_oct, {"chosen": nov_dec, "trend required": nov_dec_alt}, ref_rule),
         "check_rate_per_mile_by_equipment.csv")

    main_test = runner.get("main", chosen).test
    figures.predicted_vs_actual(main_test, f"Main test (Sep to Oct 2025): {chosen.name}")
    figures.error_by_week({label: runner.get(split, cand).test
                           for split in ("stability", "main") for label, cand in
                           ((f"chosen, {split} test", chosen), (f"baseline, {split} test", compare["baseline"]),
                            (f"trend required, {split} test", trend_choice))})
    figures.error_by_month(month_table)
    figures.suspect_prices(ref_rule.ratio(labelled_clean))
    figures.distance_check(labelled_clean)
    figures.weight_problems(labelled)
    figures.market_and_price(monthly)
    figures.quote_signal_by_month(monthly)
    figures.rate_per_mile_check(sep_oct, nov_dec)
    figures.december_chart(december_out, fill)

    # ------------------------------------------------------------------ 6. summary
    chosen_record = {
        "model": chosen.model, "suspect_price_treatment": chosen.treatment,
        "time_trend": chosen.features.trend, "market_index": chosen.features.market_index,
        "quote_signal": chosen.features.quote_signal, "name": chosen.name,
        "inputs": _inputs_used(chosen),
        "trained_on_rows": final.n_fit_rows_, "rows_used_after_treatment": final.n_model_rows_,
        "suspect_rows_in_training": final.n_suspect_in_fit_,
        "choice_if_trend_required": trend_choice.name,
    }
    (RESULTS / "chosen_configuration.json").write_text(json.dumps(chosen_record, indent=2))
    write_results_markdown(
        RESULTS / "RESULTS.md", runner=runner, chosen=chosen, trend_choice=trend_choice, selection=selection,
        decisions={"D6": d6, "D3": d3, "D4": d4}, month_table=month_table, chosen_record=chosen_record,
        december=december_record, coords=coords, environment=environment, cities=cities,
        predictions=predictions, alt_predictions=alt_pred, alt_december=alt_dec,
    )
    log(f"Finished in {time.time() - started:.0f} s")
    log.save()


def _inputs_used(c: Candidate) -> str:
    base = ("log distance, equipment, weight, weight missing flag, weight capped flag, "
            "pickup and delivery coordinates, day of week")
    if c.model in ("linear", "linear_gbm"):
        base += ", pickup city, delivery city (linear part)"
    extra = [n for n, used in (("time trend", c.features.trend), ("market_index", c.features.market_index),
                               ("quote_signal", c.features.quote_signal)) if used]
    if c.model == "baseline":
        return "lane (pickup, delivery, equipment) median rate per mile, distance"
    return base + (", " + ", ".join(extra) if extra else "")


def _rpm_check(sep_oct, predicted: dict, rule) -> pd.DataFrame:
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
        for label, f in predicted.items():
            b = f.loc[f["equipment"] == eq]
            rpm = b["predicted_rate"] / b["distance"]
            rows.append({"equipment": eq, "what": f"Nov to Dec predicted ({label})", **_describe(rpm),
                         "mean_relative_to_lane_rate": (rpm / rule.reference_rpm(b)).mean()})
    return pd.DataFrame(rows)


def _describe(s: pd.Series) -> dict:
    return {"loads": len(s), "mean": s.mean(), "median": s.median(), "p10": s.quantile(0.1), "p90": s.quantile(0.9)}


if __name__ == "__main__":
    main()
