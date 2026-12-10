"""Runs every configuration on every test and chooses one from the numbers.

A configuration is a model, a treatment of suspect prices and a set of optional
inputs. The choice rule:

1. **Lowest average MAE.** For each configuration, average its MAE on all test rows
   over the three forward tests (Jan-Apr to May-Jun, Jan-Jun to Jul-Aug, Jan-Aug to
   Sep-Oct), with equal weight. The lowest average leads.
2. **Close means simpler.** Two configurations are close when the 95% paired
   day-block bootstrap interval of the difference in their average MAE contains
   zero (evaluation.paired_day_bootstrap_average). The contenders are the leader
   and every configuration close to it. A contender that another contender beats
   (interval of the difference entirely above zero) is out: "close" is not
   transitive, and the rule never keeps a configuration when a contender is
   measurably better. Among the remaining contenders the simplest wins: first by
   model (baseline, linear, gbm, linear_gbm), then by number of optional inputs,
   then by treatment (keep, drop, robust); ties in simplicity go to the lower
   average MAE.

MAE decides when the three metrics disagree; every table also shows MAPE and RMSE,
on all test rows and on rows without suspect prices, and which option each metric
would pick. The unseen-city test is reported for every configuration but never used
to choose.

The configurations run in two stages, to keep the grid to what the decision needs:

* Stage 1 (``candidate_grid``): 4 models x 3 treatments x every combination of time
  trend, market_index and quote_signal (74 configurations; the baseline uses none of
  the inputs and runs with drop and keep only).
* Stage 2 (``new_input_grid``): the three newer inputs (market_index daily deviation,
  early-year marker, quarter-end marker) in every combination, added to the inputs
  of two starting points: the stage 1 choice, and the configuration chosen before
  the third forward test existed (PREVIOUS_CHOICE). Each is run for the three learned
  models with that starting point's treatment (51 configurations per starting point;
  the two lists are merged if they coincide).
"""

from __future__ import annotations

import time
from dataclasses import replace

import numpy as np
import pandas as pd

from . import config
from .evaluation import paired_day_bootstrap_average, run_test
from .features import FeatureSet
from .models import TREATMENTS, Candidate

TREATMENT_SIMPLICITY = ["keep", "drop", "robust"]
METRICS = ["MAE", "MAPE_pct", "RMSE"]
ALL_TESTS = config.FORWARD_TESTS + ["unseen_city"]

BASE_FEATURE_SETS = [FeatureSet(mi, qs, trend) for trend in (True, False) for mi in (False, True) for qs in (False, True)]
# The baseline uses no optional input; it is listed under the empty feature set.
BASELINE_FEATURES = FeatureSet(False, False, trend=False)
LEARNED_MODELS = ("linear", "gbm", "linear_gbm")


def candidate_grid() -> list[Candidate]:
    # The baseline is a median, already robust to outliers, so "robust" would equal "keep".
    grid = [Candidate("baseline", t, BASELINE_FEATURES) for t in ("keep", "drop")]
    for model in LEARNED_MODELS:
        for treatment in TREATMENTS:
            for fs in BASE_FEATURE_SETS:
                grid.append(Candidate(model, treatment, fs))
    return grid


def new_input_options(base: FeatureSet) -> list[FeatureSet]:
    """``base`` plus every combination of the three newer inputs (base itself excluded)."""
    base = base.without_newer_inputs()
    sets = []
    for deviation in ("", "trailing", "centred"):
        for early in ("", "jan_feb", "ramp"):
            for quarter in (False, True):
                if deviation or early or quarter:
                    sets.append(replace(base, market_deviation=deviation, early_year=early, quarter_end=quarter))
    return sets


# The choice of the earlier rule (stability test vetoes, Sep-Oct test ranks), before
# the May-Jun test was added. Kept as a starting point for the newer inputs.
PREVIOUS_CHOICE = Candidate("linear_gbm", "drop", FeatureSet(False, False, trend=False))


def new_input_grid(starting_points: list[Candidate]) -> list[Candidate]:
    grid = []
    for start in starting_points:
        treatment = start.treatment if start.model != "baseline" else "drop"
        for m in LEARNED_MODELS:
            for fs in new_input_options(start.features):
                cand = Candidate(m, treatment, fs)
                if cand not in grid:
                    grid.append(cand)
    return grid


def simplicity(c: Candidate):
    return (config.MODEL_SIMPLICITY.index(c.model), c.features.n_inputs, TREATMENT_SIMPLICITY.index(c.treatment))


class ExperimentRunner:
    """Runs candidates on tests and keeps every result for tables and figures."""

    def __init__(self, labelled, reference_cleaner, reference_rule, log=print):
        self.labelled = labelled
        self.reference_cleaner = reference_cleaner
        self.reference_rule = reference_rule
        self.results = {}  # (split, candidate) -> TestResult
        self.log = log

    def run(self, candidates, split):
        for cand in candidates:
            if (split, cand) in self.results:
                continue
            start = time.perf_counter()
            res = run_test(cand, self.labelled, split, self.reference_cleaner, self.reference_rule)
            res.scores["seconds"] = round(time.perf_counter() - start, 1)
            res.scores["configuration"] = cand.name
            self.results[(split, cand)] = res
            self.log(f"  [{split:11s}] {cand.name:75s} MAE {res.scores['MAE_all']:8.2f}  "
                     f"(without suspect prices {res.scores['MAE_clean']:7.2f})")
        return [self.results[(split, c)] for c in candidates]

    def get(self, split, cand):
        """The result of one configuration on one test, running it first if needed."""
        return self.run([cand], split)[0]

    def all_scores(self) -> pd.DataFrame:
        return pd.DataFrame([r.scores for r in self.results.values()])

    def average(self, cand, metric="MAE", part="all") -> float:
        return float(np.mean([self.get(s, cand).scores[f"{metric}_{part}"] for s in config.FORWARD_TESTS]))

    def bootstrap(self, a: Candidate, b: Candidate) -> dict:
        """Average-MAE difference a minus b over the forward tests, with its interval."""
        return paired_day_bootstrap_average([(self.get(s, a).test, self.get(s, b).test) for s in config.FORWARD_TESTS])


def choose(runner: ExperimentRunner, candidates: list[Candidate]) -> tuple[Candidate, pd.DataFrame]:
    """Apply the rule in the module docstring. Returns the choice and the evidence."""
    leader = min(candidates, key=lambda c: runner.average(c))
    rows = []
    for c in candidates:
        b = runner.bootstrap(c, leader) if c != leader else {"mae_diff": 0.0, "ci_low": 0.0, "ci_high": 0.0, "close": True}
        row = {"candidate": c, "model": c.model, "treatment": c.treatment, "features": c.features.name}
        for s in config.FORWARD_TESTS:
            row[f"{s}_MAE"] = runner.get(s, c).scores["MAE_all"]
        row["average_MAE"] = runner.average(c)
        row["average_MAE_clean"] = runner.average(c, part="clean")
        row["unseen_city_MAE"] = runner.get("unseen_city", c).scores["MAE_all"]
        row.update(diff_vs_leader=b["mae_diff"], ci_low=b["ci_low"], ci_high=b["ci_high"], close_to_leader=b["close"])
        rows.append(row)
    table = pd.DataFrame(rows)
    close = list(table.loc[table["close_to_leader"], "candidate"])
    beaten_by = {c: [other for other in close if other != c and runner.bootstrap(c, other)["ci_low"] > 0]
                 for c in close}
    remaining = [c for c in close if not beaten_by[c]]
    chosen = min(remaining, key=lambda c: (simplicity(c), runner.average(c)))
    table["beaten_by_a_contender"] = table["candidate"].map(
        lambda c: "; ".join(o.name for o in beaten_by.get(c, [])))
    table["leader"] = table["candidate"] == leader
    table["chosen"] = table["candidate"] == chosen
    table = table.sort_values("average_MAE")
    return chosen, table.drop(columns="candidate")


def decision_table(runner: ExperimentRunner, options: dict[str, Candidate], chosen: Candidate,
                   option_name: str) -> pd.DataFrame:
    """One row per option of a decision, other choices held at the chosen configuration.

    Columns: every metric on all rows and without suspect prices, for each test and
    averaged over the forward tests; the bootstrap comparison of the average MAE with
    the chosen option; which option each metric's average would pick.
    """
    rows = []
    for label, cand in options.items():
        row = {option_name: label, "configuration": cand.name, "chosen": cand == chosen}
        for m in METRICS:
            for part in ("all", "clean"):
                row[f"average_{m}_{part}"] = runner.average(cand, m, part)
        for split in ALL_TESTS:
            s = runner.get(split, cand).scores
            for m in METRICS:
                for part in ("all", "clean"):
                    row[f"{split}_{m}_{part}"] = s[f"{m}_{part}"]
        b = runner.bootstrap(cand, chosen) if cand != chosen else {"mae_diff": 0.0, "ci_low": 0.0, "ci_high": 0.0, "close": True}
        row.update(average_MAE_diff_vs_chosen=b["mae_diff"], ci_low=b["ci_low"], ci_high=b["ci_high"],
                   close_to_chosen=b["close"])
        rows.append(row)
    table = pd.DataFrame(rows)
    for m in METRICS:
        table[f"lowest_average_{m}"] = table[f"average_{m}_all"] == table[f"average_{m}_all"].min()
    return table


def metrics_agree(table: pd.DataFrame) -> bool:
    """True when the average MAE, MAPE and RMSE on all test rows pick the same option."""
    winners = {tuple(table.index[table[f"lowest_average_{m}"]]) for m in METRICS}
    return len(winners) == 1
