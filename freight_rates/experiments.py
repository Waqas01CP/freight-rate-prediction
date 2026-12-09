"""Runs every comparison (D1 to D6) and chooses the configuration from the numbers.

A configuration is a model, a treatment of suspect prices and a set of optional
inputs (time trend, market_index, quote_signal). All of them are run on the three
tests. The choice uses the two time-based tests:

1. The stability test (train Jan to Jun, test Jul to Aug) vetoes. A configuration
   is eligible only if its MAE there is not clearly worse than the best
   configuration's: the 95% paired day-block bootstrap interval of the difference
   must reach zero or below. This is what the stability check is for: a winner that
   collapses on another period was lucky.
2. The main test (train Jan to Aug, test Sep to Oct) ranks. Among eligible
   configurations, the lowest MAE on all test rows leads.
3. Close means simpler. Every eligible configuration whose main-test MAE is close to
   the leader's (bootstrap interval of the difference contains zero) competes, and
   the simplest wins: first by model (baseline, linear, gbm, linear_gbm), then by
   number of optional inputs, then by treatment (keep, drop, robust).

MAE decides because D2 says so when the three metrics disagree; every table also
shows MAPE and RMSE, on all test rows and on rows without suspect prices, and
records which option each metric would pick. The unseen-city test is reported for
every configuration but not used to choose: it checks how the choice handles cities
it has never seen.
"""

from __future__ import annotations

import time

import pandas as pd

from . import config
from .evaluation import paired_day_bootstrap, run_test
from .features import FeatureSet
from .models import TREATMENTS, Candidate

TREATMENT_SIMPLICITY = ["keep", "drop", "robust"]
METRICS = ["MAE", "MAPE_pct", "RMSE"]
SPLITS = ["main", "stability", "unseen_city"]

ALL_FEATURE_SETS = [FeatureSet(mi, qs, trend) for trend in (True, False) for mi in (False, True) for qs in (False, True)]
# The baseline uses no optional input; it is listed under the empty feature set.
BASELINE_FEATURES = FeatureSet(False, False, trend=False)


def candidate_grid() -> list[Candidate]:
    # The baseline is a median, already robust to outliers, so "robust" would equal "keep".
    grid = [Candidate("baseline", t, BASELINE_FEATURES) for t in ("keep", "drop")]
    for model in ("linear", "gbm", "linear_gbm"):
        for treatment in TREATMENTS:
            for fs in ALL_FEATURE_SETS:
                grid.append(Candidate(model, treatment, fs))
    return grid


def simplicity(c: Candidate):
    n_inputs = int(c.features.trend) + int(c.features.market_index) + int(c.features.quote_signal)
    return (config.MODEL_SIMPLICITY.index(c.model), n_inputs, TREATMENT_SIMPLICITY.index(c.treatment))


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
            self.results[(split, cand)] = res
            self.log(f"  [{split:11s}] {cand.name:58s} MAE {res.scores['MAE_all']:8.2f}  "
                     f"(without suspect prices {res.scores['MAE_clean']:7.2f})")
        return [self.results[(split, c)] for c in candidates]

    def get(self, split, cand):
        """The result of one configuration on one test, running it first if needed."""
        return self.run([cand], split)[0]

    def all_scores(self) -> pd.DataFrame:
        return pd.DataFrame([r.scores for r in self.results.values()])


def choose(runner: ExperimentRunner, candidates: list[Candidate]) -> tuple[Candidate, pd.DataFrame]:
    """Apply the three-step rule in the module docstring. Returns the choice and the evidence."""
    stab = {c: runner.get("stability", c) for c in candidates}
    main = {c: runner.get("main", c) for c in candidates}
    best_stab = min(candidates, key=lambda c: stab[c].scores["MAE_all"])

    rows = []
    for c in candidates:
        b = paired_day_bootstrap(stab[c].test, stab[best_stab].test) if c != best_stab else None
        rows.append({
            "candidate": c, "model": c.model, "treatment": c.treatment, "features": c.features.name,
            "main_MAE": main[c].scores["MAE_all"], "stability_MAE": stab[c].scores["MAE_all"],
            "stability_diff_vs_best": 0.0 if b is None else b["mae_diff"],
            "stability_ci_low": 0.0 if b is None else b["ci_low"],
            "stability_ci_high": 0.0 if b is None else b["ci_high"],
            "eligible": True if b is None else b["ci_low"] <= 0,
        })
    table = pd.DataFrame(rows)
    eligible = table[table["eligible"]]
    leader = eligible.loc[eligible["main_MAE"].idxmin(), "candidate"]

    close, diffs = [], {}
    for c in eligible["candidate"]:
        b = paired_day_bootstrap(main[c].test, main[leader].test) if c != leader else \
            {"mae_diff": 0.0, "ci_low": 0.0, "ci_high": 0.0, "close": True}
        diffs[c] = b
        if b["close"]:
            close.append(c)
    chosen = min(close, key=simplicity)

    table["main_diff_vs_leader"] = table["candidate"].map(lambda c: diffs.get(c, {}).get("mae_diff"))
    table["main_ci_low"] = table["candidate"].map(lambda c: diffs.get(c, {}).get("ci_low"))
    table["main_ci_high"] = table["candidate"].map(lambda c: diffs.get(c, {}).get("ci_high"))
    table["close_to_leader"] = table["candidate"].isin(close)
    table["main_leader"] = table["candidate"] == leader
    table["chosen"] = table["candidate"] == chosen
    table = table.sort_values(["eligible", "main_MAE"], ascending=[False, True])
    return chosen, table.drop(columns="candidate")


def decision_table(runner: ExperimentRunner, options: dict[str, Candidate], chosen: Candidate,
                   option_name: str) -> pd.DataFrame:
    """One row per option of a decision, others held at the chosen configuration.

    Columns: every metric on all rows and without suspect prices for the three tests,
    the bootstrap comparison with the chosen option on the main test, and which option
    each metric would pick on the main test.
    """
    rows = []
    for label, cand in options.items():
        row = {option_name: label, "configuration": cand.name, "chosen": cand == chosen}
        for split in SPLITS:
            s = runner.get(split, cand).scores
            for m in METRICS:
                for part in ("all", "clean"):
                    row[f"{split}_{m}_{part}"] = s[f"{m}_{part}"]
        if cand != chosen:
            b = paired_day_bootstrap(runner.get("main", cand).test, runner.get("main", chosen).test)
            row.update(main_MAE_diff_vs_chosen=b["mae_diff"], main_ci_low=b["ci_low"], main_ci_high=b["ci_high"],
                       main_close_to_chosen=b["close"])
        else:
            row.update(main_MAE_diff_vs_chosen=0.0, main_ci_low=0.0, main_ci_high=0.0, main_close_to_chosen=True)
        rows.append(row)
    table = pd.DataFrame(rows)
    for split in ("main", "stability"):
        for m in METRICS:
            table[f"{split}_lowest_{m}"] = table[f"{split}_{m}_all"] == table[f"{split}_{m}_all"].min()
    return table


def metrics_agree(table: pd.DataFrame, split: str = "main") -> bool:
    """True when MAE, MAPE and RMSE on all test rows pick the same option."""
    winners = {tuple(table.index[table[f"{split}_lowest_{m}"]]) for m in METRICS}
    return len(winners) == 1
