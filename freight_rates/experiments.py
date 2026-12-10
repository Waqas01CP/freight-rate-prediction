"""Runs every configuration on every test and chooses one from the numbers.

A configuration is a model, a treatment of suspect prices and a set of optional
inputs (plus training options such as recency weighting). The rule:

1. **Pool.** Every configuration that was run. Raw quote_signal is run as evidence
   but is not eligible: its daily level rises with the price in the last month of
   every labelled quarter and is flat in Nov-Dec, so a gain measured through it may
   not carry over (README, "Two exceptions"). Its within-day part is eligible.
2. **Lowest average MAE.** For each eligible configuration, average its MAE on all
   test rows over the three forward tests (Jan-Apr to May-Jun, Jan-Jun to Jul-Aug,
   Jan-Aug to Sep-Oct), with equal weight. The lowest average leads.
3. **Close means simpler.** Two configurations are close when the 95% paired
   day-block bootstrap interval of the difference in their average MAE contains
   zero (evaluation.paired_day_bootstrap_average). The contenders are the leader and
   every eligible configuration close to it. A contender that another contender
   beats (interval of the difference entirely above zero) is out: "close" is not
   transitive. The simplest remaining contender wins: first by model (baseline,
   linear, gbm, linear_gbm), then by number of optional inputs, then by treatment
   (keep, drop, robust); ties go to the lower average MAE.
4. **Each input earns its place** (``earn_its_place``). Remove each optional input of
   the winner in turn, the others held, and compare the averages with the same
   bootstrap. If removing an input does not measurably worsen the average (interval
   contains zero), drop the one whose removal costs least and repeat, until removing
   any remaining input measurably worsens the average.
5. **Averaging.** The average of the contenders' predictions is treated as one more
   configuration, more complex than any single one: it replaces the result of step 4
   only if it measurably beats it.
6. **Blend** (freight_rates/blend.py): the result of steps 1 to 5 is blended with
   the result of the same rule with market_index's level also excluded, at a weight
   fixed by a criterion stated in advance.

MAE decides when the three metrics disagree; every table also shows MAPE and RMSE,
on all test rows and on rows without suspect prices. The unseen-city test is
reported for every configuration but never used to choose.

Stages (to keep the grid to what the decisions need):

* Stage 1 (``candidate_grid``): 4 models x drop or keep x every combination of time
  trend, market_index and raw quote_signal. The robust-loss treatment, which lost in
  every earlier comparison and is slow, is run only in the decision table.
* Stage 2 (``date_market_grid``): gbm and linear_gbm, no trend, with every
  combination of quote_signal (none, raw, within-day), market_index (none, as given,
  as given plus its trailing daily deviation), early-year marker (none, Jan-Feb,
  ramp) and quarter-end marker.
* Stage 3 (``broader_grid``): lane and city history and recency weighting, added to
  the first choice's inputs for gbm and linear_gbm.
* Stage 4: configurations run by the decision tables and by step 4. Every
  configuration run joins the pool, and the choice is repeated until nothing new runs.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from . import config
from .evaluation import paired_day_bootstrap_average, run_test, score_predictions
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
        for treatment in ("drop", "keep"):
            for fs in BASE_FEATURE_SETS:
                grid.append(Candidate(model, treatment, fs))
    return grid


def eligible(c) -> bool:
    """Raw quote_signal is evidence only (rule step 1)."""
    return not c.features.quote_signal


def date_market_grid(treatment: str) -> list[Candidate]:
    grid = []
    for model in ("gbm", "linear_gbm"):
        for quote in ("", "raw", "within_day"):
            for market in ("", "index", "index+deviation"):
                for early in ("", "jan_feb", "ramp"):
                    for quarter in (False, True):
                        fs = FeatureSet(market_index=bool(market), quote_signal=quote == "raw", trend=False,
                                        market_deviation="trailing" if market == "index+deviation" else "",
                                        early_year=early, quarter_end=quarter,
                                        quote_within_day=quote == "within_day")
                        grid.append(Candidate(model, treatment, fs))
    return grid


def broader_grid(start: Candidate) -> list[Candidate]:
    """Lane and city history, and mild recency weighting, on the first choice's inputs."""
    grid = []
    for model in ("gbm", "linear_gbm"):
        for history, recency in ((True, 0), (False, 180), (False, 365), (True, 180)):
            fs = replace(start.features, history=history, recency=recency)
            grid.append(Candidate(model, start.treatment, fs))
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


def simplicity(c) -> tuple:
    if isinstance(c, Blend):
        return (len(config.MODEL_SIMPLICITY) + 1, 0, 0)
    if isinstance(c, Ensemble):
        return (len(config.MODEL_SIMPLICITY), len(c.members), 0)
    return (config.MODEL_SIMPLICITY.index(c.model), c.features.n_inputs, TREATMENT_SIMPLICITY.index(c.treatment))


@dataclass(frozen=True)
class _EnsembleFeatures:
    name: str
    quote_signal: bool = False


@dataclass(frozen=True)
class Ensemble:
    """The average of several configurations' predictions, treated as one configuration."""

    members: tuple

    model = "ensemble"
    treatment = "as members"

    @property
    def features(self):
        return _EnsembleFeatures("average of: " + "; ".join(m.name for m in self.members))

    @property
    def name(self) -> str:
        return f"ensemble | {len(self.members)} members | " + "; ".join(m.name for m in self.members)


@dataclass(frozen=True)
class Blend:
    """weight x index member + (1 - weight) x no-index member, each a configuration or an
    Ensemble. The final model is one (see freight_rates/blend.py)."""

    no_index: object
    index: object
    weight: float

    model = "blend"
    treatment = "as members"

    @property
    def features(self):
        return _EnsembleFeatures(f"{self.weight:g} x index member + {1 - self.weight:g} x no-index member")

    @property
    def name(self) -> str:
        return (f"blend | weight {self.weight:g} on index member | index: {self.index.name} || "
                f"no-index: {self.no_index.name}")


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
            if isinstance(cand, Blend):
                a, b = self.get(split, cand.no_index), self.get(split, cand.index)
                predicted = (cand.weight * b.test["predicted"].to_numpy()
                             + (1 - cand.weight) * a.test["predicted"].to_numpy())
                base = a.test.drop(columns=["predicted", "suspect"])
                res = score_predictions(cand, split, base, predicted, self.reference_cleaner, self.reference_rule)
            elif isinstance(cand, Ensemble):
                members = self.run(list(cand.members), split)
                predicted = np.mean([m.test["predicted"].to_numpy() for m in members], axis=0)
                base = members[0].test.drop(columns=["predicted", "suspect"])
                res = score_predictions(cand, split, base, predicted, self.reference_cleaner, self.reference_rule)
            else:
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

    def bootstrap_one(self, split, a, b) -> dict:
        """MAE difference a minus b on one test, with its paired day-block interval."""
        return paired_day_bootstrap_average([(self.get(split, a).test, self.get(split, b).test)])

    def bootstrap(self, a: Candidate, b: Candidate) -> dict:
        """Average-MAE difference a minus b over the forward tests, with its interval."""
        return paired_day_bootstrap_average([(self.get(s, a).test, self.get(s, b).test) for s in config.FORWARD_TESTS])


def choose(runner: ExperimentRunner, candidates: list, is_eligible=eligible):
    """Rule steps 1 to 3. Returns (choice, evidence table, unbeaten contenders).

    Ineligible configurations stay in the table, marked, but cannot lead or contend.
    """
    pool = [c for c in candidates if is_eligible(c)]
    leader = min(pool, key=lambda c: runner.average(c))
    rows = []
    for c in candidates:
        b = runner.bootstrap(c, leader) if c != leader else {"mae_diff": 0.0, "ci_low": 0.0, "ci_high": 0.0, "close": True}
        row = {"candidate": c, "model": c.model, "treatment": c.treatment, "features": c.features.name,
               "eligible": is_eligible(c)}
        for s in config.FORWARD_TESTS:
            row[f"{s}_MAE"] = runner.get(s, c).scores["MAE_all"]
        row["average_MAE"] = runner.average(c)
        row["average_MAE_clean"] = runner.average(c, part="clean")
        row["unseen_city_MAE"] = runner.get("unseen_city", c).scores["MAE_all"]
        row.update(diff_vs_leader=b["mae_diff"], ci_low=b["ci_low"], ci_high=b["ci_high"], close_to_leader=b["close"])
        rows.append(row)
    table = pd.DataFrame(rows)
    table["close_to_leader"] &= table["eligible"]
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
    return chosen, table.drop(columns="candidate"), remaining


def earn_its_place(runner: ExperimentRunner, start: Candidate) -> tuple[Candidate, pd.DataFrame]:
    """Rule step 4: backward elimination of optional inputs, one at a time."""
    current, rows, step = start, [], 0
    while current.features.present():
        step += 1
        trials = []
        for option in current.features.present():
            reduced = Candidate(current.model, current.treatment, current.features.without(option))
            b = runner.bootstrap(reduced, current)
            trials.append((option, reduced, b))
            rows.append({"step": step, "from": current.name, "remove": option,
                         "average_MAE_with": runner.average(current), "average_MAE_without": runner.average(reduced),
                         "cost_of_removing": b["mae_diff"], "ci_low": b["ci_low"], "ci_high": b["ci_high"],
                         "measurably_useful": b["ci_low"] > 0, "dropped": False})
        removable = [t for t in trials if t[2]["ci_low"] <= 0]
        if not removable:
            break
        option, reduced, _ = min(removable, key=lambda t: t[2]["mae_diff"])
        for r in rows:
            if r["step"] == step and r["remove"] == option:
                r["dropped"] = True
        current = reduced
    return current, pd.DataFrame(rows)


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


def leave_one_test_out(runner: ExperimentRunner, pool: list, is_eligible=eligible) -> pd.DataFrame:
    """How well choosing on two forward tests transfers to the third (the winner's curse).

    For each forward test held out: pick the eligible configuration with the lowest
    average MAE on the other two (lowest average only; the close-means-simpler step is
    left out to keep this simple), then report its MAE on the held-out test, its rank
    there among all eligible configurations, the best MAE there, and how much better
    it looked on the tests it was chosen on than the typical configuration.
    """
    configs = [c for c in pool if is_eligible(c)]
    mae = pd.DataFrame({s: [runner.get(s, c).scores["MAE_all"] for c in configs] for s in config.FORWARD_TESTS},
                       index=[c.name for c in configs])
    rows = []
    for held in config.FORWARD_TESTS:
        others = [s for s in config.FORWARD_TESTS if s != held]
        chosen_on = mae[others].mean(axis=1)
        pick = chosen_on.idxmin()
        held_mae = mae[held]
        rows.append({
            "held_out_test": held, "chosen_on": " + ".join(others), "configuration": pick,
            "average_on_choosing_tests": chosen_on[pick],
            "median_config_on_choosing_tests": chosen_on.median(),
            "MAE_on_held_out": held_mae[pick],
            "rank_on_held_out": int((held_mae < held_mae[pick]).sum()) + 1,
            "configurations": len(configs),
            "best_on_held_out": held_mae.min(),
            "median_config_on_held_out": held_mae.median(),
        })
    return pd.DataFrame(rows)
