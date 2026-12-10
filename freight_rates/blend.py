"""The final step: blending the rule's result with the rule's result without market_index.

Why this step exists. The choice rule (experiments.py) picks an average of models that
use market_index's level (the *index member*). market_index's level is the input whose
behaviour differs most in Nov-Dec (shift_check_*.csv), and on the tests whose index
level is closest to Nov-Dec's (Sep-Oct and Jan-Sep to Oct) the index member predicts
too low. The same rule with market_index's level excluded gives the *no-index member*,
which predicts slightly too high there. The final model is

    price = w x index member + (1 - w) x no-index member

How w was set, and what that means. This is a judgement, not a pre-registered rule.
The members' errors on Sep-Oct were known before the criterion below was written, and
one 50/50 blend of two single models had already been evaluated. The two deciding
tests (config.WEIGHT_DECIDING_TESTS: Sep-Oct and Jan-Sep to Oct) were chosen because
their market_index level (Sep-Oct mean 0.926) matches Nov-Dec's (0.927). The criterion,
written then and applied by ``choose_weight``:

    w = 0.5, unless another weight in (0, 0.25, 0.5, 0.75, 1) is measurably better than
    0.5 on both deciding tests. Measurably better: the 95% paired day-block bootstrap
    interval of MAE(weight) minus MAE(0.5) lies entirely below zero. If several weights
    qualify, the one with the lowest mean MAE on the deciding tests wins.

So the scores of the deciding tests are in-sample for w. The rule's own answer, without
this step, is the index member alone; the three-test average would prefer w near 0.7.
Both, and the cost of 0.25 against them, are reported (blend_by_weight*.csv,
blend_weight_curve.csv), together with what the weight changes in the final
predictions (check_weight_effect_on_predictions.csv).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import config
from .evaluation import paired_day_bootstrap, paired_day_bootstrap_average
from .experiments import Blend
from .final import EnsemblePipeline
from .models import RatePipeline

WEIGHTS = (0.0, 0.25, 0.5, 0.75, 1.0)
DEFAULT_WEIGHT = 0.5
CURVE_WEIGHTS = tuple(round(w, 2) for w in np.arange(0, 1.0001, 0.05))
REPORT_TESTS = config.FORWARD_TESTS + config.REPORT_ONLY_TESTS + ["unseen_city"]


def metrics(test: pd.DataFrame) -> dict:
    """MAE, MAPE, RMSE on all rows and without suspect prices; bias and shares within 2% and 5%.

    bias = 100 x mean log(predicted / actual) on rows without suspect prices.
    within x% = share of rows without suspect prices whose |predicted - actual| / actual <= x%.
    """
    actual, pred = test[config.TARGET].to_numpy(), test["predicted"].to_numpy()
    clean = ~test["suspect"].to_numpy()
    ape = np.abs(pred - actual) / actual
    out = {}
    for label, m in (("all", np.ones(len(test), bool)), ("clean", clean)):
        out[f"MAE_{label}"] = np.abs(pred[m] - actual[m]).mean()
        out[f"MAPE_pct_{label}"] = 100 * ape[m].mean()
        out[f"RMSE_{label}"] = np.sqrt(((pred[m] - actual[m]) ** 2).mean())
    out["MAPE_pct_suspect_rows"] = 100 * ape[~clean].mean() if (~clean).any() else np.nan
    out["bias_pct"] = 100 * np.log(pred[clean] / actual[clean]).mean()
    out["within_2pct"] = 100 * (ape[clean] <= 0.02).mean()
    out["within_5pct"] = 100 * (ape[clean] <= 0.05).mean()
    out["100_minus_MAPE_clean"] = 100 - out["MAPE_pct_clean"]
    return out


def choose_weight(runner, no_index, index) -> tuple[float, pd.DataFrame]:
    """The pre-stated criterion in the module docstring. Returns the weight and its evidence."""
    rows, qualifying = [], []
    for w in WEIGHTS:
        better_everywhere = w != DEFAULT_WEIGHT
        for split in config.WEIGHT_DECIDING_TESTS:
            this = runner.get(split, Blend(no_index, index, w))
            if w == DEFAULT_WEIGHT:
                b = {"mae_diff": 0.0, "ci_low": 0.0, "ci_high": 0.0}
            else:
                b = paired_day_bootstrap(this.test, runner.get(split, Blend(no_index, index, DEFAULT_WEIGHT)).test)
            better = b["ci_high"] < 0
            better_everywhere &= better
            rows.append({"weight_on_index": w, "test": split, "MAE_all": this.scores["MAE_all"],
                         "minus_weight_0.5": b["mae_diff"], "ci_low": b["ci_low"], "ci_high": b["ci_high"],
                         "measurably_better_than_0.5": better})
        if better_everywhere:
            qualifying.append(w)
    table = pd.DataFrame(rows)
    if not qualifying:
        chosen = DEFAULT_WEIGHT
    else:
        mean_mae = table.groupby("weight_on_index")["MAE_all"].mean()
        chosen = min(qualifying, key=lambda w: mean_mae[w])
    table["chosen"] = table["weight_on_index"] == chosen
    return chosen, table


def blend_by_weight(runner, no_index, index, tests=REPORT_TESTS) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Every metric for each weight in WEIGHTS, per test and averaged over the forward tests,
    with paired day-block bootstrap intervals against each member."""
    rows, averages = [], []
    for w in WEIGHTS:
        blend = Blend(no_index, index, w)
        for split in tests:
            t = runner.get(split, blend).test
            a, b = runner.get(split, no_index).test, runner.get(split, index).test
            vs_no, vs_idx = paired_day_bootstrap(t, a), paired_day_bootstrap(t, b)
            rows.append({"weight_on_index": w, "test": split, **metrics(t),
                         "minus_no_index": vs_no["mae_diff"], "ci_low_vs_no_index": vs_no["ci_low"],
                         "ci_high_vs_no_index": vs_no["ci_high"], "minus_index": vs_idx["mae_diff"],
                         "ci_low_vs_index": vs_idx["ci_low"], "ci_high_vs_index": vs_idx["ci_high"]})
        fwd = config.FORWARD_TESTS
        vs_no = paired_day_bootstrap_average([(runner.get(s, blend).test, runner.get(s, no_index).test) for s in fwd])
        vs_idx = paired_day_bootstrap_average([(runner.get(s, blend).test, runner.get(s, index).test) for s in fwd])
        per = [metrics(runner.get(s, blend).test) for s in fwd]
        averages.append({"weight_on_index": w, **{f"average_{k}": np.mean([p[k] for p in per]) for k in per[0]},
                         "minus_no_index": vs_no["mae_diff"], "ci_low_vs_no_index": vs_no["ci_low"],
                         "ci_high_vs_no_index": vs_no["ci_high"], "minus_index": vs_idx["mae_diff"],
                         "ci_low_vs_index": vs_idx["ci_low"], "ci_high_vs_index": vs_idx["ci_high"]})
    return pd.DataFrame(rows), pd.DataFrame(averages)


def weight_curve(runner, no_index, index, chosen: float) -> pd.DataFrame:
    """Report-only: MAE (all rows) and bias at every weight from 0 to 1 in steps of 0.05,
    and each weight against the chosen one on the October-like tests."""
    rows = []
    near = ("sep_oct", "oct_after_sep", "oct_skip_sep")
    for w in CURVE_WEIGHTS:
        row = {"weight_on_index": w}
        for split in REPORT_TESTS:
            t = runner.get(split, Blend(no_index, index, w))
            row[f"{split}_MAE"] = t.scores["MAE_all"]
            row[f"{split}_bias_pct"] = metrics(t.test)["bias_pct"]
        row["three_test_average_MAE"] = np.mean([row[f"{s}_MAE"] for s in config.FORWARD_TESTS])
        b = runner.bootstrap(Blend(no_index, index, w), Blend(no_index, index, chosen))
        row["three_test_average_minus_chosen"] = b["mae_diff"]
        row["three_test_average_ci_low"] = b["ci_low"]
        row["three_test_average_ci_high"] = b["ci_high"]
        for split in near:
            b = paired_day_bootstrap(runner.get(split, Blend(no_index, index, w)).test,
                                     runner.get(split, Blend(no_index, index, chosen)).test)
            row[f"{split}_minus_chosen"] = b["mae_diff"]
            row[f"{split}_ci_low"] = b["ci_low"]
            row[f"{split}_ci_high"] = b["ci_high"]
        rows.append(row)
    return pd.DataFrame(rows)


class BlendPipeline:
    """The final model: each member fitted on the same rows; weight x index + (1 - weight) x no-index."""

    def __init__(self, blend: Blend):
        self.blend = blend

    def fit(self, labelled: pd.DataFrame) -> "BlendPipeline":
        self.no_index_ = _member_pipeline(self.blend.no_index).fit(labelled)
        self.index_ = _member_pipeline(self.blend.index).fit(labelled)
        self.cleaner_ = self.index_.cleaner_
        self.n_fit_rows_ = self.index_.n_fit_rows_
        self.n_model_rows_ = self.index_.n_model_rows_
        self.n_suspect_in_fit_ = self.index_.n_suspect_in_fit_
        return self

    def predict(self, frame: pd.DataFrame, context: pd.DataFrame | None = None) -> np.ndarray:
        w = self.blend.weight
        return w * self.index_.predict(frame, context) + (1 - w) * self.no_index_.predict(frame, context)


def _member_pipeline(member):
    return EnsemblePipeline(list(member.members)) if getattr(member, "model", "") == "ensemble" else RatePipeline(member)
