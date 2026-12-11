# Freight rate prediction

Predicts the posted rate (in dollars) of a truckload. Trained on 48,000 labelled loads from
January to October 2025; predicts 12,000 loads from November and December 2025 and the 31
fixed December rows behind Spotter's chart.

**The model, in plain words.** Gradient boosting (and linear regression followed by gradient
boosting) on log price, from distance, equipment, weight, pickup and delivery coordinates, day
of week, `market_index` and two calendar markers (early year, last week of a quarter). Two
averages of such models are blended:
- 25% weight on models that use `market_index`'s level;
- 75% weight on models that do not.

**Headline.** Mean absolute error of $107.64 per load, averaged over three tests that each
train on earlier months and predict the next two ($53.80 without the 1.4% of prices that look
corrupted). Re-weighted to Nov-Dec's mix of lanes, the expected MAE is $104.47. Treat both as
optimistic: the configuration was picked from many near-equal ones, and the Sep-Oct test inside
that average also set the blend weight (section 1).

**The one judgement call: the Nov-Dec price level.**
- **The disagreement:** models with and without `market_index` disagree about the level of
  Nov-Dec prices by about 1.5% on the December chart rows (`check_member_gap.csv`).
- **The bet:** the 25% weight bets that Nov-Dec, with the index low and flat (mean 0.927),
  behaves like September-October (0.926), when the index models priced about 2% too low.
- **What the rule alone would give:** the `market_index` models alone ($103.16 on the
  three-test average), and that average would be lowest at a weight near 70% ($101.07).
- **Its size:** moving the weight from 25% to 50% would change the 12,000 predictions by a
  median of 0.27% (0.57% at the 95th percentile), lowering them, and the December chart by
  $3.07 on average (−0.37%) (`check_weight_effect_on_predictions.csv`).

**Run it** (Python 3.12; tested with 3.12.10 on Windows 11; `python --version` to check):

```bash
python -m venv .venv
source .venv/bin/activate          # macOS or Linux
source .venv/Scripts/activate      # Windows, Git Bash
.venv\Scripts\activate             # Windows, Command Prompt or PowerShell
python -m pip install -r requirements.txt

python run_pipeline.py             # 25 to 50 minutes: every test, the choice, predictions, results, figures
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
python -m pytest                   # cleaning rules, inputs, blend weight rule, leakage, output files
python extra_checks.py             # optional, a few minutes: ideas tried and not adopted
```

`run_pipeline.py` writes `validation_predictions.csv` (`load_id,predicted_rate`, 12,000 rows) and
fills `data/december_chart_inputs.csv` in place, as Spotter's instructions ask. `score.py` is
Spotter's file, unchanged. Every random step uses seed 42; a second run from scratch gives
byte-identical predictions. Every number in this README comes from a file in
[results/](results/); [results/RESULTS.md](results/RESULTS.md) has every table.

**Submission files:**
- `validation_predictions.csv` (repository root): 12,000 rows, `load_id,predicted_rate`.
- `data/december_chart_inputs.csv`: the 31 December rows, filled.
- `scorer_results/candidate_december.png`: the chart from Spotter's `score.py`.

## 1. What the tests can and cannot tell

**What they show:**
- **Five tests.** Three forward tests train on January to April, June or August and predict the
  next two months. Two October checks (Jan-Sep to Oct, Jan-Aug to Oct) and an unseen-city test
  (8 cities removed from training, as 12.06% of Nov-Dec loads touch a city never seen) are
  reported alongside.
- **Strong configurations are equal apart from the price level.** Given a perfect daily price
  level, the final model, the `market_index` models and the models without it all reach a MAE
  of $30.47 to $38.00 without suspect prices on every test (`error_decomposition.csv`).
  On every test, the baseline (lane median rate per mile times distance) and the best model with
  a time trend stay above that floor.
- **What remains is the price level, and the tests disagree about it.** May-June favours the
  index models, September-October the others.

**What follows:**
- **Selection does not transfer between periods.** Choosing on two forward tests and scoring
  on the third puts the pick 109th, 118th and 70th of 126 configurations
  (`selection_leave_one_test_out.csv`). Picking the best of many near-equal configurations
  makes the reported scores optimistic.
- **The weight was set on shared months.** Sep-Oct and Jan-Sep to Oct set the blend weight, so
  their scores are in-sample for it, and both contain October.
- **The model was kept anyway.** Rebuilding it now from these findings would be one more choice
  made after seeing the tests, for differences of a few tenths of a percent in the predictions
  (25% against 50% moves them by a median of 0.27%).

The final model on each test (`final_model_metrics.csv`; all rows unless stated):

| Test | Role | MAE | MAE without suspect prices | MAPE without suspect prices | Bias | Within 5% |
|---|---|---|---|---|---|---|
| Jan-Apr to May-Jun | chooses configurations | $134.51 | $81.12 | 3.22% | −3.20% | 81.62% |
| Jan-Jun to Jul-Aug | chooses configurations | $96.84 | $44.79 | 1.84% | +0.65% | 97.37% |
| Jan-Aug to Sep-Oct | chooses configurations; used to set the weight | $91.56 | $35.49 | 1.52% | −0.04% | 99.03% |
| Jan-Sep to Oct | used to set the weight | $94.62 | $33.93 | 1.47% | −0.12% | 98.99% |
| Jan-Aug to Oct | report only | $94.20 | $33.53 | 1.45% | −0.33% | 99.25% |
| Unseen cities | report only | $98.58 | $39.78 | 1.69% | −0.10% | 97.78% |

Bias is the mean of log(predicted / actual) without suspect prices. 100 minus MAPE without
suspect prices, for reading only, is 98.48% on Sep-Oct and 97.81% averaged over the three
forward tests. Spotter's metric is unknown.

## 2. The data and its problems

| Problem | Labelled rows | Validation rows | What is done |
|---|---|---|---|
| Suspect price: rate per mile above 2 or below 0.5 times the lane's usual rate | 677 (1.41%) | not applicable | Dropped from training (better than a robust loss or keeping them); kept in every test |
| Weight missing / negative / exactly 47,500 lb | 300 / 292 / 1,204 | 165 / 145 / 301 | Filled with the equipment median / sign flipped / kept as capped; each flagged |
| market_index missing | 374 | 249 | Filled with the same date's mean (inputs only) |
| Distance over 1.6 times the straight line | 111 | 34 | Kept: short trips with imprecise coordinates, and price follows the recorded distance |

The suspect prices separate cleanly: unflagged loads sit between 0.807 and 1.219 of their lane's
usual rate, no load falls between 0.5 and 0.8 or between 1.3 and 2.0, and the flagged ones are
spread evenly over equipment, months, distances and weights (`data_quality_*.csv`).

## 3. How the model is chosen

A configuration is a model, a treatment of suspect prices and a set of optional inputs.
- **Lowest average error.** The choice favours the lowest MAE averaged over the three forward
  tests.
- **Ties go to the simpler one.** When the tests cannot tell two configurations apart (the 95%
  day-block bootstrap interval of their difference contains zero), the simpler wins.
- **Inputs must pay their way.** An optional input stays only if removing it makes the average
  measurably worse.
- **Averaging.** The average of the near-equal top configurations replaces the single best only
  if it is measurably better.

Raw `quote_signal` is not eligible (section 4).

**The pool, in run order** (186 configurations, `selection.csv`):
1. 50 configurations: every model with every combination of time trend, `market_index` and
   `quote_signal`.
2. 100 with the date and market inputs: `quote_signal`'s within-day part, `market_index` and its
   daily movement, the early-year and quarter-end markers.
3. 8 with lane and city price history and recency weighting.
4. 28 more, run by the comparison tables while checking the choice.

**What the comparisons show** (`decision_*.csv`):
- gradient boosting beats linear regression and the baseline;
- dropping suspect prices beats a robust loss;
- a time trend makes every combination worse;
- `market_index`, the early-year marker and the quarter-end marker each pay their way.

## 4. Two exceptions to "the tests decide"

A classifier trained to tell labelled loads from Nov-Dec loads separates them almost perfectly
(AUC 0.926), mostly through two date-level inputs: the daily mean of `market_index` and the daily
mean of `quote_signal` (`shift_check_*.csv`). The forward tests vouch for an input only if the
test months resemble Nov-Dec in how that input behaves.

**Raw quote_signal: excluded.**
- **In the labelled months:** its daily mean rises in the last week of every labelled quarter
  (March 2.167 to 2.224, June 2.283 to 2.338, September 2.189 to 2.238), along with the price.
- **In Nov-Dec:** it is flat (daily standard deviation 0.016 against 0.129), and does not rise
  at the end of December (2.049 to 2.044).
- **Its within-day part recovers none of its gain** ($8.76 better for raw, $1.43 worse for the
  within-day part; `evidence_quote_signal*.csv`). So the gain comes through a daily level that
  Nov-Dec does not have.

**market_index's level: down-weighted in the blend.**
- **The bias:** on the tests whose index level matches Nov-Dec's, the `market_index` models
  price too low: September −2.04%, October −2.31%, Jan-Sep to Oct −1.36%, Jan-Aug to Oct −2.40%.
  The models without it price slightly too high (`error_by_test_month.csv`).
- **The gap shrinks with more low-index data** (`check_member_gap.csv`): 2.91 points on
  Sep-Oct, 1.70 on Jan-Sep to Oct, 1.5% on the final fit's December chart rows.
  The final fit has seen September and October, so the Sep-Oct bias is an upper bound for it.
- **How the weight was set.** A judgement made after the two members' Sep-Oct errors were
  known, not a pre-registered rule:
  - the deciding tests are Sep-Oct and Jan-Sep to Oct, chosen because their index level matches
    Nov-Dec's;
  - the criterion (50% unless another weight is measurably better on both) was written after one
    50/50 blend of two single models had been seen;
  - it gives 25%: Sep-Oct −$2.37 (−3.82 to −0.71), Jan-Sep to Oct −$1.57 (−2.50 to −0.44) against
    50% (`blend_weight_criterion.csv`).
- **The weight curve.** On the tests like Nov-Dec it is flat between 20% and 30%, while the
  forward-test average is lowest near 70% (`blend_weight_curve.csv`,
  `figures/blend_weight_curve.png`).
- **The cost:** $5.10 on the three-test average against 50% (4.45 to 5.77), all of it in May-June.
- **The no-index side is also a judgement.** It averages four models rather than the rule's
  single best. The average is better on Sep-Oct and the October checks but not measurably on the
  three-test average (−$0.53, −1.38 to 0.33; `blend_no_index_member_check.csv`).

## 5. December chart

Predictions range from $820.28 to $855.85 and follow the weekly cycle, highest on Thursdays
(`december_predictions_and_fills.csv`). The quarter-end marker raises 25 to 31 December by about
2%: 25 December is $855.85, against $839.83 with the marker off
(`check_quarter_end_marker_in_december.csv`).

**For the marker:** the price rose in the last week of every labelled quarter end: +2.74%,
+2.13%, +1.75% (`data_quality_quarter_end.csv`).
- **Partly in-sample:** the marker's existence and 7-day width were found using all months,
  including the June and September quarter ends inside test periods, so its measured value is
  partly in-sample.
- **March alone:** March, the one quarter end every forward test trains on, measured with
  everything fitted on January to April only, rose +2.75%
  (`data_quality_quarter_end_march_only.csv`).

**Against it:** `quote_signal`, the one input that rose with past quarter-end prices, does not
rise in late December.

The labelled data cannot decide which reading is right; the no-marker values are the
alternative.

## 6. Limitations

- **No December or holiday weeks in the labelled data.** The marker's late-December rise has no
  labelled holiday equivalent (section 5).
- **Corrupted prices.** About 1.4% of prices look corrupted and cannot be predicted (percentage
  error about 170% for the final model, column `MAPE_pct_suspect_rows` in
  `final_model_metrics.csv`). The hidden Nov-Dec prices likely contain such rows.
- **Spotter's metric is unknown.** All-rows RMSE ($619 to $659) and MAPE are dominated by those
  rows.
- **If Nov-Dec behaves like the spring** rather than like Sep-Oct, a higher weight on the
  `market_index` models would have been better.
- **Lane history leaks within the training window.** The out-of-fold lane history of a training
  row can draw on later prices in its training window (not measured; `freight_rates/encodings.py`).
- **Ideas tried and not adopted** are in `extra_checks.csv`. Its boosting-settings check uses a
  plain reference model, not the final models.

## Repository layout

```
run_pipeline.py      one command from raw data to predictions, results and figures
extra_checks.py      ideas tried and not adopted
score.py             Spotter's scorer, unchanged
freight_rates/       config, data, cleaning, features, encodings, models, evaluation,
                     experiments (choice rule), blend (final step), final, data_quality,
                     shift, figures, report
tests/               cleaning rules, inputs, blend weight rule, leakage, output files
data/                Spotter's data (december_chart_inputs.csv is filled in place)
results/             every table as CSV, plus RESULTS.md and run_log.txt
figures/, scorer_results/
```
