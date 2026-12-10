# Freight rate prediction

Predicts the posted rate (in dollars) of a truckload from its lane, distance, equipment,
weight and date. Built for Spotter's Machine Learning Engineer assessment: trained on
48,000 labelled loads from January to October 2025, it predicts 12,000 loads from
November and December 2025 and the 31 fixed December rows behind Spotter's chart.

Every number below comes from a file in [results/](results/), written by
`python run_pipeline.py`. [results/RESULTS.md](results/RESULTS.md) has every table.

## Results at a glance

The final model on each test (`final_model_metrics.csv`). MAE and RMSE are in dollars. "No
suspect" leaves out of the average the 1.4% of test prices that look corrupted (section 1);
no row is ever left out of prediction. Bias is the mean of log(predicted / actual) without
suspect prices, in %. "Within 2% / 5%" is the share of those rows predicted that closely.

| Test | Trains on | Predicts | MAE | MAE no suspect | MAPE no suspect | RMSE no suspect | Bias | Within 2% | Within 5% |
|---|---|---|---|---|---|---|---|---|---|
| Forward 1 | Jan-Apr | May-Jun | $134.51 | $81.12 | 3.22% | $111.31 | −3.20% | 29.97% | 81.62% |
| Forward 2 | Jan-Jun | Jul-Aug | $96.84 | $44.79 | 1.84% | $65.03 | +0.65% | 60.85% | 97.37% |
| Forward 3 | Jan-Aug | Sep-Oct | $91.56 | $35.49 | 1.52% | $51.62 | −0.04% | 70.84% | 99.03% |
| **Average of the three** | | | **$107.64** | **$53.80** | **2.19%** | **$75.99** | −0.86% | 53.89% | 92.67% |
| October check (report only) | Jan-Sep | Oct | $94.62 | $33.93 | 1.47% | $49.65 | −0.12% | 73.27% | 98.99% |
| October check (report only) | Jan-Aug | Oct | $94.20 | $33.53 | 1.45% | $48.54 | −0.33% | 73.41% | 99.25% |
| Unseen cities | Jan-Aug, 8 cities removed | Sep-Oct loads touching them | $98.58 | $39.78 | 1.69% | $57.63 | −0.10% | 65.72% | 97.78% |

On all rows, MAPE is 4.06% to 5.43% and RMSE $619 to $659 for every test: the corrupted prices
dominate both. For reading only, 100 minus MAPE without suspect prices is 98.48% on Sep-Oct and
97.81% on the three-test average (`final_model_metrics.csv`, column `100_minus_MAPE_clean`);
Spotter's own metric is unknown.

**Expected Nov-Dec MAE**, re-weighting each test's error to Nov-Dec's mix of seen and unseen
lanes: $104.47 on all rows, $50.30 without suspect prices (`expected_nov_dec_mae.csv`).

**Final model:** a blend, 0.25 x an *index member* + 0.75 x a *no-index member*:
- **The index member** is the choice rule's result: an average of 6 gradient-boosting models
  that use `market_index`.
- **The no-index member** is the same rule with `market_index`'s level excluded: an average
  of 4 models.

Sections 3 and 5 explain why there is a blend and how its weight was fixed.

## Setup and run

Python 3.12 (tested with 3.12.10 on Windows 11). From the repository root:

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows; on macOS or Linux: source .venv/bin/activate
python -m pip install -r requirements.txt

python run_pipeline.py            # 25 to 50 minutes: all tests, the choice, predictions, results, figures
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
python -m pytest                  # cleaning rules, inputs, blend weight rule, leakage, output files
python extra_checks.py            # optional, a few minutes: ideas tried and not adopted
```

`run_pipeline.py` writes `validation_predictions.csv` (12,000 rows, `load_id,predicted_rate`)
and fills `data/december_chart_inputs.csv` in place, as Spotter's instructions ask.
`score.py` is Spotter's file, unchanged (SHA-256 `f73af4f3...68634`); it checks both files
and draws `scorer_results/candidate_december.png`. Every random step uses seed 42, and a
second run from scratch gives byte-identical predictions.

## 1. The data and its problems

| Problem | Labelled rows | Validation rows | What is done |
|---|---|---|---|
| Suspect price: rate per mile above 2 or below 0.5 times the lane's usual rate | 677 (1.41%) | not applicable | Dropped from training (tested against a robust loss and keeping them); kept in every test |
| Weight missing | 300 | 165 | Filled with the equipment's median weight, flagged |
| Weight negative | 292 | 145 | Sign flipped, flagged |
| Weight exactly 47,500 lb (after the sign flip) | 1,204 | 301 | Kept, flagged as capped |
| market_index missing | 374 | 249 | Filled with the same date's mean (inputs only, never prices) |
| Distance over 1.6 times the straight line between the coordinates | 111 | 34 | Kept: see below |

Source: `data_quality_cleaning_counts.csv`. No validation row is dropped.

- **Suspect prices separate cleanly.** Rate per mile is compared with the median of the same
  lane and equipment (falling back to the lane, then to equipment and distance band). No load
  has a ratio between 0.5 and 0.8 or between 1.3 and 2.0; the unflagged loads sit between
  0.807 and 1.219, the flagged ones have medians of 3.341 and 0.288. They are spread evenly
  over equipment, months, distances and weights, and over 602 lanes, which is how data errors
  behave (`data_quality_suspect_*.csv`, `figures/suspect_prices.png`).
- **The long distances are real.** The 111 loads over 1.6 times the straight line are short
  trips (median 50.9 straight-line miles, against 806.9 for all loads) whose coordinates are
  imprecise relative to the trip. Where a load's distance is more than 5% off its lane's
  median, its price moves with it (slope 0.668 in logs, 1,455 loads), so distances are kept
  as recorded (`data_quality_distance_evidence.csv`, `figures/distance_check.png`).
- **Negative weights mirror the normal weight distribution**, so the sign is the error
  (`figures/weight_problems.png`).

## 2. How the model is tested

**Choosing:**
- **Three forward tests** are used to choose: train on January to April, June or August, and
  predict the two months after, the way the real task trains on January to October and
  predicts November and December.

**Reporting only:**
- **Two October checks** are never used to choose a model. Jan-Sep to Oct is the closest test
  to the final model; Jan-Aug to Oct is the same October without September in training. The
  first is also one of the two tests that fix the blend weight (section 5).
- **An unseen-city test** is reported but never used to choose. 12.06% of Nov-Dec loads touch
  one of 8 cities that never appear in the labelled data. So 8 labelled cities (seed 42:
  Bakersfield, Hartford, Memphis, New York, San Antonio, Toledo, Tulsa, Washington) are
  removed completely from training, and the test keeps only September-October loads touching
  them.

**Leakage:**
- **Everything learned from data** (repair values, lane medians, suspect-price references,
  lane and city history, scalers, encodings, model weights) is fitted on the training part
  of each test only.
- **No row sees its own price:** the lane and city history of a training row is computed from
  the other four fifths of the training rows.
- **`tests/test_leakage.py`** fails if a single test-period row, or a test price, reaches
  training in any of the six tests.

**Metrics:** MAE, MAPE and RMSE, each on all test rows and without suspect prices. MAE decides
when they disagree.

## 3. How the model is chosen

A configuration is a model, a treatment of suspect prices and a set of optional inputs.

1. **Pool.** Every configuration that was run. Raw `quote_signal` is run as evidence but is
   not eligible (section 5); its within-day part is.
2. **Lowest average MAE** (all rows) over the three forward tests leads.
3. **Close means simpler.** Two configurations are close when the 95% interval of the
   difference in their average MAE contains zero. The interval comes from a paired bootstrap
   that resamples whole days inside each test, because loads on the same day share market
   conditions. The contenders are the leader and every eligible configuration close to it.
   A contender that another contender measurably beats is dropped, and the simplest remaining
   one wins.
4. **Each input earns its place.** Each optional input of the winner is removed in turn;
   one whose removal does not measurably worsen the average is dropped.
5. **Averaging.** The average of the contenders replaces the winner only if it measurably
   beats it.
6. **Blend.** The result of steps 1 to 5 (the index member) is blended with the result of the
   same steps with `market_index`'s level also excluded (the no-index member), at a weight
   fixed in advance (section 5).

**The pool:** 186 configurations (`selection.csv`):
- stage 1: 50, every model with every combination of time trend, `market_index` and
  `quote_signal`;
- stage 2: 100, the date and market inputs below;
- stage 4: 8, lane history and recency weighting;
- stage 3: 28, run by the decision tables.

**The index member:** step 4's winner was gradient boosting with `market_index`, its daily
movement, an early-year ramp, a quarter-end marker and 180-day recency weighting. It kept all
five inputs (`earn_its_place.csv`). The average of the six unbeaten contenders beat it by
$2.50 (1.94 to 3.05), so the index member is that average (`ensemble.csv`).

## 4. What the tests showed

Each comparison holds the other choices at the single winner of step 4; differences are in
average MAE with their 95% interval (`results/decision_*.csv`).

- **Models.** Gradient boosting $105.66, linear plus boosting $106.58 (close), linear
  regression $117.35, baseline (lane median rate per mile times distance) $160.22.
- **Suspect prices.** Dropping them from training $105.66, a robust loss $108.49 (+$2.83, 2.32
  to 3.33), keeping them $128.86.
- **Time trend.** Every combination with a linear trend is worse, by $11.06 to $23.45. A trend
  helps May-June (prices rose from January into June) and fails July-August (they fell back).
- **market_index.** Removing it costs $26.48 (22.24 to 30.74). Its daily movement (each
  date's mean minus the mean of the 7 days up to it) adds $1.08 (0.40 to 1.71).
- **Early-year and quarter-end markers.** Prices sat lower in January and February (monthly
  level 0.955 and 0.967, against 0.991 to 1.043 from March to October). A marker falling from
  1 on 1 January to 0 on 1 March is worth $9.45. Prices rose 2.74%, 2.13% and 1.75% in the
  last 7 days of March, June and September; a marker for those days is worth $4.28.
- **quote_signal's within-day part** (each load's value minus that date's mean) does not
  improve the winner (+$0.64, −0.26 to 1.57).
- **Lane and city history, recency.** Recency weighting with a 180-day half-life is worth
  $0.36 (0.07 to 0.67). The history of the lane, pickup city and delivery city is close but not
  measurably better.

## 5. The two exceptions to "the tests decide"

The forward tests can only vouch for an input if the test months resemble November and
December in the way that input behaves.

**The evidence:** a classifier trained to tell labelled loads from Nov-Dec loads by their
inputs separates them almost perfectly (AUC 0.926), mostly through two date-level inputs:
the daily mean of `market_index` (permutation importance 0.232) and the daily mean of
`quote_signal` (0.166) (`shift_check_*.csv`).

**quote_signal: excluded.**
- **In the labelled months:** its daily mean moves a lot (standard deviation 0.129). It is
  highest in the last month of each quarter and rises further in those months' last 7 days
  (March 2.167 to 2.224, June 2.283 to 2.338, September 2.189 to 2.238), alongside the price.
- **In Nov-Dec:** it is flat (0.016), with no rise at the end of December (2.049 to 2.044).
- **Its within-day part recovers none of the gain.** On gradient boosting without
  `market_index`, raw `quote_signal` improves the average by $8.76 (7.21 to 10.33), while its
  within-day part makes it $1.43 worse (0.28 to 2.55).
- **Conclusion:** the gain comes through the daily level, which Nov-Dec does not have
  (`evidence_quote_signal*.csv`).

**market_index's level: handled by the blend.**
- **How it differs:** its level is the input that differs most in Nov-Dec (mean 0.927,
  against 1.083 in the labelled months).
- **The bias it causes:** on the tests whose level is closest to Nov-Dec's, the index member
  predicts too low:
  - September −2.04% and October −2.31% (Sep-Oct mean 0.926);
  - Jan-Sep to Oct −1.36%; Jan-Aug to Oct −2.40%.

  The no-index member predicts slightly too high: +1.03%, +0.39%, +0.32% and +0.39%
  (`error_by_test_month.csv`).
- **Why not drop it:** on May-June, when the index peaked at 1.30, the index member is far
  better ($105.26 against $146.14).
- **The weight criterion,** stated before any blend was evaluated: 0.5, unless another weight
  of 0, 0.25, 0.75 or 1 is measurably better than 0.5 on both Sep-Oct and Jan-Sep to Oct.
  - **0.25 qualifies:** −$2.37 (−3.82 to −0.71) and −$1.57 (−2.50 to −0.44)
    (`blend_weight_criterion.csv`); no other weight does.
  - **At 0.25 the bias is gone** on those tests (−0.04% and −0.12%).
- **The cost, accepted knowingly:** the three-test average is $107.64. That is $5.10 worse than
  at 0.5 (4.45 to 5.77; `blend_weight_curve.csv`) and $4.47 worse than the index member alone
  (2.70 to 6.28; `blend_by_weight_three_test_average.csv`). All of the cost is in May-June.
- **The bet:** Nov-Dec, with the index low and flat, behaves like September-October, not like
  the spring.
- **The weight curve** (every 0.05, report only; `blend_weight_curve.csv`,
  `figures/blend_weight_curve.png`):
  - On the Nov-Dec-like tests it is flat between 0.2 and 0.3. On Sep-Oct, 0.2 is $0.23 worse
    than 0.25 (−0.05 to 0.54) and 0.3 is equal; the October checks cannot separate them
    either.
  - The forward-test average would prefer about 0.7 ($101.07), because May-June favours the
    index.
  - The weight stays at 0.25, the value the criterion gives.
- **Why average the no-index contenders:** the no-index member averages the 4 contenders of
  its rule, as the index member does. Inside the blend it beats using that rule's single
  winner on Sep-Oct (−$1.89), both October checks (−$0.77, −$0.45) and unseen cities (−$2.13),
  all measurably (`blend_no_index_member_check.csv`).

## 6. How far to trust the score

- **It is optimistic.** The members are the best of 186 configurations, many within the tests'
  noise of each other. Choosing on any two forward tests and scoring on the third puts the
  pick 109th, 118th and 70th of 126 eligible configurations on the held-out test
  (`selection_leave_one_test_out.csv`). The tests disagree about what works, so part of the
  members' lead will not repeat.
- **The weight was chosen on tests that share data.** Sep-Oct and Jan-Sep to Oct both contain
  October, and the two October checks and the unseen-city test also use September and
  October. They are closer to one confirmation than four.
- **No test period looks like Nov-Dec on every input.** The shift classifier, run for each test
  period against Nov-Dec, separates them with AUC 1.000 (May-June), 0.936 (July-August) and
  1.000 (September-October) (`shift_check_by_test_period.csv`).
- **The mix of lanes.** Weighting each lane group's error to Nov-Dec's mix gives $104.47
  (all rows) and $50.30 without suspect prices, against forward-test averages of $107.64 and
  $53.80. Nov-Dec's mix: 49.71% of loads on a lane and equipment seen 5+ times, 34.86% seen
  1 to 4 times, 3.38% never seen between seen cities, 12.06% touching an unseen city
  (`expected_nov_dec_mae.csv`, `lane_mix_shares_pct.csv`). It adjusts for lanes only, not for
  the points above.

## 7. December chart

The chart rows have no coordinates, `market_index` or `quote_signal`. Coordinates for Lexington
and Fort Wayne come from the labelled data; each date's `market_index` and `quote_signal` is
the mean over that date's validation loads (`december_predictions_and_fills.csv`). The
predictions range from $820.28 to $855.85 and follow the weekly cycle (highest on
Thursdays). The quarter-end marker raises the last 7 days: 25 December is $855.85, against
$839.83 with the marker off. Across the 1,389 validation loads of 25 to 31 December it raises
predictions by 2.12% on average (1.85% to 2.68%) (`check_quarter_end_marker_in_december.csv`).

## 8. Limitations

- **No December or holiday weeks in the labelled data.** Thanksgiving and Christmas are not in
  the labelled data. The quarter-end marker raises 25 to 31 December by about 2%, matching the
  last weeks of March, June and September (+1.75% to +2.74%), but there is no labelled holiday
  week to confirm it.
- **Corrupted prices.** About 1.4% of labelled prices look corrupted and cannot be predicted:
  their percentage error is about 170% for the final model (165% to 183% across the tests;
  `final_model_metrics.csv`, column `MAPE_pct_suspect_rows`). The hidden Nov-Dec prices likely contain such rows.
- **Spotter's metric is unknown.** All-rows RMSE ($619 to $659) and all-rows MAPE are dominated
  by the corrupted rows; MAE is less affected.
- **If Nov-Dec behaves like the spring** (a high or rising index) rather than like Sep-Oct, a
  higher weight on the index member would have been better: the forward-test average prefers
  about 0.7.
- **The score is optimistic** (section 6).
- **Ideas tried and not adopted** are in `extra_checks.csv`: other boosting settings, lane
  indicators in the linear model, a whole-month quarter-end ramp, and `market_index` relative
  to its 28- or 56-day level.

## Repository layout

```
run_pipeline.py            one command from raw data to predictions, results and figures
extra_checks.py            ideas tried and not adopted, with their numbers
score.py                   Spotter's scorer, unchanged
freight_rates/
  config.py                paths, seed, tests, every threshold and setting
  data.py                  loading, straight-line distance, period helpers
  cleaning.py              input repairs, market_index and quote_signal daily parts, suspect-price rule
  features.py              model inputs, including the optional ones
  encodings.py             lane and city history (out-of-fold), recency weights
  models.py                the four models and the pipeline that wraps cleaning around them
  evaluation.py            splits, metrics, day-block bootstrap, error split, lane mix
  experiments.py           the configuration grid, the choice rule, ensembles and blends
  blend.py                 the final blend: weight criterion, weight curve, final pipeline
  final.py                 final training, validation and December predictions
  data_quality.py          measurements of the data problems and the evidence for the choices
  shift.py                 how different the Nov-Dec inputs are
  figures.py, report.py    figures and results/RESULTS.md
tests/                     pytest: cleaning rules, inputs, blend weight rule, leakage, output files
data/                      Spotter's data (december_chart_inputs.csv is filled in place)
results/                   every table as CSV, plus RESULTS.md and run_log.txt
figures/                   figures for the report
scorer_results/            Spotter's December chart
```
