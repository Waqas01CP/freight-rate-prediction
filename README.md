# Freight rate prediction

Predicts the posted rate (in dollars) of a truckload from its lane, distance, equipment,
weight and date. Built for Spotter's Machine Learning Engineer assessment: trained on
48,000 labelled loads from January to October 2025, it predicts 12,000 loads from
November and December 2025 and the 31 fixed December rows behind Spotter's chart.

Every number below comes from a file in [results/](results/), written by
`python run_pipeline.py`. [results/RESULTS.md](results/RESULTS.md) has every table.

## Results at a glance

Each forward test trains on earlier months and predicts the two months after, the way the
real task does (January to October, then November and December).

| Test | Trains on | Predicts | MAE, all rows | MAE, suspect prices excluded | MAPE, suspect prices excluded | Baseline MAE, all rows |
|---|---|---|---|---|---|---|
| Forward 1 | Jan to Apr | May to Jun | $105.26 | $51.54 | 2.13% | $206.26 |
| Forward 2 | Jan to Jun | Jul to Aug | $90.33 | $38.15 | 1.69% | $138.63 |
| Forward 3 | Jan to Aug | Sep to Oct | $113.91 | $58.12 | 2.41% | $135.77 |
| **Average of the three** | | | **$103.16** | **$49.27** | **2.08%** | **$160.22** |
| Unseen cities | Jan to Aug, 8 cities removed | Sep to Oct loads touching them | $124.01 | $65.56 | 2.66% | $141.13 |

Sources: `all_test_results.csv`, `decision_models.csv`. About 1.4% of the labelled prices
look corrupted (around 3.3 times, or 0.3 times, the usual rate for their lane). No model can
predict those, and they dominate the all-rows figures, so every metric is reported both ways.
No test row is ever left out of prediction. The baseline predicts each lane's median rate
per mile times the distance.

**Final model:** the average of six gradient-boosting models (three plain, three on top of a
linear regression), all trained without the suspect prices. All six use distance,
equipment, weight, coordinates, day of week, `market_index`, its daily movement and an
early-year marker; five of six add a quarter-end marker, and some add lane history,
quote_signal's within-day part or recency weighting (`ensemble.csv`).

**Read before relying on it:**
- The score is the best of many close candidates, so it is optimistic (section 6).
- The model leans on `market_index`, whose behaviour in November and December differs from
  the months it was tested on (section 5).
- The same rule without `market_index`'s level is fully computed for comparison.

## Setup and run

Python 3.12 (tested with 3.12.10 on Windows 11). From the repository root:

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows; on macOS or Linux: source .venv/bin/activate
python -m pip install -r requirements.txt

python run_pipeline.py            # 25 to 50 minutes: all tests, the choice, predictions, results, figures
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
python -m pytest                  # cleaning rules, inputs, leakage checks, output files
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

- **Three forward tests** (table above) are used to choose. Each trains only on months before
  its test months.
- **An unseen-city test** is reported but never used to choose. 12.06% of Nov-Dec loads
  touch one of 8 cities that never appear in the labelled data, so 8 labelled cities (seed
  42: Bakersfield, Hartford, Memphis, New York, San Antonio, Toledo, Tulsa, Washington) are
  removed completely from training, and the test keeps only September-October loads
  touching them.
- **Everything learned from data** (repair values, lane medians, suspect-price references,
  lane and city history, scalers, encodings, model weights) is fitted on the training part
  of each test only. The lane and city history of a training row is computed from the other
  four fifths of the training rows, so no row sees its own price. `tests/test_leakage.py`
  fails if a single test-period row, or a test price, reaches training in any test.
- **Metrics:** MAE, MAPE and RMSE, each on all test rows and without suspect prices. MAE
  decides when they disagree.

## 3. How the configuration is chosen

A configuration is a model, a treatment of suspect prices and a set of optional inputs.

1. **Pool.** Every configuration that was run. Raw `quote_signal` is run as evidence but is
   not eligible (section 5); its within-day part is.
2. **Lowest average MAE** (all test rows) over the three forward tests leads.
3. **Close means simpler.** Two configurations are close when the 95% interval of the
   difference in their average MAE contains zero. The interval comes from a paired bootstrap
   that resamples whole days inside each test, because loads on the same day share market
   conditions. The contenders are the leader and every eligible configuration close to it. A
   contender that another contender measurably beats is dropped. The simplest remaining one
   wins: model first (baseline, linear, gradient boosting, linear plus boosting), then fewer
   optional inputs, then treatment.
4. **Each input earns its place.** Remove each optional input of the winner in turn. If
   removing one does not measurably worsen the average, drop the least useful and repeat.
5. **Averaging.** The average of the contenders' predictions replaces the winner only if it
   measurably beats it.

Steps 1 to 4 repeat until no new configuration is run. The pool ended with 186
configurations (`selection.csv`):
- **Stage 1 (50):** every model with every combination of time trend, `market_index` and
  `quote_signal`.
- **Stage 2 (100):** the date and market inputs below.
- **Stage 4 (8):** lane history and recency weighting.
- **Stage 3 (28):** configurations the decision tables ran.

Seven configurations were contenders. The winner, gradient boosting with `market_index`, its
daily movement, an early-year ramp, a quarter-end marker and 180-day recency weighting
($105.66), kept all five inputs: removing any one measurably worsened the average
(`earn_its_place.csv`). The average of the six unbeaten contenders beat it by $2.50 (1.94 to
3.05) and is the final model.

## 4. What the tests showed

Each comparison holds the other choices at the single winner; differences are in average MAE
with their 95% interval (`results/decision_*.csv`).

- **Models.** Gradient boosting $105.66, linear plus boosting $106.58 (close), linear
  regression $117.35, baseline $160.22.
- **Suspect prices.** Dropping them from training $105.66, a robust loss $108.49 (+$2.83, 2.32
  to 3.33), keeping them $128.86.
- **Time trend.** Every combination with a linear trend is worse, by $11.06 to $23.45. A trend
  helps May-June (prices rose from January into June) and fails July-August (they fell back).
- **market_index.** Removing it costs $26.48 (22.24 to 30.74), the largest effect of any
  input. Its daily movement (each date's mean minus the mean of the 7 days up to it) adds
  $1.08 (0.40 to 1.71) on top. A centred 7-day window was worse in every combination.
- **Early-year and quarter-end markers.** Prices sat lower in January and February (monthly
  level 0.955 and 0.967, against 0.991 to 1.043 from March to October). A marker that falls
  from 1 on 1 January to 0 on 1 March is worth $9.45. Prices also rose 2.74%, 2.13% and 1.75%
  in the last 7 days of March, June and September. A marker for those days is worth $4.28.
- **quote_signal.** Raw `quote_signal` is excluded (section 5). Its within-day part (each
  load's value minus that date's mean) does not improve the final configuration (+$0.64,
  −0.26 to 1.57).
- **Lane and city history, recency.** Recency weighting with a 180-day half-life is worth
  $0.36 (0.07 to 0.67). The history of the lane, pickup city and delivery city, computed
  without the row's own price, is close but not measurably better; two of the six ensemble
  members use it.

## 5. Inputs whose behaviour changes in November and December

The forward tests can only vouch for an input if the test months resemble November and
December in the way that input behaves. A classifier trained to tell labelled loads from
Nov-Dec loads by their inputs separates them almost perfectly (AUC 0.926), mostly through
two date-level inputs: the daily mean of `market_index` and the daily mean of
`quote_signal` (`shift_check_*.csv`).

- **quote_signal (excluded).** Its daily mean moves a lot in the labelled months (standard
  deviation 0.129). It is highest in the last month of each quarter, and rises further in
  those months' last 7 days (March 2.167 to 2.224, June 2.283 to 2.338, September 2.189 to
  2.238), alongside the price. In Nov-Dec it is flat (0.016), with no rise at the end of
  December (2.049 to 2.044). Its within-day part recovers none of its gain: on gradient
  boosting without `market_index`, raw `quote_signal` improves the average by $8.76 (7.21 to
  10.33), while its within-day part makes it $1.43 worse (0.28 to 2.55). So the gain comes
  through the daily level, which Nov-Dec does not have (`evidence_quote_signal*.csv`).
- **market_index (kept by the rule, flagged).** Its level is the input that differs most in
  Nov-Dec: mean 0.927 against 1.083 in the labelled months. The test whose level matches
  Nov-Dec (September-October, mean 0.926) is the one where the final model does worst: it
  predicts 2.04% and 2.31% too low there (`error_by_test_month.csv`), and the same holds for
  the unseen-city test. The same rule with `market_index`'s level excluded chooses linear plus
  boosting with only the January-February marker. It averages $116.87, much worse on May-June
  ($144.85 against $105.26), but better on September-October ($97.77 against $113.91) and on
  unseen cities ($105.17 against $124.01). Its predictions are a median 1.24% higher
  (`alternative_without_market_index_vs_final.csv`). Which of the two is right for Nov-Dec is
  a judgement the tests cannot settle.

## 6. How far to trust the score

- **It is optimistic.** It is the best of 186 configurations, many within the tests' noise of
  each other. Choosing on any two forward tests and scoring on the third puts the pick 109th,
  118th and 70th of 126 eligible configurations on the held-out test
  (`selection_leave_one_test_out.csv`). The tests disagree about what works, so part of the
  winner's lead will not repeat.
- **No test period looks like Nov-Dec on every input.** The same classifier, run for each test
  period against Nov-Dec, separates them with AUC 1.000 (May-June), 0.936 (July-August) and
  1.000 (September-October) (`shift_check_by_test_period.csv`).
- **The mix of lanes.** Nov-Dec has fewer never-seen lanes between seen cities (3.38%) than
  the tests (17.94%, 10.23%, 6.06%), but 12.06% of its loads touch an unseen city. Weighting
  each group's error to Nov-Dec's mix gives an expected MAE of $103.29 (all rows) and $49.09
  (suspect prices excluded): about the same as the forward-test average, because the final
  model's error differs little between groups (`expected_nov_dec_mae.csv`). This adjusts for
  lanes only, not for the two points above.
- **Where the error comes from.** On September-October, removing the day-level part of the
  error (whole days priced too high or too low) would bring the MAE without suspect prices
  from $58.12 to $31.95. Most of that day-level part is the 2.2% under-prediction above
  (`error_decomposition.csv`).

## 7. December chart

The chart rows have no coordinates, `market_index` or `quote_signal`. Coordinates for
Lexington and Fort Wayne come from the labelled data; each date's `market_index` and
`quote_signal` is the mean over that date's validation loads
(`december_predictions_and_fills.csv`). The chart's predictions range from $809.10 to
$844.05. They follow `market_index`'s weekly cycle (highest on Thursdays) and rise in the
last 7 days with the quarter-end marker. For example, 25 December is $844.05, against $833.07
with the marker off. Across the 1,389 validation loads of those days the marker raises
predictions by 2.20% on average (1.09% to 4.44%), in line with the 1.75% to 2.74% measured
at the labelled quarter ends (`check_quarter_end_marker_in_december.csv`). Without
`market_index`'s level, the chart would range from $827.81 to $846.62.

## 8. Limitations

- **market_index and the score's optimism** (sections 5 and 6).
- **Holidays.** Thanksgiving and Christmas are not in the labelled data, so no holiday effect
  is modelled; the quarter-end marker raises the week of Christmas, which may not hold.
- **Ideas tried and not adopted** are in `extra_checks.csv`. They include other boosting
  settings, lane indicators in the linear model, a whole-month quarter-end ramp and
  `market_index` relative to its 28- or 56-day level.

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
  experiments.py           the configuration grid, the choice rule, the ensemble
  final.py                 final training, validation and December predictions
  data_quality.py          measurements of the data problems and the evidence for the choices
  shift.py                 how different the Nov-Dec inputs are
  figures.py, report.py    figures and results/RESULTS.md
tests/                     pytest: cleaning rules, inputs, leakage, output files
data/                      Spotter's data (december_chart_inputs.csv is filled in place)
results/                   every table as CSV, plus RESULTS.md and run_log.txt
figures/                   figures for the report
scorer_results/            Spotter's December chart
```
