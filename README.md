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
| Forward 1 | Jan to Apr | May to Jun | $121.48 | $68.01 | 2.72% | $206.26 |
| Forward 2 | Jan to Jun | Jul to Aug | $113.34 | $61.63 | 2.69% | $138.63 |
| Forward 3 | Jan to Aug | Sep to Oct | $90.47 | $34.40 | 1.53% | $135.77 |
| **Average of the three** | | | **$108.43** | **$54.68** | **2.31%** | **$160.22** |
| Unseen cities | Jan to Aug, 8 cities removed | Sep to Oct loads touching them | $96.28 | $37.42 | 1.68% | $141.13 |

About 1.4% of the labelled prices look corrupted (around 3.3 times, or 0.3 times, the usual
rate for their lane). No model can predict those, and they dominate the all-rows figures, so
every metric is reported both ways. No test row is ever left out of prediction; the second
figure only leaves the suspect prices out of the average. The baseline predicts each lane's
median rate per mile times the distance.

**Chosen configuration:** gradient boosting on log price, trained without the suspect prices,
with these inputs: distance, equipment, weight (with flags for missing and capped weights),
pickup and delivery coordinates, day of week, `quote_signal`, a marker for January and
February, and a marker for the last 7 days of each quarter. It uses no time trend and no
`market_index`.

## Setup and run

Python 3.12 (tested with 3.12.10 on Windows 11). From the repository root:

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows; on macOS or Linux: source .venv/bin/activate
python -m pip install -r requirements.txt

python run_pipeline.py            # 30 to 50 minutes: all tests, the choice, predictions, results, figures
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

Source: `results/data_quality_cleaning_counts.csv`. No validation row is dropped.

- **Suspect prices separate cleanly.** Rate per mile is compared with the median of the same
  lane and equipment (falling back to the lane, then to equipment and distance band). No load
  has a ratio between 0.5 and 0.8 or between 1.3 and 2.0; the unflagged loads sit between
  0.807 and 1.219, the flagged ones have medians of 3.341 and 0.288. They are spread evenly
  over equipment, months, distances and weights, and over 602 lanes, which is how data errors
  behave (`data_quality_suspect_*.csv`, `figures/suspect_prices.png`).
- **The long distances are real.** The 111 loads over 1.6 times the straight line are short
  trips (median 50.9 straight-line miles, against 806.9 for all loads) whose coordinates are
  imprecise relative to the trip. Every load's distance is within 0.759 to 1.283 of its lane's
  median distance, and where a load's distance is more than 5% off its lane's median, its
  price moves with it (slope 0.668 in logs, 1,455 loads). So distances are kept as recorded
  (`data_quality_distance_evidence.csv`, `figures/distance_check.png`); the rule that would
  have replaced them changes the average MAE by under $1 (`decision_distance_rule.csv`).
- **Negative weights mirror the normal weight distribution**, so the sign is the error
  (`figures/weight_problems.png`).

## 2. How the model is tested

- **Three forward tests** (table above) are used to choose. Each trains only on months before
  its test months.
- **An unseen-city test** is reported but never used to choose. Validation has 8 cities that
  never appear in the labelled data, so 8 labelled cities (seed 42: Bakersfield, Hartford,
  Memphis, New York, San Antonio, Toledo, Tulsa, Washington) are removed completely from
  training, and the test keeps only September to October loads touching them.
- **Everything learned from data** (repair values, lane medians, suspect-price references,
  scalers, encodings, model weights) is fitted on the training part of each test only.
  `tests/test_leakage.py` fails if a single test-period row reaches training in any of the
  four tests.
- **Metrics:** MAE, MAPE and RMSE, each on all test rows and without suspect prices. MAE
  decides when they disagree.

## 3. How the configuration is chosen

A configuration is a model, a treatment of suspect prices and a set of optional inputs.

1. **Lowest average MAE** (all test rows) over the three forward tests leads.
2. **Close means simpler.** Two configurations are close when the 95% interval of the
   difference in their average MAE contains zero. The interval comes from a paired bootstrap
   that resamples whole days inside each test, because loads on the same day share market
   conditions. The contenders are the leader and every configuration close to it. A
   contender that another contender measurably beats is dropped, and the simplest remaining
   one wins: model first (baseline, linear, gradient boosting, linear plus boosting), then
   fewer optional inputs, then treatment (keep, drop, robust).

204 configurations were compared in all (`results/selection.csv`):
- **Stage 1:** 4 models × 3 treatments × every combination of time trend, `market_index` and
  `quote_signal`.
- **Stage 2:** three newer inputs in every combination, added to two starting points.
- **Stage 3:** configurations that the decision tables ran.

The leader averaged $106.03. Five configurations were close to it, between $108.23 and $108.61,
and one of those was measurably beaten by another. Of the remaining contenders, the rule picks
the simplest, which averages $108.43. The tests cannot separate it from the leader.

## 4. What the tests showed

Each comparison holds the other choices at the chosen configuration; differences are in
average MAE with their 95% interval (`results/decision_*.csv`).

- **Models.** Gradient boosting $108.43, linear plus boosting $108.31 (−$0.12, −1.06 to 0.89:
  close, so the simpler one is kept), linear regression $119.28, baseline $160.22.
- **Suspect prices.** Dropping them from training $108.43, a robust loss $110.53 (+$2.10, 1.43
  to 2.73), keeping them $126.89.
- **Time trend.** Adding a linear time trend to the chosen model makes the average worse in
  all four combinations with `market_index` and `quote_signal`, by $8.00 to $21.38. A trend
  helps the May-June test (prices rose from January into June) and fails the July-August test
  (they fell back): with the trend alone, $112.34 in May-June and $172.07 in July-August,
  against $121.48 and $113.34 without it.
- **market_index.** Its level is closely tied to the price level (correlation of daily means
  0.70; 0.77 within each month), but the link does not hold across tests. Instead of
  `quote_signal` it gives a similar average ($108.34, close) but is the worst of the two on
  September-October ($117.27 against $90.47) and on unseen cities ($131.20 against $96.28).
- **market_index daily movement.** Each date's mean index minus a 7-day mean of daily means
  keeps the day-to-day movement and removes the level. It was tested both trailing (the date
  and the 6 before, always a full window for November and December) and centred (3 before
  and 3 after, which lacks a full window for 29 to 31 December). Its correlation with daily
  price is 0.22 (trailing) and 0.27 (centred), but −0.02 and 0.03 once price's own weekday
  average is removed: beyond the weekly cycle its daily movement shows no link with price.
  Added to models that already have the day of week, it raised the average MAE in all 12
  combinations tested, by $3.40 to $9.77 against the same inputs without it (pairs of rows in
  `decision_newer_inputs.csv`; correlations in `data_quality_market_index_daily.csv`).
- **quote_signal.** It improves the average: dropping it from the chosen configuration costs
  $8.76 (7.21 to 10.33). Its link to price changes sign from month to month (within-day correlation
  +0.20 in January, −0.12 in April, +0.28 in September, −0.21 in October;
  `figures/quote_signal_by_month.png`), and in November and December its spread looks like
  August's, the month it had no link to price. That is a risk for the final predictions
  that the tests cannot measure.
- **Early-year marker.** Prices sat lower in January and February: the monthly mean of each
  load's rate over its lane's usual rate was 0.955 and 0.967, against 0.991 to 1.043 from
  March to October (`data_quality_market_inputs_by_month.csv`). A January-February indicator
  lets the model learn that level separately, so later months are predicted at the level
  from March on. It lowers the average MAE from $115.03 to $108.43. On the September-October
  test the mean log error is +0.57%, against −0.78% for the configuration chosen before the
  May-June test existed, which had no optional inputs (`error_decomposition.csv`). A ramp
  form (1 on 1 January falling to 0 on 1 March) did about as well ($108.61).
- **Quarter-end marker.** Prices rose 2.74%, 2.13% and 1.75% in the last 7 days of March,
  June and September against the rest of the month, then fell back
  (`data_quality_quarter_end.csv`). A marker for those days improves the average by $0.59,
  which is inside the noise (−1.68 to 0.47). A wider marker, a ramp over the whole last
  month of each quarter, helped May-June but hurt the other two tests, and raised the average
  from $131.80 to $135.97 for linear plus boosting without other optional inputs
  (`extra_checks.csv`).

## 5. Final model and December chart

The chosen configuration is retrained on all 48,000 labelled loads (677 suspect prices
dropped) and predicts all 12,000 validation loads. The December chart rows have no
coordinates, `market_index` or `quote_signal`. Coordinates for Lexington and Fort Wayne come
from the labelled data. Each date's `quote_signal` (and `market_index`, recorded but not used)
is the mean over that date's validation loads (`results/december_predictions_and_fills.csv`).

The chart's predictions range from $810.60 to $827.61. Most of the shape is the weekly
cycle, highest on Thursdays. The quarter-end marker covers 25 to 31 December. **On this
lane it lowers the predictions** (for example 25 December $821.31, $827.61 without the
marker), while across all 1,389 validation loads of those days it raises them by 1.23% on
average (from −1.67% to +8.84%; `check_quarter_end_marker_in_december.csv`). In the labelled
quarters, the last week was higher for all loads. For the same model without `quote_signal`,
the marker raises the chart's last week by 1.24% (`extra_checks_december_marker.csv`).

Check against recent prices (`check_rate_per_mile_by_equipment.csv`): median predicted rate
per mile for November and December is 2.066 (Dry Van), 2.218 (Flatbed) and 2.292 (Reefer),
against 2.051, 2.239 and 2.318 actually paid in September and October.

## 6. Where the error comes from

On the September-October test, the log error of the chosen configuration (suspect prices
excluded) has a standard deviation of 0.0191, of which 0.0060 is the day-level part: whole
days priced too high or too low. With a perfect daily price level, its MAE would fall only
from $34.40 to $30.55. For the configuration chosen before the May-June test was added
(linear plus boosting, no optional inputs) the same figures are 0.0217, 0.0092, and $41.88 to
$36.39. Most of the remaining error is load-to-load variation within a day, not the market
level (`error_decomposition.csv`).

## 7. Limitations

- **The choice is fragile.** Six configurations are within the tests' noise of each other;
  a different but equally reasonable rule could pick another of them. Their average MAEs
  span $106.03 to $108.61.
- **The price level after October is unknown to the model.** It has no trend; it predicts
  November and December at the level the inputs suggest. On the May-June test it predicted
  1.80% (May) and 3.27% (June) too low (`error_by_test_month.csv`).
- **quote_signal and the quarter-end marker** carry the risks described in sections 4 and 5.
- **Holidays.** Thanksgiving and Christmas are not in the labelled data, so no holiday effect
  is modelled.

## Repository layout

```
run_pipeline.py            one command from raw data to predictions, results and figures
extra_checks.py            ideas tried and not adopted, with their numbers
score.py                   Spotter's scorer, unchanged
freight_rates/
  config.py                paths, seed, tests, every threshold and setting
  data.py                  loading, straight-line distance, period helpers
  cleaning.py              input repairs, market_index daily deviation, suspect-price rule
  features.py              model inputs, including the optional ones
  models.py                the four models and the pipeline that wraps cleaning around them
  evaluation.py            splits, metrics, day-block bootstrap, error split
  experiments.py           the configuration grid and the choice rule
  final.py                 final training, validation and December predictions
  data_quality.py          measurements of the data problems
  figures.py, report.py    figures and results/RESULTS.md
tests/                     pytest: cleaning rules, inputs, leakage, output files
data/                      Spotter's data (december_chart_inputs.csv is filled in place)
results/                   every table as CSV, plus RESULTS.md and run_log.txt
figures/                   figures for the report
scorer_results/            Spotter's December chart
```
