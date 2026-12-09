# Freight rate prediction

Predicts the posted rate (in dollars) of a truckload from its lane, distance, equipment,
weight and date. Built for Spotter's Machine Learning Engineer assessment: trained on
48,000 labelled loads from January to October 2025, it predicts 12,000 loads from
November and December 2025 and the 31 fixed December rows behind Spotter's chart.

## Results at a glance

| Test | Train on | Test on | MAE, all rows | MAE, suspect prices excluded | MAPE, suspect prices excluded |
|---|---|---|---|---|---|
| Main | Jan to Aug | Sep to Oct | $97.90 | $41.88 | 1.78% |
| Stability | Jan to Jun | Jul to Aug | $103.26 | $51.30 | 2.12% |
| Unseen cities | Jan to Aug, 8 cities removed | Sep to Oct loads touching them | $104.97 | $46.16 | 1.93% |
| Baseline (lane median), main test | Jan to Aug | Sep to Oct | $135.77 | $80.28 | 3.42% |

About 1.4% of labelled prices look corrupted (3 to 4 times, or a quarter of, the usual
rate for the lane). No model can predict those, and they dominate the all-rows numbers,
so every metric is reported both ways. No test row is ever removed from prediction.

Chosen model: a linear regression on log price followed by gradient boosting on what it
leaves unexplained, trained without the suspect prices, using distance, equipment,
weight, location and day of week. It does not use a time trend, `market_index` or
`quote_signal`: each of them made the tests worse (see below).

Full tables: [results/RESULTS.md](results/RESULTS.md).

## Setup and run

Python 3.12 (tested with 3.12.10 on Windows 11). From the repository root:

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows; on macOS or Linux: source .venv/bin/activate
python -m pip install -r requirements.txt

python run_pipeline.py            # about 20 minutes: all tests, the choice, predictions, results, figures
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
python -m pytest                  # cleaning rules, leakage checks, output files
python extra_checks.py            # optional, about 5 minutes: the ideas tried and not adopted
```

`run_pipeline.py` writes `validation_predictions.csv` (12,000 rows, `load_id,predicted_rate`)
and fills `data/december_chart_inputs.csv` in place, as Spotter's instructions ask.
`score.py` is Spotter's file, unchanged (SHA-256 `f73af4f3...68634`); it checks both
files and draws `scorer_results/candidate_december.png`. Every random step uses seed 42,
so a re-run gives the same predictions.

## How it works

### 1. Data problems and what is done about them

| Problem | Labelled rows | Validation rows | Treatment |
|---|---|---|---|
| Suspect price (rate per mile above 2 or below 0.5 times the lane's usual rate) | 677 (1.41%) | not applicable | Dropped from training (tested against keeping them and a robust loss); kept in every test |
| Weight missing | 300 | 165 | Filled with the equipment's median weight, flagged |
| Weight negative | 292 | 145 | Sign flipped (the values mirror the normal distribution), flagged |
| Weight exactly 47,500 lb (after the sign flip) | 1,204 | 301 | Kept, flagged as capped |
| market_index missing | 374 | 249 | Filled with the same date's mean (inputs only, never prices) |
| Distance over 1.6 times the straight line | 111 | 34 | Kept: these are short lanes with imprecise coordinates, and their prices follow the recorded distance |

No row is dropped from the validation set, and no test row is dropped when scoring.
The suspect prices separate cleanly: no load has a ratio between 0.5 and 0.8 or between
1.3 and 2.0 of its lane's usual rate (`figures/suspect_prices.png`), and they are spread
evenly over equipment, months, distances and weights, which is how data errors behave.

### 2. Tests

The task is to predict the two months after the labelled data, so every test trains on
earlier months and tests on later ones. A random split would put loads from the same
days on both sides and overstate accuracy.

* **Main test**: train January to August, test September to October.
* **Stability test**: train January to June, test July to August.
* **Unseen-city test**: the validation set has 8 cities that never appear in the labelled
  data. Eight labelled cities (chosen with seed 42) are removed completely from training,
  and the test keeps only September to October loads touching them.

Everything learned from data (repair values, lane medians, suspect-price references,
scalers, encodings, model weights) is fitted on the training part of each test only;
`tests/test_leakage.py` fails if a single test-period row reaches training.

Metrics: MAE, MAPE and RMSE, each on all test rows and on rows without suspect prices.
When they disagree, MAE decides.

### 3. Models and choices

74 configurations: four models (lane-median baseline, linear regression on log price,
gradient boosting, linear plus boosting), three treatments of suspect prices (drop, robust
loss, keep) and every combination of a time trend, `market_index` and `quote_signal`.

The choice uses both time-based tests:

1. **The stability test vetoes.** A configuration is eligible only if it is not clearly
   worse than the best one on the stability test (95% bootstrap interval, resampling
   whole days).
2. **The main test ranks** the eligible ones by MAE.
3. **Close means simpler.** If a simpler configuration is within the bootstrap interval
   of the leader, the simpler one wins.

What the tests showed (MAE on main-test rows without suspect prices; full tables in
`results/RESULTS.md`):

* **Model**: linear plus boosting $41.88, boosting $43.42, linear $47.75, baseline $80.28.
  The gaps are larger than the bootstrap interval, so the most accurate one is kept.
* **Suspect prices**: dropping them $41.88, robust loss $42.07 (too close to call, so the
  simpler drop wins), keeping them $55.82.
* **Time trend**: every configuration with a linear time trend collapses on the stability
  test ($94 to $207, against $51 without). Prices rose from January to June and fell back
  in July and August; a trend learned on the rise carries it into months that fell.
* **market_index**: without a trend it makes the main test much worse ($118.02). With a
  trend it partly cancels the trend's error ($95.35 down to $52.40), but the pair is still
  worse than using neither ($41.88). Its month-to-month swings (0.93 in January, 1.30 in
  May, 0.89 in September) are far larger than the swings in price, and the weekly cycle it
  carries is already captured by the day of week.
* **quote_signal**: improves the main test ($33.76) but makes the stability test worse
  ($70.38 against $51.30), so the stability check vetoes it. Its link to price changes
  sign from month to month (`figures/quote_signal_by_month.png`), and in November and
  December its distribution looks like August's, the month it had no link to price.

### 4. Final model and December chart

The chosen configuration is retrained on all 48,000 labelled loads (677 suspect prices
dropped) and predicts all 12,000 validation loads. The December chart rows have no
coordinates, `market_index` or `quote_signal`; coordinates for Lexington and Fort Wayne
come from the labelled data, and each date's mean `market_index` and `quote_signal` over
the validation loads of that date is recorded (`results/december_predictions_and_fills.csv`),
though the chosen model uses neither. The December predictions range from $818.41 to
$836.39 and follow the weekly cycle (highest on Thursdays, lowest on Sundays).

## Repository layout

```
run_pipeline.py            one command from raw data to predictions, results and figures
extra_checks.py            ideas tried and not adopted, with their numbers
score.py                   Spotter's scorer, unchanged
freight_rates/
  config.py                paths, seed, every threshold and setting
  data.py                  loading, straight-line distance, period helpers
  cleaning.py              input repairs and the suspect-price rule
  features.py              model inputs
  models.py                the four models and the pipeline that wraps cleaning around them
  evaluation.py            time-based splits, metrics, bootstrap
  experiments.py           the configuration grid and the choice rule
  final.py                 final training, validation and December predictions
  data_quality.py          measurements of the data problems
  figures.py, report.py    figures and results/RESULTS.md
tests/                     pytest: cleaning rules, leakage, output files
data/                      Spotter's data (december_chart_inputs.csv is filled in place)
results/                   every table as CSV, plus RESULTS.md and run_log.txt
figures/                   figures for the report
scorer_results/            Spotter's December chart
```

## Limitations

* The chosen model has no information about where prices are heading after October. It
  predicts November and December at the average level of January to October, adjusted
  for day of week. On the main test that level was 0.6% to 0.9% below actual prices.
* Prices climbed 2% to 4% through the last month of each labelled quarter (March, June,
  September). If December follows that pattern, late-December prices will be higher than
  predicted. A calendar input for it made both tests worse (`results/extra_checks.csv`),
  so it is not used.
* Thanksgiving and Christmas are not in the labelled data, so no holiday effect is modelled.
