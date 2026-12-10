# Results

Produced by `python run_pipeline.py` on 2026-12-10 with Python 3.12.10, numpy 2.5.5, pandas 2.3.3, scikit-learn 1.9.1, scipy 1.18.1, matplotlib 3.11.2, seed 42. Every table here is also a CSV file in this folder.

Terms used throughout:

- **MAE, MAPE, RMSE**: mean absolute error in dollars, mean absolute percentage error, root mean squared error in dollars, between predicted and posted rate.
- **All rows / no suspect**: every metric is computed twice, on all test rows and on test rows whose price is not suspect (about 1.4% of prices look corrupted, see Data problems). No test row is ever dropped from prediction; the second figure only leaves the suspect prices out of the average.
- **Forward tests**: train on earlier months, test on the two months after. **Avg** = the plain average over the three forward tests, which is what the choice rule uses.
- **Diff** columns: a configuration's average MAE minus another's, with the 95% interval of a paired bootstrap that resamples whole days inside each test (2,000 rounds).

## Final configuration

- **ensemble | 6 members | gbm | drop | no_trend+market_index+market_dev_trailing+early_year_ramp+quarter_end+lane_history+recency180; gbm | drop | no_trend+market_index+market_dev_trailing+early_year_ramp+quarter_end+quote_within_day+recency180; gbm | drop | no_trend+market_index+market_dev_trailing+early_year_ramp+quarter_end+recency180; linear_gbm | drop | no_trend+market_index+market_dev_trailing+early_year_jan_feb+quarter_end+quote_within_day; linear_gbm | drop | no_trend+market_index+market_dev_trailing+early_year_jan_feb+quote_within_day; linear_gbm | drop | no_trend+market_index+market_dev_trailing+early_year_ramp+quarter_end+lane_history+recency180**
- Inputs: average of [gbm | drop | no_trend+market_index+market_dev_trailing+early_year_ramp+quarter_end+lane_history+recency180: log distance, equipment, weight, weight missing flag, weight capped flag, pickup and delivery coordinates, day of week, market_index, market_index daily deviation (trailing 7 days), early-year marker (ramp), quarter-end marker (last 7 days), lane and city history, recency weighting (half-life 180 days)]; [gbm | drop | no_trend+market_index+market_dev_trailing+early_year_ramp+quarter_end+quote_within_day+recency180: log distance, equipment, weight, weight missing flag, weight capped flag, pickup and delivery coordinates, day of week, market_index, market_index daily deviation (trailing 7 days), early-year marker (ramp), quarter-end marker (last 7 days), quote_signal within-day, recency weighting (half-life 180 days)]; [gbm | drop | no_trend+market_index+market_dev_trailing+early_year_ramp+quarter_end+recency180: log distance, equipment, weight, weight missing flag, weight capped flag, pickup and delivery coordinates, day of week, market_index, market_index daily deviation (trailing 7 days), early-year marker (ramp), quarter-end marker (last 7 days), recency weighting (half-life 180 days)]; [linear_gbm | drop | no_trend+market_index+market_dev_trailing+early_year_jan_feb+quarter_end+quote_within_day: log distance, equipment, weight, weight missing flag, weight capped flag, pickup and delivery coordinates, day of week, pickup city, delivery city (linear part), market_index, market_index daily deviation (trailing 7 days), early-year marker (jan_feb), quarter-end marker (last 7 days), quote_signal within-day]; [linear_gbm | drop | no_trend+market_index+market_dev_trailing+early_year_jan_feb+quote_within_day: log distance, equipment, weight, weight missing flag, weight capped flag, pickup and delivery coordinates, day of week, pickup city, delivery city (linear part), market_index, market_index daily deviation (trailing 7 days), early-year marker (jan_feb), quote_signal within-day]; [linear_gbm | drop | no_trend+market_index+market_dev_trailing+early_year_ramp+quarter_end+lane_history+recency180: log distance, equipment, weight, weight missing flag, weight capped flag, pickup and delivery coordinates, day of week, pickup city, delivery city (linear part), market_index, market_index daily deviation (trailing 7 days), early-year marker (ramp), quarter-end marker (last 7 days), lane and city history, recency weighting (half-life 180 days)].
- Rule steps 1 to 3 chose gbm | drop | no_trend+market_index+market_dev_trailing+early_year_ramp+quarter_end+recency180; after each input earned its place: gbm | drop | no_trend+market_index+market_dev_trailing+early_year_ramp+quarter_end+recency180.
- Final training: 48,000 labelled loads, 677 with suspect prices, 47,323 used by the model.
- 186 configurations in the pool: stage 1 50, stage 2 100, stage 4 8, stage 3 (run by the decision tables and by step 4) 28.
- **The final score is optimistic.** It is the best of many configurations whose scores differ by less than the tests' noise, so part of its lead is luck that will not repeat on new data (the winner's curse). The expected Nov-Dec error below adjusts for the lane mix, not for this.

## Headline numbers

|  | configuration | May-Jun MAE | Jul-Aug MAE | Sep-Oct MAE | Average MAE | Average MAE (no suspect) | Average MAPE % (no suspect) | Unseen cities MAE | Unseen cities MAE (no suspect) |
|---|---|---|---|---|---|---|---|---|---|
| final | average of 6 contenders (ensemble.csv) | 105.26 | 90.33 | 113.91 | 103.16 | 49.27 | 2.08 | 124.01 | 65.56 |
| baseline | baseline | drop | no_trend | 206.26 | 138.63 | 135.77 | 160.22 | 107.04 | 4.47 | 141.13 | 82.75 |
| best with a time trend | gbm | drop | trend+market_index | 114.02 | 159.11 | 112.80 | 128.64 | 75.09 | 3.16 | 125.62 | 67.24 |
| Brief 2 choice (raw quote_signal) | gbm | drop | no_trend+quote_signal+early_year_jan_feb+quarter_end | 121.48 | 113.34 | 90.47 | 108.43 | 54.68 | 2.31 | 96.28 | 37.42 |
| Brief 1 choice | linear_gbm | drop | no_trend | 194.25 | 103.26 | 97.90 | 131.80 | 78.25 | 3.19 | 104.97 | 46.16 |
| single configuration (step 4) | gbm | drop | no_trend+market_index+market_dev_trailing+early_year_ramp+quarter_end+recency180 | 112.39 | 92.73 | 111.86 | 105.66 | 51.78 | 2.20 | 124.95 | 66.50 |
| without market_index level (same rule) | linear_gbm | drop | no_trend+early_year_jan_feb | 144.85 | 108.00 | 97.77 | 116.87 | 63.15 | 2.59 | 105.17 | 46.42 |

## Expected Nov-Dec error, re-weighted to its mix of lanes

Each test row is put in one of four groups by how often its lane and equipment, and its cities, appear in that test's training rows; Nov-Dec rows are grouped against all labelled rows. Shares of rows (%) (lane_mix_shares_pct.csv):

| rows | lane and equipment seen 5+ times | lane and equipment seen 1-4 times | lane and equipment never seen, both cities seen | touches a city never seen |
|---|---|---|---|---|
| may_jun | 17.89 | 64.17 | 17.94 | 0.00 |
| jul_aug | 34.70 | 55.07 | 10.23 | 0.00 |
| sep_oct | 47.91 | 46.04 | 6.06 | 0.00 |
| unseen_city | 0.00 | 0.00 | 0.00 | 100.00 |
| Nov-Dec against all labelled | 49.71 | 34.86 | 3.38 | 12.06 |

MAE of the final configuration by group and test (error_by_lane_mix.csv):

| test | lane_mix | rows | MAE_all | MAE_clean |
|---|---|---|---|---|
| may_jun | lane and equipment seen 5+ times | 1,735 | 79.93 | 41.68 |
| may_jun | lane and equipment seen 1-4 times | 6,222 | 111.46 | 52.42 |
| may_jun | lane and equipment never seen, both cities seen | 1,739 | 108.31 | 58.20 |
| jul_aug | lane and equipment seen 5+ times | 3,356 | 102.35 | 34.36 |
| jul_aug | lane and equipment seen 1-4 times | 5,326 | 86.12 | 39.72 |
| jul_aug | lane and equipment never seen, both cities seen | 989 | 72.26 | 42.52 |
| sep_oct | lane and equipment seen 5+ times | 4,562 | 108.07 | 52.45 |
| sep_oct | lane and equipment seen 1-4 times | 4,384 | 120.46 | 62.86 |
| sep_oct | lane and equipment never seen, both cities seen | 577 | 110.26 | 66.91 |
| unseen_city | touches a city never seen | 2,516 | 124.01 | 65.56 |

Expected Nov-Dec MAE = sum over groups of (Nov-Dec share x the group's MAE), where a group's MAE is the plain mean over the forward tests that contain it; "touches a city never seen" occurs only in the unseen-city test, so its MAE comes from there. "forward_test_average" is the same model's plain average over the three forward tests, for comparison (expected_nov_dec_mae.csv):

| metric | lane and equipment seen 5+ times (MAE) | lane and equipment seen 1-4 times (MAE) | lane and equipment never seen, both cities seen (MAE) | touches a city never seen (MAE) | expected_nov_dec | forward_test_average |
|---|---|---|---|---|---|---|
| MAE_all | 96.78 | 106.01 | 96.94 | 124.01 | 103.29 | 103.16 |
| MAE_clean | 42.83 | 51.67 | 55.88 | 65.56 | 49.09 | 49.27 |

## Tests

| test | description | train_period | test_period | train_rows | test_rows | used_to_choose | held_out_cities |
|---|---|---|---|---|---|---|---|
| may_jun | Jan-Apr to May-Jun | 2025-01-01 to 2025-04-30 | 2025-05-01 to 2025-06-30 | 19,110 | 9,696 | yes |  |
| jul_aug | Jan-Jun to Jul-Aug | 2025-01-01 to 2025-06-30 | 2025-07-01 to 2025-08-31 | 28,806 | 9,671 | yes |  |
| sep_oct | Jan-Aug to Sep-Oct | 2025-01-01 to 2025-08-31 | 2025-09-01 to 2025-10-31 | 38,477 | 9,523 | yes |  |
| unseen_city | Unseen cities (Jan-Aug to Sep-Oct) | 2025-01-01 to 2025-08-31 | 2025-09-01 to 2025-10-31 | 28,431 | 2,516 |  | Bakersfield, Hartford, Memphis, New York, San Antonio, Toledo, Tulsa, Washington |

Held-out cities in the unseen-city test (seed 42): Bakersfield, Hartford, Memphis, New York, San Antonio, Toledo, Tulsa, Washington. Everything a model learns (repair values, lane medians, suspect-price references, history encodings, scalers, encodings, weights) is fitted on the training part of each test only.

## How the configuration was chosen

1. **Pool**: every configuration run. Raw quote_signal is run as evidence and is not eligible: its daily level rises with the price in the last month of every labelled quarter and is flat in Nov-Dec (evidence_quote_signal.csv), so a gain measured through it may not carry over. Its within-day part is eligible.
2. **Lowest average MAE** on all test rows over the three forward tests, with equal weight, leads.
3. **Close means simpler.** Two configurations are close when the 95% interval of the difference in their average MAE contains zero. The contenders are the leader and every eligible configuration close to it; a contender that another contender beats (interval entirely above zero) is out. The simplest remaining contender wins: model first (baseline, linear, gbm, linear_gbm), then fewer optional inputs, then treatment (keep, drop, robust), then lower average MAE.
4. **Each input earns its place.** Each optional input of the winner is removed in turn, the others held. If removing one does not measurably worsen the average (interval contains zero), the one whose removal costs least is dropped, and the step repeats until every remaining input is measurably useful.
5. **Averaging.** The average of the contenders' predictions counts as one more configuration, more complex than any single one; it replaces the result of step 4 only if it measurably beats it.
6. The unseen-city test is reported and never used to choose. Steps 1 to 4 repeat until no new configuration is run.

Top 15 of 186 by average MAE (all of them in selection.csv):

| stage | model | treatment | features | eligible | may_jun_MAE | jul_aug_MAE | sep_oct_MAE | average_MAE | diff_vs_leader | ci_low | ci_high | close_to_leader | beaten_by_a_contender | chosen |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | linear_gbm | drop | no_trend+market_index+quote_signal+market_dev_trailing+early_year_jan_feb+quarter_end |  | 96.89 | 97.97 | 115.44 | 103.43 | -2.01 | -3.46 | -0.62 |  |  |  |
| 2 | linear_gbm | drop | no_trend+market_index+quote_signal+market_dev_trailing+early_year_jan_feb |  | 96.68 | 98.61 | 117.78 | 104.35 | -1.09 | -3.06 | 0.82 |  |  |  |
| 2 | linear_gbm | drop | no_trend+market_index+quote_signal+market_dev_trailing+early_year_ramp+quarter_end |  | 96.10 | 101.04 | 118.53 | 105.22 | -0.22 | -1.91 | 1.47 |  |  |  |
| 2 | linear_gbm | drop | no_trend+market_index+quote_signal+early_year_jan_feb+quarter_end |  | 94.72 | 101.65 | 119.72 | 105.36 | -0.08 | -1.63 | 1.47 |  |  |  |
| 4 | gbm | drop | no_trend+market_index+market_dev_trailing+early_year_ramp+quarter_end+lane_history+recency180 | yes | 112.38 | 92.62 | 111.33 | 105.44 | 0.00 | 0.00 | 0.00 | yes |  |  |
| 2 | linear_gbm | drop | no_trend+market_index+market_dev_trailing+early_year_jan_feb+quarter_end+quote_within_day | yes | 102.28 | 94.95 | 119.49 | 105.57 | 0.13 | -1.06 | 1.32 | yes |  |  |
| 4 | linear_gbm | drop | no_trend+market_index+market_dev_trailing+early_year_ramp+quarter_end+lane_history+recency180 | yes | 104.21 | 97.27 | 115.27 | 105.58 | 0.14 | -1.11 | 1.32 | yes |  |  |
| 4 | gbm | drop | no_trend+market_index+market_dev_trailing+early_year_ramp+quarter_end+recency180 | yes | 112.39 | 92.73 | 111.86 | 105.66 | 0.22 | -0.02 | 0.44 | yes |  | yes |
| 3 | gbm | drop | no_trend+market_index+market_dev_trailing+early_year_ramp+quarter_end+lane_history+recency365 | yes | 112.07 | 93.28 | 111.87 | 105.74 | 0.30 | 0.07 | 0.52 |  |  |  |
| 4 | gbm | drop | no_trend+market_index+market_dev_trailing+early_year_ramp+quarter_end+lane_history | yes | 112.51 | 92.48 | 112.58 | 105.86 | 0.41 | 0.16 | 0.68 |  |  |  |
| 4 | gbm | drop | no_trend+market_index+market_dev_trailing+early_year_ramp+quarter_end+recency365 | yes | 112.36 | 92.86 | 112.38 | 105.87 | 0.42 | 0.21 | 0.65 |  |  |  |
| 2 | gbm | drop | no_trend+market_index+quote_signal+market_dev_trailing+early_year_ramp+quarter_end |  | 105.33 | 104.61 | 107.80 | 105.91 | 0.47 | -1.17 | 2.11 |  |  |  |
| 2 | linear_gbm | drop | no_trend+market_index+quote_signal+market_dev_trailing+early_year_ramp |  | 95.68 | 100.88 | 121.43 | 105.99 | 0.55 | -1.63 | 2.56 |  |  |  |
| 2 | gbm | drop | no_trend+market_index+market_dev_trailing+early_year_ramp+quarter_end | yes | 112.76 | 92.96 | 112.35 | 106.03 | 0.58 | 0.28 | 0.89 |  |  |  |
| 3 | gbm | drop | no_trend+market_index+quote_signal+market_dev_trailing+early_year_ramp+quarter_end+recency180 |  | 106.62 | 102.53 | 109.38 | 106.18 | 0.73 | -0.78 | 2.27 |  |  |  |

### Step 4: each input earns its place (earn_its_place.csv)

| step | from | remove | average_MAE_with | average_MAE_without | cost_of_removing | ci_low | ci_high | measurably_useful | dropped |
|---|---|---|---|---|---|---|---|---|---|
| 1 | gbm | drop | no_trend+market_index+market_dev_trailing+early_year_ramp+quarter_end+recency180 | market_index | 105.66 | 132.14 | 26.48 | 22.24 | 30.74 | yes |  |
| 1 | gbm | drop | no_trend+market_index+market_dev_trailing+early_year_ramp+quarter_end+recency180 | market_deviation | 105.66 | 106.74 | 1.08 | 0.40 | 1.71 | yes |  |
| 1 | gbm | drop | no_trend+market_index+market_dev_trailing+early_year_ramp+quarter_end+recency180 | early_year | 105.66 | 115.11 | 9.45 | 7.96 | 10.97 | yes |  |
| 1 | gbm | drop | no_trend+market_index+market_dev_trailing+early_year_ramp+quarter_end+recency180 | quarter_end | 105.66 | 109.94 | 4.28 | 2.29 | 6.39 | yes |  |
| 1 | gbm | drop | no_trend+market_index+market_dev_trailing+early_year_ramp+quarter_end+recency180 | recency | 105.66 | 106.03 | 0.36 | 0.07 | 0.67 | yes |  |

### Step 5: averaging the contenders (ensemble.csv)

| rule | configuration | members | may_jun_MAE | jul_aug_MAE | sep_oct_MAE | unseen_city_MAE | average_MAE | average_MAE_clean | single_choice | single_average_MAE | single_minus_ensemble | ci_low | ci_high | ensemble_adopted |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| rule | ensemble | 6 members | gbm | drop | no_trend+market_index+market_dev_trailing+early_year_ramp+quarter_end+lane_history+recency180; gbm | drop | no_trend+market_index+market_dev_trailing+early_year_ramp+quarter_end+quote_within_day+recency180; gbm | drop | no_trend+market_index+market_dev_trailing+early_year_ramp+quarter_end+recency180; linear_gbm | drop | no_trend+market_index+market_dev_trailing+early_year_jan_feb+quarter_end+quote_within_day; linear_gbm | drop | no_trend+market_index+market_dev_trailing+early_year_jan_feb+quote_within_day; linear_gbm | drop | no_trend+market_index+market_dev_trailing+early_year_ramp+quarter_end+lane_history+recency180 | 6 | 105.26 | 90.33 | 113.91 | 124.01 | 103.16 | 49.27 | gbm | drop | no_trend+market_index+market_dev_trailing+early_year_ramp+quarter_end+recency180 | 105.66 | 2.50 | 1.94 | 3.05 | yes |
| market_index level also excluded | ensemble | 4 members | linear_gbm | drop | no_trend+early_year_jan_feb; linear_gbm | drop | no_trend+early_year_jan_feb+quarter_end; linear_gbm | drop | no_trend+early_year_jan_feb+quarter_end+quote_within_day; linear_gbm | drop | no_trend+early_year_ramp+quarter_end+quote_within_day | 4 | 146.14 | 106.67 | 94.96 | 102.33 | 115.92 | 62.20 | linear_gbm | drop | no_trend+early_year_jan_feb | 116.87 | 0.95 | -0.24 | 2.12 |  |

### How well choosing on two tests transfers to the third (selection_leave_one_test_out.csv)

For each forward test held out, the eligible configuration with the lowest average MAE on the other two, its MAE and rank on the held-out test, the best MAE there, and the median configuration on each side. A pick that ranks far down on the held-out test means the tests disagree about what works, and the final score is optimistic.

| held_out_test | chosen_on | configuration | average_on_choosing_tests | median_config_on_choosing_tests | MAE_on_held_out | rank_on_held_out | configurations | best_on_held_out | median_config_on_held_out |
|---|---|---|---|---|---|---|---|---|---|
| may_jun | jul_aug + sep_oct | linear_gbm | drop | no_trend+early_year_ramp+quarter_end | 99.57 | 109.17 | 156.00 | 109 | 126 | 91.84 | 112.51 |
| jul_aug | may_jun + sep_oct | linear_gbm | drop | trend+market_index | 101.03 | 120.29 | 206.67 | 118 | 126 | 92.02 | 104.41 |
| sep_oct | may_jun + jul_aug | linear_gbm | drop | no_trend+market_index+market_dev_trailing+early_year_jan_feb+quarter_end+quote_within_day | 98.61 | 107.60 | 119.49 | 70 | 126 | 93.33 | 117.51 |

## The same rule without market_index's level

market_index's level is the input the shift check finds most different in Nov-Dec, and the forward test whose market_index level is closest to Nov-Dec's (Sep-Oct) is the one where models using it do worst. For that reason the same rule is also run with market_index's level excluded, as raw quote_signal is. This is evidence for a decision, not the submission. Inputs earning their place (earn_its_place_without_market_index.csv):

| step | from | remove | average_MAE_with | average_MAE_without | cost_of_removing | ci_low | ci_high | measurably_useful | dropped |
|---|---|---|---|---|---|---|---|---|---|
| 1 | linear_gbm | drop | no_trend+early_year_jan_feb | early_year | 116.87 | 131.80 | 14.93 | 12.09 | 17.65 | yes |  |

Its validation predictions against the submitted ones, in % (alternative_without_market_index_vs_final.csv):

| configuration | median_signed_difference_pct | mean_signed_difference_pct | median_absolute_difference_pct | p95_absolute_difference_pct | max_absolute_difference_pct |
|---|---|---|---|---|---|
| linear_gbm | drop | no_trend+early_year_jan_feb | 1.235 | 1.146 | 1.286 | 2.678 | 7.299 |

## Models

Other choices held at the single configuration (gbm | drop | no_trend+market_index+market_dev_trailing+early_year_ramp+quarter_end+recency180). Full metrics for every test: decision_models.csv.

| model | Avg MAE | Avg MAE (no suspect) | Avg MAPE % | Avg MAPE % (no suspect) | Avg RMSE | Avg RMSE (no suspect) | May-Jun MAE | Jul-Aug MAE | Sep-Oct MAE | Unseen cities MAE | Avg MAE minus chosen | 95% low | 95% high | Chosen |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline | 160.22 | 107.04 | 6.75 | 4.47 | 646.37 | 149.42 | 206.26 | 138.63 | 135.77 | 141.13 | 54.56 | 52.16 | 56.92 |  |
| linear | 117.35 | 63.65 | 4.88 | 2.57 | 634.19 | 95.16 | 112.03 | 104.22 | 135.80 | 142.49 | 11.69 | 10.26 | 13.12 |  |
| gbm | 105.66 | 51.78 | 4.54 | 2.20 | 630.40 | 74.64 | 112.39 | 92.73 | 111.86 | 124.95 | 0.00 | 0.00 | 0.00 | yes |
| linear_gbm | 106.58 | 52.70 | 4.52 | 2.19 | 630.65 | 75.95 | 105.57 | 98.17 | 115.98 | 122.56 | 0.91 | -0.23 | 2.07 |  |

Lowest average on all rows: MAE ['gbm'], MAPE ['linear_gbm'], RMSE ['gbm']. The three metrics disagree, so MAE decides.

## Suspect prices: drop from training, robust loss, or keep

Other choices held at the single configuration (gbm | drop | no_trend+market_index+market_dev_trailing+early_year_ramp+quarter_end+recency180). Full metrics for every test: decision_suspect_prices.csv.

| suspect_price_treatment | Avg MAE | Avg MAE (no suspect) | Avg MAPE % | Avg MAPE % (no suspect) | Avg RMSE | Avg RMSE (no suspect) | May-Jun MAE | Jul-Aug MAE | Sep-Oct MAE | Unseen cities MAE | Avg MAE minus chosen | 95% low | 95% high | Chosen |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| keep | 128.86 | 75.23 | 5.62 | 3.30 | 635.88 | 108.62 | 145.21 | 117.72 | 123.67 | 136.55 | 23.20 | 21.55 | 24.77 |  |
| drop | 105.66 | 51.78 | 4.54 | 2.20 | 630.40 | 74.64 | 112.39 | 92.73 | 111.86 | 124.95 | 0.00 | 0.00 | 0.00 | yes |
| robust | 108.49 | 54.65 | 4.67 | 2.34 | 631.01 | 79.02 | 116.61 | 95.95 | 112.91 | 124.87 | 2.83 | 2.32 | 3.33 |  |

Lowest average on all rows: MAE ['drop'], MAPE ['drop'], RMSE ['drop']. The three metrics agree.

## Time trend, market_index and raw quote_signal

Other choices held at the single configuration (gbm | drop | no_trend+market_index+market_dev_trailing+early_year_ramp+quarter_end+recency180). Full metrics for every test: decision_market_inputs_and_trend.csv.

| inputs | Avg MAE | Avg MAE (no suspect) | Avg MAPE % | Avg MAPE % (no suspect) | Avg RMSE | Avg RMSE (no suspect) | May-Jun MAE | Jul-Aug MAE | Sep-Oct MAE | Unseen cities MAE | Avg MAE minus chosen | 95% low | 95% high | Chosen |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| trend | 129.11 | 75.58 | 5.57 | 3.20 | 632.85 | 104.76 | 114.00 | 171.27 | 102.07 | 113.77 | 23.45 | 19.80 | 26.93 |  |
| trend+quote_signal | 122.88 | 69.33 | 5.11 | 2.77 | 632.53 | 106.63 | 117.32 | 149.56 | 101.77 | 113.18 | 17.22 | 14.34 | 20.05 |  |
| trend+market_index | 116.72 | 63.01 | 5.01 | 2.66 | 630.72 | 90.17 | 111.88 | 129.96 | 108.32 | 120.71 | 11.06 | 9.75 | 12.35 |  |
| trend+market_index+quote_signal | 117.59 | 63.95 | 4.92 | 2.58 | 631.64 | 97.85 | 111.86 | 132.88 | 108.02 | 120.60 | 11.93 | 10.17 | 13.66 |  |
| no_trend | 132.14 | 78.70 | 5.65 | 3.28 | 631.95 | 109.27 | 136.14 | 146.93 | 113.34 | 116.62 | 26.48 | 22.24 | 30.74 |  |
| no_trend+quote_signal | 116.16 | 62.54 | 4.93 | 2.58 | 629.39 | 92.70 | 119.98 | 124.68 | 103.82 | 107.88 | 10.50 | 7.01 | 13.81 |  |
| no_trend+market_index | 105.66 | 51.78 | 4.54 | 2.20 | 630.40 | 74.64 | 112.39 | 92.73 | 111.86 | 124.95 | 0.00 | 0.00 | 0.00 | yes |
| no_trend+market_index+quote_signal | 106.18 | 52.38 | 4.56 | 2.24 | 629.72 | 78.36 | 106.62 | 102.53 | 109.38 | 121.76 | 0.51 | -0.97 | 2.03 |  |

Lowest average on all rows: MAE ['no_trend+market_index'], MAPE ['no_trend+market_index'], RMSE ['no_trend+quote_signal']. The three metrics disagree, so MAE decides.

## quote_signal: none, raw (evidence only) or within-day

Other choices held at the single configuration (gbm | drop | no_trend+market_index+market_dev_trailing+early_year_ramp+quarter_end+recency180). Full metrics for every test: decision_quote_signal_forms.csv.

| quote_signal | Avg MAE | Avg MAE (no suspect) | Avg MAPE % | Avg MAPE % (no suspect) | Avg RMSE | Avg RMSE (no suspect) | May-Jun MAE | Jul-Aug MAE | Sep-Oct MAE | Unseen cities MAE | Avg MAE minus chosen | 95% low | 95% high | Chosen |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| no quote_signal | 105.66 | 51.78 | 4.54 | 2.20 | 630.40 | 74.64 | 112.39 | 92.73 | 111.86 | 124.95 | 0.00 | 0.00 | 0.00 | yes |
| raw quote_signal (evidence only) | 106.18 | 52.38 | 4.56 | 2.24 | 629.72 | 78.36 | 106.62 | 102.53 | 109.38 | 121.76 | 0.51 | -0.97 | 2.03 |  |
| quote_signal within-day | 106.31 | 52.45 | 4.57 | 2.25 | 630.36 | 74.99 | 111.00 | 95.27 | 112.65 | 126.30 | 0.64 | -0.26 | 1.57 |  |

Lowest average on all rows: MAE ['no quote_signal'], MAPE ['no quote_signal'], RMSE ['raw quote_signal (evidence only)']. The three metrics disagree, so MAE decides.

## market_index daily deviation, early-year marker, quarter-end marker

Other choices held at the single configuration (gbm | drop | no_trend+market_index+market_dev_trailing+early_year_ramp+quarter_end+recency180). Full metrics for every test: decision_newer_inputs.csv.

| inputs | Avg MAE | Avg MAE (no suspect) | Avg MAPE % | Avg MAPE % (no suspect) | Avg RMSE | Avg RMSE (no suspect) | May-Jun MAE | Jul-Aug MAE | Sep-Oct MAE | Unseen cities MAE | Avg MAE minus chosen | 95% low | 95% high | Chosen |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| no_trend+market_index+market_dev_trailing+early_year_ramp+quarter_end+recency180 | 105.66 | 51.78 | 4.54 | 2.20 | 630.40 | 74.64 | 112.39 | 92.73 | 111.86 | 124.95 | 0.00 | 0.00 | 0.00 | yes |
| no_trend+market_index+quarter_end+recency180 | 125.16 | 71.55 | 5.29 | 3.00 | 635.73 | 98.29 | 111.83 | 108.09 | 155.56 | 168.97 | 19.50 | 17.45 | 21.54 |  |
| no_trend+market_index+early_year_jan_feb+recency180 | 110.16 | 56.31 | 4.70 | 2.38 | 632.10 | 81.68 | 116.17 | 93.92 | 120.38 | 133.50 | 4.49 | 2.63 | 6.49 |  |
| no_trend+market_index+early_year_jan_feb+quarter_end+recency180 | 107.54 | 53.67 | 4.60 | 2.27 | 631.18 | 76.75 | 112.17 | 95.10 | 115.34 | 129.42 | 1.88 | 1.12 | 2.63 |  |
| no_trend+market_index+early_year_ramp+recency180 | 109.47 | 55.62 | 4.68 | 2.35 | 631.91 | 80.80 | 116.51 | 92.81 | 119.09 | 131.66 | 3.81 | 1.99 | 5.75 |  |
| no_trend+market_index+early_year_ramp+quarter_end+recency180 | 106.74 | 52.87 | 4.56 | 2.24 | 631.02 | 75.82 | 112.67 | 94.03 | 113.53 | 128.21 | 1.08 | 0.40 | 1.71 |  |
| no_trend+market_index+market_dev_trailing+recency180 | 118.18 | 64.49 | 5.03 | 2.72 | 633.14 | 92.59 | 114.01 | 105.07 | 135.44 | 151.42 | 12.51 | 9.79 | 15.15 |  |
| no_trend+market_index+market_dev_trailing+quarter_end+recency180 | 115.11 | 61.36 | 4.90 | 2.59 | 632.95 | 86.38 | 111.42 | 100.05 | 133.87 | 146.63 | 9.45 | 7.96 | 10.97 |  |
| no_trend+market_index+market_dev_trailing+early_year_jan_feb+recency180 | 110.32 | 56.52 | 4.73 | 2.40 | 630.77 | 83.01 | 114.73 | 100.45 | 115.77 | 130.41 | 4.65 | 2.68 | 6.71 |  |
| no_trend+market_index+market_dev_trailing+early_year_jan_feb+quarter_end+recency180 | 106.22 | 52.34 | 4.56 | 2.22 | 630.56 | 75.18 | 112.58 | 92.85 | 113.24 | 126.58 | 0.56 | 0.28 | 0.83 |  |
| no_trend+market_index+market_dev_trailing+early_year_ramp+recency180 | 109.94 | 56.14 | 4.72 | 2.38 | 630.51 | 82.47 | 114.42 | 100.35 | 115.06 | 129.03 | 4.28 | 2.29 | 6.39 |  |
| no_trend+market_index+market_dev_centred+recency180 | 128.03 | 74.45 | 5.41 | 3.12 | 636.70 | 103.77 | 116.31 | 109.60 | 158.16 | 176.44 | 22.36 | 19.32 | 25.53 |  |
| no_trend+market_index+market_dev_centred+quarter_end+recency180 | 125.01 | 71.39 | 5.29 | 3.00 | 635.59 | 98.02 | 112.29 | 110.01 | 152.71 | 172.74 | 19.34 | 16.99 | 21.67 |  |
| no_trend+market_index+market_dev_centred+early_year_jan_feb+recency180 | 111.26 | 57.42 | 4.75 | 2.42 | 632.31 | 83.49 | 117.16 | 95.20 | 121.40 | 132.92 | 5.59 | 3.59 | 7.70 |  |
| no_trend+market_index+market_dev_centred+early_year_jan_feb+quarter_end+recency180 | 108.51 | 54.66 | 4.64 | 2.31 | 631.39 | 78.01 | 112.48 | 96.94 | 116.12 | 128.90 | 2.85 | 1.81 | 3.81 |  |
| no_trend+market_index+market_dev_centred+early_year_ramp+recency180 | 110.34 | 56.50 | 4.71 | 2.38 | 631.97 | 82.36 | 117.23 | 94.68 | 119.12 | 131.33 | 4.68 | 2.73 | 6.74 |  |
| no_trend+market_index+market_dev_centred+early_year_ramp+quarter_end+recency180 | 107.14 | 53.27 | 4.58 | 2.26 | 631.00 | 76.39 | 111.69 | 95.68 | 114.04 | 127.42 | 1.48 | 0.55 | 2.35 |  |

Lowest average on all rows: MAE ['no_trend+market_index+market_dev_trailing+early_year_ramp+quarter_end+recency180'], MAPE ['no_trend+market_index+market_dev_trailing+early_year_ramp+quarter_end+recency180'], RMSE ['no_trend+market_index+market_dev_trailing+early_year_ramp+quarter_end+recency180']. The three metrics agree.

## Lane and city history, recency weighting

Other choices held at the single configuration (gbm | drop | no_trend+market_index+market_dev_trailing+early_year_ramp+quarter_end+recency180). Full metrics for every test: decision_history_and_recency.csv.

| option | Avg MAE | Avg MAE (no suspect) | Avg MAPE % | Avg MAPE % (no suspect) | Avg RMSE | Avg RMSE (no suspect) | May-Jun MAE | Jul-Aug MAE | Sep-Oct MAE | Unseen cities MAE | Avg MAE minus chosen | 95% low | 95% high | Chosen |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| history off, recency off | 106.03 | 52.16 | 4.55 | 2.22 | 630.33 | 74.97 | 112.76 | 92.96 | 112.35 | 126.60 | 0.36 | 0.07 | 0.67 |  |
| history off, recency 180 | 105.66 | 51.78 | 4.54 | 2.20 | 630.40 | 74.64 | 112.39 | 92.73 | 111.86 | 124.95 | 0.00 | 0.00 | 0.00 | yes |
| history off, recency 365 | 105.87 | 51.98 | 4.54 | 2.21 | 630.40 | 74.90 | 112.36 | 92.86 | 112.38 | 125.66 | 0.20 | -0.00 | 0.42 |  |
| history on, recency off | 105.86 | 51.99 | 4.54 | 2.20 | 630.40 | 74.84 | 112.51 | 92.48 | 112.58 | 128.62 | 0.19 | -0.12 | 0.49 |  |
| history on, recency 180 | 105.44 | 51.57 | 4.52 | 2.19 | 630.23 | 74.34 | 112.38 | 92.62 | 111.33 | 125.05 | -0.22 | -0.44 | 0.02 |  |
| history on, recency 365 | 105.74 | 51.85 | 4.54 | 2.21 | 630.30 | 74.58 | 112.07 | 93.28 | 111.87 | 125.89 | 0.08 | -0.20 | 0.36 |  |

Lowest average on all rows: MAE ['history on, recency 180'], MAPE ['history on, recency 180'], RMSE ['history on, recency 180']. The three metrics agree.

## How different the Nov-Dec inputs are

A classifier (gradient boosting, 5 folds of whole dates) learns to tell labelled rows from Nov-Dec rows from the inputs alone. AUC 0.5 means it cannot. "auc_drop" is how much its AUC falls when one input is shuffled (permutation importance); "one_input_auc" is the AUC of that input alone (shift_check_*.csv). It reports; it does not choose.

| rows_labelled | rows_nov_dec | out_of_fold_auc |
|---|---|---|
| 48,000 | 12,000 | 0.9258 |

| input | auc_drop_mean | auc_drop_std | one_input_auc |
|---|---|---|---|
| market_index_daily_mean | 0.2316 | 0.0031 | 0.7832 |
| quote_signal_daily_mean | 0.1663 | 0.0032 | 0.5101 |
| market_dev_trailing | 0.0366 | 0.0009 | 0.5107 |
| market_index | 0.0000 | 0.0000 | 0.7789 |
| distance | 0.0000 | 0.0000 | 0.5019 |
| pickup_lon | 0.0000 | 0.0000 | 0.5042 |
| delivery_lat | 0.0000 | 0.0000 | 0.5006 |
| equipment_code | 0.0000 | 0.0000 | 0.5014 |
| delivery_lon | 0.0000 | 0.0000 | 0.5012 |
| pickup_lat | -0.0000 | 0.0000 | 0.5025 |
| weight | -0.0000 | 0.0000 | 0.5051 |
| quote_signal | -0.0000 | 0.0000 | 0.5080 |
| quote_signal_within_day | -0.0000 | 0.0000 | 0.5026 |
| day_of_week | -0.0015 | 0.0001 | 0.5010 |
| quarter_end_week | -0.0024 | 0.0001 | 0.5232 |
| day_of_month | -0.0026 | 0.0002 | 0.5002 |

The same classifier for each forward test's period against Nov-Dec: the closer the AUC to 0.5, the more that test period's inputs look like Nov-Dec's (shift_check_by_test_period.csv):

| period | rows | auc_against_nov_dec | market_index_mean | quote_signal_daily_mean_std |
|---|---|---|---|---|
| may_jun test period | 9,696 | 1 | 1.2908 | 0.1963 |
| jul_aug test period | 9,671 | 0.9361 | 1.0929 | 0.0736 |
| sep_oct test period | 9,523 | 1 | 0.9259 | 0.1331 |
| Nov-Dec | 12,000 | 0.5000 | 0.9269 | 0.0160 |

## Evidence behind the choices

Does quote_signal's within-day part recover raw quote_signal's gain where raw quote_signal helped (no market_index, Jan-Feb and quarter-end markers)? "gain_over_none" is the configuration without quote_signal minus this one, average MAE (evidence_quote_signal_test.csv):

| model | quote_signal | configuration | may_jun_MAE | jul_aug_MAE | sep_oct_MAE | unseen_city_MAE | average_MAE | gain_over_none | ci_low | ci_high |
|---|---|---|---|---|---|---|---|---|---|---|
| gbm | none | gbm | drop | no_trend+early_year_jan_feb+quarter_end | 145.69 | 107.17 | 98.70 | 103.45 | 117.19 | 0.00 | 0.00 | 0.00 |
| gbm | raw | gbm | drop | no_trend+quote_signal+early_year_jan_feb+quarter_end | 121.48 | 113.34 | 90.47 | 96.28 | 108.43 | 8.76 | 7.21 | 10.33 |
| gbm | within-day | gbm | drop | no_trend+early_year_jan_feb+quarter_end+quote_within_day | 147.15 | 111.43 | 97.27 | 101.97 | 118.62 | -1.43 | -2.55 | -0.28 |
| linear_gbm | none | linear_gbm | drop | no_trend+early_year_jan_feb+quarter_end | 144.75 | 105.36 | 97.84 | 105.38 | 115.98 | 0.00 | 0.00 | 0.00 |
| linear_gbm | raw | linear_gbm | drop | no_trend+quote_signal+early_year_jan_feb+quarter_end | 121.56 | 108.38 | 95.00 | 101.94 | 108.31 | 7.67 | 6.56 | 8.76 |
| linear_gbm | within-day | linear_gbm | drop | no_trend+early_year_jan_feb+quarter_end+quote_within_day | 143.92 | 110.69 | 95.23 | 102.45 | 116.61 | -0.63 | -1.76 | 0.47 |

quote_signal (evidence_quote_signal.csv):

| measure | value |
|---|---|
| labelled: std of daily mean quote_signal | 0.1294 |
| Nov-Dec: std of daily mean quote_signal | 0.0160 |
| labelled: corr of daily mean quote_signal with daily price level (weekday adjusted) | 0.0887 |
| labelled 2025-03: daily mean quote_signal, rest of month | 2.1669 |
| labelled 2025-03: daily mean quote_signal, last 7 days | 2.2235 |
| labelled 2025-06: daily mean quote_signal, rest of month | 2.2829 |
| labelled 2025-06: daily mean quote_signal, last 7 days | 2.3378 |
| labelled 2025-09: daily mean quote_signal, rest of month | 2.1889 |
| labelled 2025-09: daily mean quote_signal, last 7 days | 2.2375 |
| Nov-Dec 2025-12: daily mean quote_signal, rest of month | 2.0485 |
| Nov-Dec 2025-12: daily mean quote_signal, last 7 days | 2.0442 |
| labelled 2025-01: corr of within-day quote_signal with within-day price | 0.2045 |
| labelled 2025-02: corr of within-day quote_signal with within-day price | 0.1805 |
| labelled 2025-03: corr of within-day quote_signal with within-day price | 0.2467 |
| labelled 2025-04: corr of within-day quote_signal with within-day price | -0.1192 |
| labelled 2025-05: corr of within-day quote_signal with within-day price | -0.1072 |
| labelled 2025-06: corr of within-day quote_signal with within-day price | 0.2006 |
| labelled 2025-07: corr of within-day quote_signal with within-day price | -0.1320 |
| labelled 2025-08: corr of within-day quote_signal with within-day price | 0.0017 |
| labelled 2025-09: corr of within-day quote_signal with within-day price | 0.2851 |
| labelled 2025-10: corr of within-day quote_signal with within-day price | -0.2104 |

Other checks (evidence_other_claims.csv; weight after the sign flip and fill):

| measure | value |
|---|---|
| labelled: loads per day | 157.8947 |
| Nov-Dec: loads per day | 196.7213 |
| labelled: corr of weekday-adjusted daily load count with daily price level | 0.0428 |
| labelled: corr of city-month imbalance with city outbound price premium | -0.0058 |
| labelled: city-months in that correlation | 640 |
| labelled: distance mean | 1,135.8567 |
| labelled: distance std | 728.5644 |
| Nov-Dec: distance mean | 1,141.7731 |
| Nov-Dec: distance std | 732.3338 |
| labelled: weight mean | 31,416.1185 |
| labelled: weight std | 7,971.5024 |
| Nov-Dec: weight mean | 31,282.2468 |
| Nov-Dec: weight std | 7,932.8392 |
| labelled: market_index mean | 1.0834 |
| labelled: market_index std | 0.1680 |
| Nov-Dec: market_index mean | 0.9269 |
| Nov-Dec: market_index std | 0.0740 |
| labelled: quote_signal mean | 2.0625 |
| labelled: quote_signal std | 0.2914 |
| Nov-Dec: quote_signal mean | 2.0513 |
| Nov-Dec: quote_signal std | 0.2198 |
| labelled: share Dry Van (%) | 56.6708 |
| Nov-Dec: share Dry Van (%) | 56.5000 |
| labelled: share Flatbed (%) | 18.2354 |
| Nov-Dec: share Flatbed (%) | 18.0750 |
| labelled: share Reefer (%) | 25.0937 |
| Nov-Dec: share Reefer (%) | 25.4250 |

### market_index: level against daily movement (data_quality_market_index_daily.csv)

| measure | value |
|---|---|
| days | 304 |
| corr: daily price level vs daily market_index | 0.7017 |
| corr within month (both minus their month mean): price vs market_index | 0.7719 |
| corr: price vs market_index deviation, trailing 7 days | 0.2154 |
| corr: price vs market_index deviation, centred 7 days | 0.2732 |
| corr: price minus its weekday mean vs trailing deviation | -0.0208 |
| corr: price minus its weekday mean vs centred deviation | 0.0318 |
| std of daily market_index | 0.1665 |
| std of trailing deviation | 0.0737 |
| weekday Mon: mean relative price | 0.9939 |
| weekday Tue: mean relative price | 0.9997 |
| weekday Wed: mean relative price | 1.0075 |
| weekday Thu: mean relative price | 1.0110 |
| weekday Fri: mean relative price | 1.0061 |
| weekday Sat: mean relative price | 0.9980 |
| weekday Sun: mean relative price | 0.9917 |
| weekday Mon: mean trailing deviation | -0.0819 |
| weekday Tue: mean trailing deviation | -0.0103 |
| weekday Wed: mean trailing deviation | 0.0720 |
| weekday Thu: mean trailing deviation | 0.0988 |
| weekday Fri: mean trailing deviation | 0.0510 |
| weekday Sat: mean trailing deviation | -0.0334 |
| weekday Sun: mean trailing deviation | -0.0933 |

### Quarter ends, weekday cycle divided out (data_quality_quarter_end.csv)

| quarter_end_month | rest_of_month | last_7_days | change_pct | first_7_days_next_month |
|---|---|---|---|---|
| 2025-03 | 0.9924 | 1.0196 | 2.7398 | 0.9870 |
| 2025-06 | 1.0389 | 1.0610 | 2.1283 | 1.0228 |
| 2025-09 | 1.0022 | 1.0197 | 1.7470 | 1.0039 |

## Where the error comes from

The log error of rows without suspect prices split into a day-level part (the mean error of each date: the whole day priced too high or too low) and the within-day part. "MAE with a perfect daily level" removes the day-level part from every prediction (error_decomposition.csv):

| test | model | configuration | rows | log_error_std | day_level_std | within_day_std | day_level_share_of_variance_pct | mean_log_error_pct | MAE_clean | MAE_clean_with_perfect_daily_level |
|---|---|---|---|---|---|---|---|---|---|---|
| may_jun | final | ensemble | 6 members | gbm | drop | no_trend+market_index+market_dev_trailing+early_year_ramp+quarter_end+lane_history+recency180; gbm | drop | no_trend+market_index+market_dev_trailing+early_year_ramp+quarter_end+quote_within_day+recency180; gbm | drop | no_trend+market_index+market_dev_trailing+early_year_ramp+quarter_end+recency180; linear_gbm | drop | no_trend+market_index+market_dev_trailing+early_year_jan_feb+quarter_end+quote_within_day; linear_gbm | drop | no_trend+market_index+market_dev_trailing+early_year_jan_feb+quote_within_day; linear_gbm | drop | no_trend+market_index+market_dev_trailing+early_year_ramp+quarter_end+lane_history+recency180 | 9,571 | 0.0214 | 0.0126 | 0.0173 | 34.6150 | -1.7069 | 51.5366 | 32.2422 |
| may_jun | baseline | baseline | drop | no_trend | 9,571 | 0.0465 | 0.0168 | 0.0433 | 13.0914 | -6.1133 | 153.7849 | 80.6364 |
| may_jun | best with a time trend | gbm | drop | trend+market_index | 9,571 | 0.0274 | 0.0164 | 0.0219 | 35.8057 | -1.9284 | 60.3653 | 39.5321 |
| may_jun | Brief 2 choice (raw quote_signal) | gbm | drop | no_trend+quote_signal+early_year_jan_feb+quarter_end | 9,571 | 0.0224 | 0.0089 | 0.0206 | 15.7133 | -2.5831 | 68.0103 | 37.1439 |
| may_jun | Brief 1 choice | linear_gbm | drop | no_trend | 9,571 | 0.0248 | 0.0155 | 0.0195 | 38.6769 | -5.8659 | 141.5755 | 37.6250 |
| may_jun | single configuration (step 4) | gbm | drop | no_trend+market_index+market_dev_trailing+early_year_ramp+quarter_end+recency180 | 9,571 | 0.0251 | 0.0134 | 0.0212 | 28.3779 | -1.9086 | 58.7498 | 38.4636 |
| may_jun | without market_index level (same rule) | linear_gbm | drop | no_trend+early_year_jan_feb | 9,571 | 0.0244 | 0.0155 | 0.0188 | 40.5747 | -3.6322 | 91.5463 | 36.2059 |
| jul_aug | final | ensemble | 6 members | gbm | drop | no_trend+market_index+market_dev_trailing+early_year_ramp+quarter_end+lane_history+recency180; gbm | drop | no_trend+market_index+market_dev_trailing+early_year_ramp+quarter_end+quote_within_day+recency180; gbm | drop | no_trend+market_index+market_dev_trailing+early_year_ramp+quarter_end+recency180; linear_gbm | drop | no_trend+market_index+market_dev_trailing+early_year_jan_feb+quarter_end+quote_within_day; linear_gbm | drop | no_trend+market_index+market_dev_trailing+early_year_jan_feb+quote_within_day; linear_gbm | drop | no_trend+market_index+market_dev_trailing+early_year_ramp+quarter_end+lane_history+recency180 | 9,538 | 0.0213 | 0.0099 | 0.0188 | 21.6998 | -0.3123 | 38.1452 | 33.8719 |
| jul_aug | baseline | baseline | drop | no_trend | 9,538 | 0.0463 | 0.0207 | 0.0414 | 20.0666 | -0.9238 | 87.0538 | 75.4217 |
| jul_aug | best with a time trend | gbm | drop | trend+market_index | 9,538 | 0.0284 | 0.0065 | 0.0276 | 5.3246 | 4.3310 | 107.9079 | 50.5559 |
| jul_aug | Brief 2 choice (raw quote_signal) | gbm | drop | no_trend+quote_signal+early_year_jan_feb+quarter_end | 9,538 | 0.0363 | 0.0109 | 0.0346 | 8.9955 | 0.3484 | 61.6297 | 53.5808 |
| jul_aug | Brief 1 choice | linear_gbm | drop | no_trend | 9,538 | 0.0256 | 0.0176 | 0.0186 | 47.1150 | -0.7476 | 51.2982 | 34.9408 |
| jul_aug | single configuration (step 4) | gbm | drop | no_trend+market_index+market_dev_trailing+early_year_ramp+quarter_end+recency180 | 9,538 | 0.0230 | 0.0094 | 0.0211 | 16.4673 | -0.0334 | 40.5497 | 36.6425 |
| jul_aug | without market_index level (same rule) | linear_gbm | drop | no_trend+early_year_jan_feb | 9,538 | 0.0250 | 0.0175 | 0.0178 | 49.0774 | 1.3201 | 56.1199 | 33.1566 |
| sep_oct | final | ensemble | 6 members | gbm | drop | no_trend+market_index+market_dev_trailing+early_year_ramp+quarter_end+lane_history+recency180; gbm | drop | no_trend+market_index+market_dev_trailing+early_year_ramp+quarter_end+quote_within_day+recency180; gbm | drop | no_trend+market_index+market_dev_trailing+early_year_ramp+quarter_end+recency180; linear_gbm | drop | no_trend+market_index+market_dev_trailing+early_year_jan_feb+quarter_end+quote_within_day; linear_gbm | drop | no_trend+market_index+market_dev_trailing+early_year_jan_feb+quote_within_day; linear_gbm | drop | no_trend+market_index+market_dev_trailing+early_year_ramp+quarter_end+lane_history+recency180 | 9,379 | 0.0193 | 0.0075 | 0.0178 | 15.0506 | -2.2238 | 58.1247 | 31.9479 |
| sep_oct | baseline | baseline | drop | no_trend | 9,379 | 0.0420 | 0.0118 | 0.0403 | 7.8763 | -1.0135 | 80.2796 | 74.9920 |
| sep_oct | best with a time trend | gbm | drop | trend+market_index | 9,379 | 0.0235 | 0.0098 | 0.0213 | 17.4392 | -1.9883 | 57.0035 | 37.0907 |
| sep_oct | Brief 2 choice (raw quote_signal) | gbm | drop | no_trend+quote_signal+early_year_jan_feb+quarter_end | 9,379 | 0.0191 | 0.0060 | 0.0182 | 9.9115 | 0.5718 | 34.4027 | 30.5504 |
| sep_oct | Brief 1 choice | linear_gbm | drop | no_trend | 9,379 | 0.0217 | 0.0092 | 0.0197 | 17.8702 | -0.7822 | 41.8760 | 36.3892 |
| sep_oct | single configuration (step 4) | gbm | drop | no_trend+market_index+market_dev_trailing+early_year_ramp+quarter_end+recency180 | 9,379 | 0.0217 | 0.0071 | 0.0205 | 10.6199 | -2.0066 | 56.0376 | 35.8271 |
| sep_oct | without market_index level (same rule) | linear_gbm | drop | no_trend+early_year_jan_feb | 9,379 | 0.0213 | 0.0092 | 0.0192 | 18.7740 | 0.6543 | 41.7882 | 35.3417 |
| unseen_city | final | ensemble | 6 members | gbm | drop | no_trend+market_index+market_dev_trailing+early_year_ramp+quarter_end+lane_history+recency180; gbm | drop | no_trend+market_index+market_dev_trailing+early_year_ramp+quarter_end+quote_within_day+recency180; gbm | drop | no_trend+market_index+market_dev_trailing+early_year_ramp+quarter_end+recency180; linear_gbm | drop | no_trend+market_index+market_dev_trailing+early_year_jan_feb+quarter_end+quote_within_day; linear_gbm | drop | no_trend+market_index+market_dev_trailing+early_year_jan_feb+quote_within_day; linear_gbm | drop | no_trend+market_index+market_dev_trailing+early_year_ramp+quarter_end+lane_history+recency180 | 2,477 | 0.0224 | 0.0088 | 0.0206 | 15.3203 | -2.4089 | 65.5557 | 36.4762 |
| unseen_city | baseline | baseline | drop | no_trend | 2,477 | 0.0473 | 0.0132 | 0.0454 | 7.8504 | -0.6925 | 82.7544 | 78.0697 |
| unseen_city | best with a time trend | gbm | drop | trend+market_index | 2,477 | 0.0274 | 0.0113 | 0.0250 | 16.9830 | -2.3171 | 67.2388 | 42.0218 |
| unseen_city | Brief 2 choice (raw quote_signal) | gbm | drop | no_trend+quote_signal+early_year_jan_feb+quarter_end | 2,477 | 0.0234 | 0.0078 | 0.0221 | 11.0721 | 0.3479 | 37.4199 | 34.6435 |
| unseen_city | Brief 1 choice | linear_gbm | drop | no_trend | 2,477 | 0.0234 | 0.0094 | 0.0214 | 16.1143 | -0.8539 | 46.1574 | 40.5415 |
| unseen_city | single configuration (step 4) | gbm | drop | no_trend+market_index+market_dev_trailing+early_year_ramp+quarter_end+recency180 | 2,477 | 0.0260 | 0.0091 | 0.0243 | 12.2661 | -2.3542 | 66.5008 | 39.9805 |
| unseen_city | without market_index level (same rule) | linear_gbm | drop | no_trend+early_year_jan_feb | 2,477 | 0.0230 | 0.0095 | 0.0210 | 16.8610 | 0.5925 | 46.4188 | 39.8414 |

## Error by test month

| test | month | model | MAE_all | MAE_clean | mean_signed_error_pct_clean |
|---|---|---|---|---|---|
| may_jun | 2025-05 | final | 79.10 | 33.73 | -0.66 |
| may_jun | 2025-06 | final | 132.12 | 69.84 | -2.70 |
| may_jun | 2025-05 | baseline | 173.61 | 129.82 | -4.74 |
| may_jun | 2025-06 | baseline | 239.80 | 178.42 | -6.95 |
| may_jun | 2025-05 | best with a time trend | 82.97 | 37.62 | -0.61 |
| may_jun | 2025-06 | best with a time trend | 145.91 | 83.75 | -3.17 |
| may_jun | 2025-05 | Brief 2 choice (raw quote_signal) | 95.99 | 50.86 | -1.80 |
| may_jun | 2025-06 | Brief 2 choice (raw quote_signal) | 147.67 | 85.64 | -3.27 |
| may_jun | 2025-05 | Brief 1 choice | 155.63 | 111.43 | -4.50 |
| may_jun | 2025-06 | Brief 1 choice | 233.92 | 172.56 | -6.87 |
| may_jun | 2025-05 | single configuration (step 4) | 84.93 | 39.60 | -0.77 |
| may_jun | 2025-06 | single configuration (step 4) | 140.60 | 78.43 | -2.98 |
| may_jun | 2025-05 | without market_index level (same rule) | 107.45 | 62.48 | -2.34 |
| may_jun | 2025-06 | without market_index level (same rule) | 183.27 | 121.42 | -4.77 |
| jul_aug | 2025-07 | final | 91.53 | 37.36 | 0.25 |
| jul_aug | 2025-08 | final | 89.10 | 38.96 | -0.85 |
| jul_aug | 2025-07 | baseline | 148.67 | 95.20 | -2.32 |
| jul_aug | 2025-08 | baseline | 128.26 | 78.63 | 0.74 |
| jul_aug | 2025-07 | best with a time trend | 151.97 | 98.71 | 4.06 |
| jul_aug | 2025-08 | best with a time trend | 166.48 | 117.41 | 4.89 |
| jul_aug | 2025-07 | Brief 2 choice (raw quote_signal) | 92.76 | 38.67 | -0.39 |
| jul_aug | 2025-08 | Brief 2 choice (raw quote_signal) | 134.58 | 85.35 | 1.24 |
| jul_aug | 2025-07 | Brief 1 choice | 118.85 | 65.08 | -2.11 |
| jul_aug | 2025-08 | Brief 1 choice | 87.16 | 37.06 | 0.73 |
| jul_aug | 2025-07 | single configuration (step 4) | 96.26 | 42.10 | 0.48 |
| jul_aug | 2025-08 | single configuration (step 4) | 89.09 | 38.95 | -0.51 |
| jul_aug | 2025-07 | without market_index level (same rule) | 98.34 | 44.34 | -0.06 |
| jul_aug | 2025-08 | without market_index level (same rule) | 117.97 | 68.29 | 2.82 |
| sep_oct | 2025-09 | final | 108.12 | 57.02 | -2.04 |
| sep_oct | 2025-10 | final | 119.48 | 59.19 | -2.31 |
| sep_oct | 2025-09 | baseline | 133.04 | 82.21 | -0.76 |
| sep_oct | 2025-10 | baseline | 138.40 | 78.42 | -1.07 |
| sep_oct | 2025-09 | best with a time trend | 113.14 | 62.13 | -2.07 |
| sep_oct | 2025-10 | best with a time trend | 112.48 | 52.05 | -1.82 |
| sep_oct | 2025-09 | Brief 2 choice (raw quote_signal) | 86.95 | 35.62 | 0.90 |
| sep_oct | 2025-10 | Brief 2 choice (raw quote_signal) | 93.86 | 33.23 | 0.30 |
| sep_oct | 2025-09 | Brief 1 choice | 95.23 | 43.96 | -0.64 |
| sep_oct | 2025-10 | Brief 1 choice | 100.46 | 39.87 | -0.87 |
| sep_oct | 2025-09 | single configuration (step 4) | 105.10 | 53.98 | -1.76 |
| sep_oct | 2025-10 | single configuration (step 4) | 118.37 | 58.02 | -2.16 |
| sep_oct | 2025-09 | without market_index level (same rule) | 98.08 | 46.89 | 0.79 |
| sep_oct | 2025-10 | without market_index level (same rule) | 97.46 | 36.87 | 0.58 |
| unseen_city | 2025-09 | final | 124.71 | 66.08 | -2.24 |
| unseen_city | 2025-10 | final | 123.34 | 65.05 | -2.47 |
| unseen_city | 2025-09 | baseline | 141.48 | 82.90 | -0.43 |
| unseen_city | 2025-10 | baseline | 140.80 | 82.61 | -0.73 |
| unseen_city | 2025-09 | best with a time trend | 132.68 | 74.22 | -2.43 |
| unseen_city | 2025-10 | best with a time trend | 118.89 | 60.58 | -2.08 |
| unseen_city | 2025-09 | Brief 2 choice (raw quote_signal) | 97.30 | 38.08 | 0.69 |
| unseen_city | 2025-10 | Brief 2 choice (raw quote_signal) | 95.30 | 36.79 | 0.08 |
| unseen_city | 2025-09 | Brief 1 choice | 108.16 | 49.14 | -0.73 |
| unseen_city | 2025-10 | Brief 1 choice | 101.93 | 43.31 | -0.91 |
| unseen_city | 2025-09 | single configuration (step 4) | 124.96 | 66.25 | -2.14 |
| unseen_city | 2025-10 | single configuration (step 4) | 124.94 | 66.74 | -2.44 |
| unseen_city | 2025-09 | without market_index level (same rule) | 110.32 | 51.47 | 0.72 |
| unseen_city | 2025-10 | without market_index level (same rule) | 100.27 | 41.60 | 0.53 |

## Data problems

| file | rule | rows | share_pct |
|---|---|---|---|
| labelled | rows | 48,000 | 100.00 |
| labelled | weight missing (filled with equipment median, flagged) | 300 | 0.62 |
| labelled | weight negative (sign flipped, flagged) | 292 | 0.61 |
| labelled | weight exactly 47,500 (kept, flagged as capped) | 1,204 | 2.51 |
| labelled | market_index missing (filled with same-date mean) | 374 | 0.78 |
| labelled | quote_signal missing | 0 | 0.00 |
| labelled | distance invalid under the lane rule (repaired) | 0 | 0.00 |
| labelled | distance over 1.6 x straight line (kept: prices follow it) | 111 | 0.23 |
| labelled | rows dropped | 0 | 0.00 |
| labelled | suspect price, high (rate per mile > 2.0 x reference) | 340 | 0.71 |
| labelled | suspect price, low (rate per mile < 0.5 x reference) | 337 | 0.70 |
| validation | rows | 12,000 | 100.00 |
| validation | weight missing (filled with equipment median, flagged) | 165 | 1.38 |
| validation | weight negative (sign flipped, flagged) | 145 | 1.21 |
| validation | weight exactly 47,500 (kept, flagged as capped) | 301 | 2.51 |
| validation | market_index missing (filled with same-date mean) | 249 | 2.08 |
| validation | quote_signal missing | 0 | 0.00 |
| validation | distance invalid under the lane rule (repaired) | 0 | 0.00 |
| validation | distance over 1.6 x straight line (kept: prices follow it) | 34 | 0.28 |
| validation | rows dropped | 0 | 0.00 |

### Suspect prices

| measure | value |
|---|---|
| suspect rows | 677 |
| suspect share of labelled rows (%) | 1.410 |
| distinct lanes with a suspect row | 602 |
| median ratio of high suspects | 3.341 |
| median ratio of low suspects | 0.288 |
| ratio range of unflagged rows, min | 0.807 |
| ratio range of unflagged rows, max | 1.219 |
| unflagged rows within 0.87 to 1.10 (%) | 98.300 |
| rows with ratio between 0.5 and 0.8 or between 1.3 and 2.0 | 0.000 |

Rate per mile over the reference rate (lane and equipment, else lane, else equipment and distance band):

| ratio_bin | rows | flagged |
|---|---|---|
| (0.0, 0.2] | 42 | yes |
| (0.2, 0.3] | 145 | yes |
| (0.3, 0.4] | 118 | yes |
| (0.4, 0.5] | 32 | yes |
| (0.5, 0.6] | 0 |  |
| (0.6, 0.7] | 0 |  |
| (0.7, 0.8] | 0 |  |
| (0.8, 0.85] | 12 |  |
| (0.85, 0.9] | 434 |  |
| (0.9, 0.95] | 5,210 |  |
| (0.95, 1.05] | 35,588 |  |
| (1.05, 1.1] | 5,336 |  |
| (1.1, 1.15] | 692 |  |
| (1.15, 1.2] | 49 |  |
| (1.2, 1.3] | 2 |  |
| (1.3, 1.5] | 0 |  |
| (1.5, 2.0] | 0 |  |
| (2.0, 2.5] | 43 | yes |
| (2.5, 3.0] | 64 | yes |
| (3.0, 3.5] | 89 | yes |
| (3.5, 4.0] | 42 | yes |
| (4.0, 5.0] | 92 | yes |
| (5.0, 10.0] | 10 | yes |

Spread by equipment, month, distance and weight band: data_quality_suspect_by_*.csv.

### Distance

| measure | value |
|---|---|
| rows over 1.6 x straight line | 111 |
| their median straight-line miles | 50.900 |
| all rows: median straight-line miles | 806.900 |
| their median distance / lane median distance | 1.083 |
| all rows: distance / lane median, min | 0.759 |
| all rows: distance / lane median, max | 1.283 |
| rows more than 5% off their lane median distance | 1,455 |
| those rows: correlation of log distance gap and log price gap | 0.268 |
| those rows: slope of log price gap on log distance gap | 0.668 |
| shortest distance in labelled data (miles) | 70 |
| labelled rows at exactly the shortest distance | 48 |

The rule used against the simpler straight-line rule, single configuration:

| distance_rule | split | MAE_all | MAE_clean | MAPE_pct_clean | RMSE_clean |
|---|---|---|---|---|---|
| lane | may_jun | 112.39 | 58.75 | 2.44 | 86.19 |
| lane | jul_aug | 92.73 | 40.55 | 1.80 | 58.02 |
| lane | sep_oct | 111.86 | 56.04 | 2.37 | 79.69 |
| straight_ratio | may_jun | 113.25 | 59.64 | 2.47 | 87.26 |
| straight_ratio | jul_aug | 93.49 | 41.34 | 1.84 | 59.07 |
| straight_ratio | sep_oct | 112.35 | 56.50 | 2.39 | 80.07 |

### Market inputs by month

| month | file | loads | market_index_mean | quote_signal_mean | quote_signal_within_day_std | quote_signal_daily_mean_std | relative_price_mean | quote_signal_corr_within_day |
|---|---|---|---|---|---|---|---|---|
| 2025-01 | labelled | 4,837 | 0.9265 | 2.0676 | 0.2483 | 0.0294 | 0.9551 | 0.2032 |
| 2025-02 | labelled | 4,280 | 0.9960 | 2.0959 | 0.2481 | 0.0316 | 0.9674 | 0.1791 |
| 2025-03 | labelled | 4,965 | 1.0730 | 2.1793 | 0.2689 | 0.0450 | 0.9979 | 0.2433 |
| 2025-04 | labelled | 4,753 | 1.2071 | 1.9645 | 0.2570 | 0.0401 | 1.0016 | -0.1177 |
| 2025-05 | labelled | 4,851 | 1.3012 | 1.9134 | 0.2640 | 0.0274 | 1.0220 | -0.1066 |
| 2025-06 | labelled | 4,720 | 1.2801 | 2.2968 | 0.2855 | 0.0466 | 1.0434 | 0.1979 |
| 2025-07 | labelled | 4,847 | 1.2010 | 1.9226 | 0.2617 | 0.0461 | 1.0177 | -0.1300 |
| 2025-08 | labelled | 4,691 | 0.9815 | 2.0526 | 0.2228 | 0.0164 | 0.9911 | 0.0018 |
| 2025-09 | labelled | 4,606 | 0.8932 | 2.2002 | 0.2786 | 0.0340 | 1.0057 | 0.2830 |
| 2025-10 | labelled | 4,773 | 0.9571 | 1.9429 | 0.2679 | 0.0269 | 1.0082 | -0.2094 |
| 2025-11 | validation | 5,836 | 0.9187 | 2.0553 | 0.2199 | 0.0155 |  |  |
| 2025-12 | validation | 6,164 | 0.9346 | 2.0476 | 0.2191 | 0.0157 |  |  |

## December chart

The chart rows have no coordinates, market_index or quote_signal. Coordinates come from the labelled data; each date's market_index and quote_signal is the mean over that date's validation loads (inputs only), so the within-day part of quote_signal is 0 on every chart row. The model uses them only if its inputs include them.

| city | lat | lon |
|---|---|---|
| Lexington | 36.99152 | -84.99876 |
| Fort Wayne | 41.31561 | -85.36206 |

| date | predicted_rate | market_index_filled | market_index_from_loads | quote_signal_filled | quote_signal_from_loads | market_dev_trailing | quarter_end_marker | predicted_rate_without_quarter_end_marker | predicted_rate_without_market_index_level |
|---|---|---|---|---|---|---|---|---|---|
| 2025-12-01 | 817.96 | 0.8349 | 199 | 2.0520 | 203 | -0.0840 | 0 | 817.96 | 829.86 |
| 2025-12-02 | 819.63 | 0.9147 | 212 | 2.0341 | 217 | -0.0049 | 0 | 819.63 | 835.96 |
| 2025-12-03 | 825.07 | 0.9941 | 209 | 2.0533 | 213 | 0.0740 | 0 | 825.07 | 843.21 |
| 2025-12-04 | 832.46 | 1.0240 | 198 | 2.0657 | 202 | 0.1027 | 0 | 832.46 | 846.62 |
| 2025-12-05 | 826.65 | 0.9751 | 181 | 2.0474 | 185 | 0.0533 | 0 | 826.65 | 842.83 |
| 2025-12-06 | 820.91 | 0.8892 | 202 | 2.0253 | 206 | -0.0335 | 0 | 820.91 | 833.05 |
| 2025-12-07 | 810.36 | 0.8306 | 195 | 2.0504 | 200 | -0.0926 | 0 | 810.36 | 827.81 |
| 2025-12-08 | 818.14 | 0.8401 | 159 | 2.0400 | 163 | -0.0839 | 0 | 818.14 | 829.86 |
| 2025-12-09 | 819.75 | 0.9173 | 204 | 2.0501 | 211 | -0.0071 | 0 | 819.75 | 835.96 |
| 2025-12-10 | 825.20 | 0.9989 | 193 | 2.0478 | 197 | 0.0739 | 0 | 825.20 | 843.21 |
| 2025-12-11 | 832.58 | 1.0272 | 190 | 2.0471 | 196 | 0.1018 | 0 | 832.58 | 846.62 |
| 2025-12-12 | 826.13 | 0.9814 | 203 | 2.0452 | 206 | 0.0551 | 0 | 826.13 | 842.83 |
| 2025-12-13 | 820.68 | 0.8966 | 220 | 2.0635 | 222 | -0.0309 | 0 | 820.68 | 833.05 |
| 2025-12-14 | 811.73 | 0.8382 | 178 | 2.0573 | 182 | -0.0903 | 0 | 811.73 | 827.81 |
| 2025-12-15 | 809.10 | 0.8478 | 192 | 2.0568 | 198 | -0.0818 | 0 | 809.10 | 829.86 |
| 2025-12-16 | 819.51 | 0.9242 | 205 | 2.0661 | 208 | -0.0064 | 0 | 819.51 | 835.96 |
| 2025-12-17 | 828.62 | 1.0021 | 201 | 2.0243 | 210 | 0.0710 | 0 | 828.62 | 843.21 |
| 2025-12-18 | 832.57 | 1.0340 | 168 | 2.0464 | 170 | 0.1019 | 0 | 832.57 | 846.62 |
| 2025-12-19 | 826.24 | 0.9887 | 221 | 2.0334 | 227 | 0.0556 | 0 | 826.24 | 842.83 |
| 2025-12-20 | 821.52 | 0.9018 | 185 | 2.0602 | 190 | -0.0320 | 0 | 821.52 | 833.05 |
| 2025-12-21 | 814.72 | 0.8441 | 199 | 2.0891 | 205 | -0.0906 | 0 | 814.72 | 827.81 |
| 2025-12-22 | 810.77 | 0.8599 | 184 | 2.0239 | 191 | -0.0765 | 0 | 810.77 | 829.86 |
| 2025-12-23 | 819.54 | 0.9304 | 191 | 2.0328 | 196 | -0.0069 | 0 | 819.54 | 835.96 |
| 2025-12-24 | 824.88 | 1.0147 | 175 | 2.0521 | 177 | 0.0756 | 0 | 824.88 | 843.21 |
| 2025-12-25 | 844.05 | 1.0445 | 196 | 2.0539 | 200 | 0.1040 | 1 | 833.07 | 846.62 |
| 2025-12-26 | 839.07 | 0.9972 | 186 | 2.0536 | 189 | 0.0554 | 1 | 826.65 | 842.83 |
| 2025-12-27 | 830.05 | 0.9145 | 220 | 2.0382 | 223 | -0.0291 | 1 | 816.15 | 833.05 |
| 2025-12-28 | 828.06 | 0.8580 | 180 | 2.0467 | 183 | -0.0876 | 1 | 813.94 | 827.81 |
| 2025-12-29 | 825.47 | 0.8696 | 189 | 2.0416 | 191 | -0.0774 | 1 | 810.95 | 829.86 |
| 2025-12-30 | 832.50 | 0.9440 | 204 | 2.0661 | 210 | -0.0049 | 1 | 819.15 | 835.96 |
| 2025-12-31 | 837.49 | 1.0273 | 191 | 2.0093 | 193 | 0.0765 | 1 | 825.27 | 843.21 |

What the quarter-end marker does to the validation loads of 25 to 31 December (same fitted model, marker set to 0 for comparison; check_quarter_end_marker_in_december.csv):

| validation_loads_25_to_31_dec | mean_change_pct | median_change_pct | min_change_pct | max_change_pct |
|---|---|---|---|---|
| 1,389 | 2.196 | 1.879 | 1.094 | 4.435 |

## Predictions against recent prices

| equipment | what | loads | mean | median | p10 | p90 | mean_relative_to_lane_rate |
|---|---|---|---|---|---|---|---|
| Dry Van | Sep to Oct actual (suspect prices excluded) | 5,275 | 2.102 | 2.051 | 1.849 | 2.419 | 1.004 |
| Dry Van | Nov to Dec predicted | 6,780 | 2.087 | 2.041 | 1.844 | 2.401 | 0.999 |
| Flatbed | Sep to Oct actual (suspect prices excluded) | 1,746 | 2.290 | 2.239 | 2.012 | 2.651 | 1.011 |
| Flatbed | Nov to Dec predicted | 2,169 | 2.256 | 2.210 | 1.994 | 2.578 | 1.006 |
| Reefer | Sep to Oct actual (suspect prices excluded) | 2,358 | 2.370 | 2.318 | 2.087 | 2.740 | 1.010 |
| Reefer | Nov to Dec predicted | 3,051 | 2.347 | 2.298 | 2.071 | 2.692 | 1.004 |

Validation predictions: 12,000 rows, min 200.76, median 2,038.30, max 6,857.91.

