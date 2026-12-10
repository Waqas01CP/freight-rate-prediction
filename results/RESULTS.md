# Results

Produced by `python run_pipeline.py` on 2026-12-11 with Python 3.12.10, numpy 2.5.5, pandas 2.3.3, scikit-learn 1.9.1, scipy 1.18.1, matplotlib 3.11.2, seed 42. Every table here is also a CSV file in this folder.

Terms used throughout:

- **MAE, MAPE, RMSE**: mean absolute error in dollars, mean absolute percentage error, root mean squared error in dollars, between predicted and posted rate.
- **All rows / no suspect**: every metric is computed twice, on all test rows and on test rows whose price is not suspect (about 1.4% of prices look corrupted, see Data problems). No test row is ever dropped from prediction; the second figure only leaves the suspect prices out of the average.
- **Forward tests**: train on earlier months, test on the two months after. **Avg** = the plain average over the three forward tests, which is what the choice rule uses.
- **Diff** columns: a configuration's average MAE minus another's, with the 95% interval of a paired bootstrap that resamples whole days inside each test (2,000 rounds).
- **Close**: two configurations whose difference in average MAE has an interval containing zero, so the tests cannot tell them apart. **Contenders**: the configuration with the lowest average MAE and every configuration close to it.
- **Earns its place**: an optional input is kept only if removing it makes the average MAE measurably worse.
- **Index member**: the average of the contenders chosen with market_index allowed (the choice rule's own result). **No-index member**: the same with market_index's level excluded. The final model blends the two.

## Final model

- **A blend**: 0.25 x the index member + 0.75 x the no-index member (blend_weight_criterion.csv).
- Index member, the choice rule's result (6 configurations averaged): gbm | drop | no_trend+market_index+market_dev_trailing+early_year_ramp+quarter_end+lane_history+recency180; gbm | drop | no_trend+market_index+market_dev_trailing+early_year_ramp+quarter_end+quote_within_day+recency180; gbm | drop | no_trend+market_index+market_dev_trailing+early_year_ramp+quarter_end+recency180; linear_gbm | drop | no_trend+market_index+market_dev_trailing+early_year_jan_feb+quarter_end+quote_within_day; linear_gbm | drop | no_trend+market_index+market_dev_trailing+early_year_jan_feb+quote_within_day; linear_gbm | drop | no_trend+market_index+market_dev_trailing+early_year_ramp+quarter_end+lane_history+recency180.
- No-index member, the same rule with market_index's level excluded (4 configurations averaged): linear_gbm | drop | no_trend+early_year_jan_feb; linear_gbm | drop | no_trend+early_year_jan_feb+quarter_end; linear_gbm | drop | no_trend+early_year_jan_feb+quarter_end+quote_within_day; linear_gbm | drop | no_trend+early_year_ramp+quarter_end+quote_within_day.
- Rule steps 1 to 3 chose gbm | drop | no_trend+market_index+market_dev_trailing+early_year_ramp+quarter_end+recency180; after each input earned its place: gbm | drop | no_trend+market_index+market_dev_trailing+early_year_ramp+quarter_end+recency180.
- Final training: 48,000 labelled loads, 677 with suspect prices, 47,323 used by each model.
- 186 configurations in the pool: stage 1 50, stage 2 100, stage 3 8, stage 4 (run later by the decision tables and by step 4) 28.
- **The scores are optimistic.** The members were chosen as the best of many configurations whose scores differ by less than the tests' noise, and the blend weight was chosen on tests that share September and October data, so part of the lead is luck that will not repeat (see the leave-one-test-out table).

### The final model on every test (final_model_metrics.csv)

MAE, MAPE and RMSE on all rows and without suspect prices; bias = 100 x mean log(predicted / actual) without suspect prices; within 2% / 5% = share of rows without suspect prices predicted that closely; "100_minus_MAPE_clean" is 100 minus MAPE without suspect prices, an accuracy figure for reading only (Spotter's metric is unknown).

| test | role | MAE_all | MAPE_pct_all | RMSE_all | MAE_clean | MAPE_pct_clean | RMSE_clean | MAPE_pct_suspect_rows | bias_pct | within_2pct | within_5pct | 100_minus_MAPE_clean |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| may_jun | chooses configurations | 134.51 | 5.43 | 641.39 | 81.12 | 3.22 | 111.31 | 174.21 | -3.20 | 29.97 | 81.62 | 96.78 |
| jul_aug | chooses configurations | 96.84 | 4.13 | 619.33 | 44.79 | 1.84 | 65.03 | 168.48 | 0.65 | 60.85 | 97.37 | 98.16 |
| sep_oct | chooses configurations; sets the weight | 91.56 | 4.06 | 628.54 | 35.49 | 1.52 | 51.62 | 169.28 | -0.04 | 70.84 | 99.03 | 98.48 |
| oct_after_sep | sets the weight | 94.62 | 4.47 | 645.35 | 33.93 | 1.47 | 49.65 | 183.28 | -0.12 | 73.27 | 98.99 | 98.53 |
| oct_skip_sep | report only | 94.20 | 4.44 | 645.45 | 33.53 | 1.45 | 48.54 | 182.81 | -0.33 | 73.41 | 99.25 | 98.55 |
| unseen_city | report only | 98.58 | 4.22 | 659.43 | 39.78 | 1.69 | 57.63 | 165.04 | -0.10 | 65.72 | 97.78 | 98.31 |
| three-test average |  | 107.64 | 4.54 | 629.75 | 53.80 | 2.19 | 75.99 | 170.66 | -0.86 | 53.89 | 92.67 | 97.81 |

Sep-Oct and Jan-Sep to Oct set the blend weight, so their rows are in-sample for it.

## Headline numbers

|  | configuration | May-Jun MAE | Jul-Aug MAE | Sep-Oct MAE (used to set the weight) | Average MAE | Average MAE (no suspect) | Average MAPE % (no suspect) | Unseen cities MAE | Unseen cities MAE (no suspect) |
|---|---|---|---|---|---|---|---|---|---|
| final | blend, weight 0.25 on the index member | 134.51 | 96.84 | 91.56 | 107.64 | 53.80 | 2.19 | 98.58 | 39.78 |
| index member (the rule's result) | average of 6 configurations (ensemble.csv) | 105.26 | 90.33 | 113.91 | 103.16 | 49.27 | 2.08 | 124.01 | 65.56 |
| no-index member (rule without market_index level) | average of 4 configurations (ensemble.csv) | 146.14 | 106.67 | 94.96 | 115.92 | 62.20 | 2.52 | 102.33 | 43.60 |
| baseline | baseline \| drop \| no_trend | 206.26 | 138.63 | 135.77 | 160.22 | 107.04 | 4.47 | 141.13 | 82.75 |
| best with a time trend | gbm \| drop \| trend+market_index | 114.02 | 159.11 | 112.80 | 128.64 | 75.09 | 3.16 | 125.62 | 67.24 |

## Expected Nov-Dec error, re-weighted to its mix of lanes

Each test row is put in one of four groups by how often its lane and equipment, and its cities, appear in that test's training rows; Nov-Dec rows are grouped against all labelled rows. Shares of rows (%) (lane_mix_shares_pct.csv):

| rows | lane and equipment seen 5+ times | lane and equipment seen 1-4 times | lane and equipment never seen, both cities seen | touches a city never seen |
|---|---|---|---|---|
| may_jun | 17.89 | 64.17 | 17.94 | 0.00 |
| jul_aug | 34.70 | 55.07 | 10.23 | 0.00 |
| sep_oct | 47.91 | 46.04 | 6.06 | 0.00 |
| unseen_city | 0.00 | 0.00 | 0.00 | 100.00 |
| oct_after_sep | 52.40 | 42.80 | 4.80 | 0.00 |
| oct_skip_sep | 47.74 | 46.28 | 5.98 | 0.00 |
| Nov-Dec against all labelled | 49.71 | 34.86 | 3.38 | 12.06 |

MAE of the final configuration by group and test (error_by_lane_mix.csv):

| test | lane_mix | rows | MAE_all | MAE_clean |
|---|---|---|---|---|
| may_jun | lane and equipment seen 5+ times | 1,735 | 109.90 | 72.00 |
| may_jun | lane and equipment seen 1-4 times | 6,222 | 140.83 | 82.12 |
| may_jun | lane and equipment never seen, both cities seen | 1,739 | 136.48 | 86.63 |
| jul_aug | lane and equipment seen 5+ times | 3,356 | 109.59 | 41.87 |
| jul_aug | lane and equipment seen 1-4 times | 5,326 | 92.19 | 45.88 |
| jul_aug | lane and equipment never seen, both cities seen | 989 | 78.61 | 48.89 |
| sep_oct | lane and equipment seen 5+ times | 4,562 | 88.17 | 32.40 |
| sep_oct | lane and equipment seen 1-4 times | 4,384 | 96.01 | 38.00 |
| sep_oct | lane and equipment never seen, both cities seen | 577 | 84.62 | 40.88 |
| unseen_city | touches a city never seen | 2,516 | 98.58 | 39.78 |

Expected Nov-Dec MAE = sum over groups of (Nov-Dec share x the group's MAE), where a group's MAE is the plain mean over the forward tests that contain it; "touches a city never seen" occurs only in the unseen-city test, so its MAE comes from there. "forward_test_average" is the same model's plain average over the three forward tests, for comparison (expected_nov_dec_mae.csv):

| metric | lane and equipment seen 5+ times (MAE) | lane and equipment seen 1-4 times (MAE) | lane and equipment never seen, both cities seen (MAE) | touches a city never seen (MAE) | expected_nov_dec | forward_test_average |
|---|---|---|---|---|---|---|
| MAE_all | 102.55 | 109.68 | 99.90 | 98.58 | 104.47 | 107.64 |
| MAE_clean | 48.75 | 55.33 | 58.80 | 39.78 | 50.30 | 53.80 |

## Tests

| test | description | train_period | test_period | train_rows | test_rows | used_to_choose | held_out_cities |
|---|---|---|---|---|---|---|---|
| may_jun | Jan-Apr to May-Jun | 2025-01-01 to 2025-04-30 | 2025-05-01 to 2025-06-30 | 19,110 | 9,696 | configuration |  |
| jul_aug | Jan-Jun to Jul-Aug | 2025-01-01 to 2025-06-30 | 2025-07-01 to 2025-08-31 | 28,806 | 9,671 | configuration |  |
| sep_oct | Jan-Aug to Sep-Oct | 2025-01-01 to 2025-08-31 | 2025-09-01 to 2025-10-31 | 38,477 | 9,523 | configuration |  |
| unseen_city | Unseen cities (Jan-Aug to Sep-Oct) | 2025-01-01 to 2025-08-31 | 2025-09-01 to 2025-10-31 | 28,431 | 2,516 | no | Bakersfield, Hartford, Memphis, New York, San Antonio, Toledo, Tulsa, Washington |
| oct_after_sep | Jan-Sep to Oct (used to set the weight) | 2025-01-01 to 2025-09-30 | 2025-10-01 to 2025-10-31 | 43,147 | 4,853 | blend weight |  |
| oct_skip_sep | Jan-Aug to Oct (report only) | 2025-01-01 to 2025-08-31 | 2025-10-01 to 2025-10-31 | 38,477 | 4,853 | no |  |

Held-out cities in the unseen-city test (seed 42): Bakersfield, Hartford, Memphis, New York, San Antonio, Toledo, Tulsa, Washington. Everything a model learns (repair values, lane medians, suspect-price references, history encodings, scalers, encodings, weights) is fitted on the training part of each test only. One caveat: the out-of-fold lane and city history of a training row uses shuffled folds within the training window, so it can draw on prices from later in that window, while a test row's history uses only earlier months. The size of this effect is not measured; two of the six index-member configurations use history.

## How the configuration was chosen

1. **Pool**: every configuration run. Raw quote_signal is run as evidence and is not eligible: its daily level rises with the price in the last month of every labelled quarter and is flat in Nov-Dec (evidence_quote_signal.csv), so a gain measured through it may not carry over. Its within-day part is eligible.
2. **Lowest average MAE** on all test rows over the three forward tests, with equal weight, leads.
3. **Close means simpler.** Two configurations are close when the 95% interval of the difference in their average MAE contains zero. The contenders are the leader and every eligible configuration close to it; a contender that another contender beats (interval entirely above zero) is out. The simplest remaining contender wins: model first (baseline, linear, gbm, linear_gbm), then fewer optional inputs, then treatment (keep, drop, robust), then lower average MAE.
4. **Each input earns its place.** Each optional input of the winner is removed in turn, the others held. If removing one does not measurably worsen the average (interval contains zero), the one whose removal costs least is dropped, and the step repeats until every remaining input is measurably useful.
5. **Averaging.** The average of the contenders' predictions counts as one more configuration, more complex than any single one; it replaces the result of step 4 only if it measurably beats it.
6. **Blend.** The result of steps 1 to 5 (the index member) is blended with the result of the same rule with market_index's level excluded (the no-index member). The weight is a judgement made after the members' Sep-Oct errors were known (see Step 6 below).
7. The unseen-city test and the two October checks are reported and never used to choose (except that the Jan-Sep to Oct check is one of the two tests the blend weight criterion uses). Steps 1 to 4 repeat until no new configuration is run.

Top 15 of 186 by average MAE (all of them in selection.csv):

| stage | model | treatment | features | eligible | may_jun_MAE | jul_aug_MAE | sep_oct_MAE | average_MAE | diff_vs_leader | ci_low | ci_high | close_to_leader | beaten_by_a_contender | chosen |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | linear_gbm | drop | no_trend+market_index+quote_signal+market_dev_trailing+early_year_jan_feb+quarter_end |  | 96.89 | 97.97 | 115.44 | 103.43 | -2.01 | -3.46 | -0.62 |  |  |  |
| 2 | linear_gbm | drop | no_trend+market_index+quote_signal+market_dev_trailing+early_year_jan_feb |  | 96.68 | 98.61 | 117.78 | 104.35 | -1.09 | -3.06 | 0.82 |  |  |  |
| 2 | linear_gbm | drop | no_trend+market_index+quote_signal+market_dev_trailing+early_year_ramp+quarter_end |  | 96.10 | 101.04 | 118.53 | 105.22 | -0.22 | -1.91 | 1.47 |  |  |  |
| 2 | linear_gbm | drop | no_trend+market_index+quote_signal+early_year_jan_feb+quarter_end |  | 94.72 | 101.65 | 119.72 | 105.36 | -0.08 | -1.63 | 1.47 |  |  |  |
| 3 | gbm | drop | no_trend+market_index+market_dev_trailing+early_year_ramp+quarter_end+lane_history+recency180 | yes | 112.38 | 92.62 | 111.33 | 105.44 | 0.00 | 0.00 | 0.00 | yes |  |  |
| 2 | linear_gbm | drop | no_trend+market_index+market_dev_trailing+early_year_jan_feb+quarter_end+quote_within_day | yes | 102.28 | 94.95 | 119.49 | 105.57 | 0.13 | -1.06 | 1.32 | yes |  |  |
| 3 | linear_gbm | drop | no_trend+market_index+market_dev_trailing+early_year_ramp+quarter_end+lane_history+recency180 | yes | 104.21 | 97.27 | 115.27 | 105.58 | 0.14 | -1.11 | 1.32 | yes |  |  |
| 3 | gbm | drop | no_trend+market_index+market_dev_trailing+early_year_ramp+quarter_end+recency180 | yes | 112.39 | 92.73 | 111.86 | 105.66 | 0.22 | -0.02 | 0.44 | yes |  | yes |
| 4 | gbm | drop | no_trend+market_index+market_dev_trailing+early_year_ramp+quarter_end+lane_history+recency365 | yes | 112.07 | 93.28 | 111.87 | 105.74 | 0.30 | 0.07 | 0.52 |  |  |  |
| 3 | gbm | drop | no_trend+market_index+market_dev_trailing+early_year_ramp+quarter_end+lane_history | yes | 112.51 | 92.48 | 112.58 | 105.86 | 0.41 | 0.16 | 0.68 |  |  |  |
| 3 | gbm | drop | no_trend+market_index+market_dev_trailing+early_year_ramp+quarter_end+recency365 | yes | 112.36 | 92.86 | 112.38 | 105.87 | 0.42 | 0.21 | 0.65 |  |  |  |
| 2 | gbm | drop | no_trend+market_index+quote_signal+market_dev_trailing+early_year_ramp+quarter_end |  | 105.33 | 104.61 | 107.80 | 105.91 | 0.47 | -1.17 | 2.11 |  |  |  |
| 2 | linear_gbm | drop | no_trend+market_index+quote_signal+market_dev_trailing+early_year_ramp |  | 95.68 | 100.88 | 121.43 | 105.99 | 0.55 | -1.63 | 2.56 |  |  |  |
| 2 | gbm | drop | no_trend+market_index+market_dev_trailing+early_year_ramp+quarter_end | yes | 112.76 | 92.96 | 112.35 | 106.03 | 0.58 | 0.28 | 0.89 |  |  |  |
| 4 | gbm | drop | no_trend+market_index+quote_signal+market_dev_trailing+early_year_ramp+quarter_end+recency180 |  | 106.62 | 102.53 | 109.38 | 106.18 | 0.73 | -0.78 | 2.27 |  |  |  |

### Step 4: each input earns its place (earn_its_place.csv)

| step | from | remove | average_MAE_with | average_MAE_without | cost_of_removing | ci_low | ci_high | measurably_useful | dropped |
|---|---|---|---|---|---|---|---|---|---|
| 1 | gbm \| drop \| no_trend+market_index+market_dev_trailing+early_year_ramp+quarter_end+recency180 | market_index | 105.66 | 132.14 | 26.48 | 22.24 | 30.74 | yes |  |
| 1 | gbm \| drop \| no_trend+market_index+market_dev_trailing+early_year_ramp+quarter_end+recency180 | market_deviation | 105.66 | 106.74 | 1.08 | 0.40 | 1.71 | yes |  |
| 1 | gbm \| drop \| no_trend+market_index+market_dev_trailing+early_year_ramp+quarter_end+recency180 | early_year | 105.66 | 115.11 | 9.45 | 7.96 | 10.97 | yes |  |
| 1 | gbm \| drop \| no_trend+market_index+market_dev_trailing+early_year_ramp+quarter_end+recency180 | quarter_end | 105.66 | 109.94 | 4.28 | 2.29 | 6.39 | yes |  |
| 1 | gbm \| drop \| no_trend+market_index+market_dev_trailing+early_year_ramp+quarter_end+recency180 | recency | 105.66 | 106.03 | 0.36 | 0.07 | 0.67 | yes |  |

### Step 5: averaging the contenders (ensemble.csv)

| rule | configuration | members | may_jun_MAE | jul_aug_MAE | sep_oct_MAE | unseen_city_MAE | average_MAE | average_MAE_clean | single_choice | single_average_MAE | single_minus_ensemble | ci_low | ci_high | ensemble_adopted |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| rule | ensemble \| 6 members \| gbm \| drop \| no_trend+market_index+market_dev_trailing+early_year_ramp+quarter_end+lane_history+recency180; gbm \| drop \| no_trend+market_index+market_dev_trailing+early_year_ramp+quarter_end+quote_within_day+recency180; gbm \| drop \| no_trend+market_index+market_dev_trailing+early_year_ramp+quarter_end+recency180; linear_gbm \| drop \| no_trend+market_index+market_dev_trailing+early_year_jan_feb+quarter_end+quote_within_day; linear_gbm \| drop \| no_trend+market_index+market_dev_trailing+early_year_jan_feb+quote_within_day; linear_gbm \| drop \| no_trend+market_index+market_dev_trailing+early_year_ramp+quarter_end+lane_history+recency180 | 6 | 105.26 | 90.33 | 113.91 | 124.01 | 103.16 | 49.27 | gbm \| drop \| no_trend+market_index+market_dev_trailing+early_year_ramp+quarter_end+recency180 | 105.66 | 2.50 | 1.94 | 3.05 | yes |
| market_index level excluded (no-index member of the blend) | ensemble \| 4 members \| linear_gbm \| drop \| no_trend+early_year_jan_feb; linear_gbm \| drop \| no_trend+early_year_jan_feb+quarter_end; linear_gbm \| drop \| no_trend+early_year_jan_feb+quarter_end+quote_within_day; linear_gbm \| drop \| no_trend+early_year_ramp+quarter_end+quote_within_day | 4 | 146.14 | 106.67 | 94.96 | 102.33 | 115.92 | 62.20 | linear_gbm \| drop \| no_trend+early_year_jan_feb | 116.87 |  |  |  |  |

### How well choosing on two tests transfers to the third (selection_leave_one_test_out.csv)

For each forward test held out, the eligible configuration with the lowest average MAE on the other two, its MAE and rank on the held-out test, the best MAE there, and the median configuration on each side. A pick that ranks far down on the held-out test means the tests disagree about what works, and the final score is optimistic.

| held_out_test | chosen_on | configuration | average_on_choosing_tests | median_config_on_choosing_tests | MAE_on_held_out | rank_on_held_out | configurations | best_on_held_out | median_config_on_held_out |
|---|---|---|---|---|---|---|---|---|---|
| may_jun | jul_aug + sep_oct | linear_gbm \| drop \| no_trend+early_year_ramp+quarter_end | 99.57 | 109.17 | 156.00 | 109 | 126 | 91.84 | 112.51 |
| jul_aug | may_jun + sep_oct | linear_gbm \| drop \| trend+market_index | 101.03 | 120.29 | 206.67 | 118 | 126 | 92.02 | 104.41 |
| sep_oct | may_jun + jul_aug | linear_gbm \| drop \| no_trend+market_index+market_dev_trailing+early_year_jan_feb+quarter_end+quote_within_day | 98.61 | 107.60 | 119.49 | 70 | 126 | 93.33 | 117.51 |

## Step 6: the blend

Why: the rule's result (index member) relies on market_index's level, the input whose behaviour differs most in Nov-Dec (shift check below). On the tests whose index level is closest to Nov-Dec's (Sep-Oct and Jan-Sep to Oct) it predicts too low, and the no-index member slightly too high. The weight is a judgement, not a pre-registered rule: the members' Sep-Oct errors were known, and one 50/50 blend of two single models had been evaluated, before the criterion was written. The deciding tests are Sep-Oct and Jan-Sep to Oct because their market_index level (Sep-Oct mean 0.926) matches Nov-Dec's (0.927). The criterion: 0.5, unless another weight of 0, 0.25, 0.75 or 1 is measurably better than 0.5 on both deciding tests (interval of the MAE difference entirely below zero); if several qualify, the lowest mean MAE on those two tests. Their scores are therefore in-sample for the weight. The rule's own answer without this step is the index member alone (headline table); the three-test average would prefer a weight near 0.7 (weight curve below). Evidence (blend_weight_criterion.csv):

| weight_on_index | test | MAE_all | minus_weight_0.5 | ci_low | ci_high | measurably_better_than_0.5 | chosen |
|---|---|---|---|---|---|---|---|
| 0.00 | sep_oct | 94.96 | 1.03 | -1.74 | 4.07 |  |  |
| 0.00 | oct_after_sep | 95.41 | -0.78 | -2.46 | 1.28 |  |  |
| 0.25 | sep_oct | 91.56 | -2.37 | -3.82 | -0.71 | yes | yes |
| 0.25 | oct_after_sep | 94.62 | -1.57 | -2.50 | -0.44 | yes | yes |
| 0.50 | sep_oct | 93.93 | 0.00 | 0.00 | 0.00 |  |  |
| 0.50 | oct_after_sep | 96.19 | 0.00 | 0.00 | 0.00 |  |  |
| 0.75 | sep_oct | 101.78 | 7.84 | 6.31 | 9.21 |  |  |
| 0.75 | oct_after_sep | 99.96 | 3.77 | 2.45 | 4.91 |  |  |
| 1.00 | sep_oct | 113.91 | 19.98 | 17.19 | 22.47 |  |  |
| 1.00 | oct_after_sep | 105.49 | 9.30 | 6.58 | 11.69 |  |  |

The cost, on the three-test average (blend_by_weight_three_test_average.csv; "minus" columns are the blend minus each member, with intervals):

| weight_on_index | average_MAE_all | average_MAE_clean | average_MAPE_pct_clean | average_RMSE_all | average_bias_pct | minus_no_index | ci_low_vs_no_index | ci_high_vs_no_index | minus_index | ci_low_vs_index | ci_high_vs_index |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.00 | 115.92 | 62.20 | 2.52 | 630.91 | -0.69 | 0.00 | 0.00 | 0.00 | 12.76 | 10.47 | 15.08 |
| 0.25 | 107.64 | 53.80 | 2.19 | 629.75 | -0.86 | -8.29 | -9.02 | -7.58 | 4.47 | 2.70 | 6.28 |
| 0.50 | 102.54 | 48.63 | 2.00 | 629.17 | -1.04 | -13.39 | -14.79 | -12.08 | -0.63 | -1.93 | 0.62 |
| 0.75 | 101.08 | 47.15 | 1.97 | 629.16 | -1.23 | -14.84 | -16.77 | -12.97 | -2.09 | -2.79 | -1.43 |
| 1.00 | 103.16 | 49.27 | 2.08 | 629.72 | -1.41 | -12.76 | -15.08 | -10.47 | 0.00 | 0.00 | 0.00 |

Each weight on each test (blend_by_weight.csv has every metric):

| weight_on_index | test | MAE_all | MAE_clean | MAPE_pct_clean | RMSE_all | bias_pct | within_2pct | within_5pct | minus_no_index | ci_low_vs_no_index | ci_high_vs_no_index | minus_index | ci_low_vs_index | ci_high_vs_index |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.00 | may_jun | 146.14 | 92.87 | 3.67 | 644.88 | -3.71 | 22.61 | 74.37 | 0.00 | 0.00 | 0.00 | 40.88 | 37.05 | 44.67 |
| 0.00 | jul_aug | 106.67 | 54.78 | 2.23 | 620.16 | 0.96 | 50.64 | 94.33 | 0.00 | 0.00 | 0.00 | 16.33 | 13.49 | 19.32 |
| 0.00 | sep_oct | 94.96 | 38.96 | 1.65 | 627.71 | 0.68 | 67.62 | 98.05 | 0.00 | 0.00 | 0.00 | -18.94 | -23.85 | -13.28 |
| 0.00 | oct_after_sep | 95.41 | 34.76 | 1.49 | 644.64 | 0.30 | 73.35 | 98.62 | 0.00 | 0.00 | 0.00 | -10.08 | -13.97 | -5.34 |
| 0.00 | oct_skip_sep | 95.58 | 34.95 | 1.49 | 644.35 | 0.37 | 73.14 | 98.47 | 0.00 | 0.00 | 0.00 | -25.01 | -30.96 | -18.22 |
| 0.00 | unseen_city | 102.33 | 43.60 | 1.81 | 658.52 | 0.66 | 63.18 | 97.05 | 0.00 | 0.00 | 0.00 | -21.68 | -27.50 | -15.31 |
| 0.25 | may_jun | 134.51 | 81.12 | 3.22 | 641.39 | -3.20 | 29.97 | 81.62 | -11.63 | -12.43 | -10.81 | 29.26 | 26.20 | 32.29 |
| 0.25 | jul_aug | 96.84 | 44.79 | 1.84 | 619.33 | 0.65 | 60.85 | 97.37 | -9.83 | -11.24 | -8.33 | 6.51 | 4.58 | 8.64 |
| 0.25 | sep_oct | 91.56 | 35.49 | 1.52 | 628.54 | -0.04 | 70.84 | 99.03 | -3.40 | -4.89 | -2.05 | -22.34 | -26.09 | -18.10 |
| 0.25 | oct_after_sep | 94.62 | 33.93 | 1.47 | 645.35 | -0.12 | 73.27 | 98.99 | -0.80 | -1.80 | 0.03 | -10.87 | -14.20 | -7.04 |
| 0.25 | oct_skip_sep | 94.20 | 33.53 | 1.45 | 645.45 | -0.33 | 73.41 | 99.25 | -1.38 | -3.66 | 0.43 | -26.39 | -30.65 | -21.59 |
| 0.25 | unseen_city | 98.58 | 39.78 | 1.69 | 659.43 | -0.10 | 65.72 | 97.78 | -3.74 | -5.33 | -2.25 | -25.43 | -30.35 | -20.16 |
| 0.50 | may_jun | 123.50 | 69.98 | 2.80 | 638.29 | -2.70 | 38.23 | 86.99 | -22.64 | -24.32 | -20.98 | 18.25 | 16.07 | 20.44 |
| 0.50 | jul_aug | 90.18 | 38.03 | 1.60 | 619.09 | 0.33 | 68.06 | 98.70 | -16.48 | -18.88 | -13.90 | -0.15 | -1.65 | 1.45 |
| 0.50 | sep_oct | 93.93 | 37.88 | 1.61 | 630.11 | -0.76 | 68.23 | 98.54 | -1.03 | -4.07 | 1.74 | -19.98 | -22.47 | -17.19 |
| 0.50 | oct_after_sep | 96.19 | 35.52 | 1.55 | 646.33 | -0.54 | 70.21 | 98.97 | 0.78 | -1.28 | 2.46 | -9.30 | -11.69 | -6.58 |
| 0.50 | oct_skip_sep | 98.45 | 37.83 | 1.64 | 647.22 | -1.03 | 67.15 | 98.91 | 2.87 | -1.63 | 6.45 | -22.14 | -24.68 | -19.41 |
| 0.50 | unseen_city | 101.74 | 42.97 | 1.81 | 661.25 | -0.86 | 63.02 | 96.97 | -0.59 | -3.92 | 2.39 | -22.27 | -25.55 | -18.86 |
| 0.75 | may_jun | 113.55 | 59.92 | 2.43 | 635.61 | -2.20 | 47.55 | 91.10 | -32.59 | -35.22 | -29.93 | 8.30 | 7.11 | 9.48 |
| 0.75 | jul_aug | 87.91 | 35.70 | 1.55 | 619.43 | 0.01 | 70.28 | 98.76 | -18.76 | -21.62 | -15.79 | -2.43 | -3.46 | -1.39 |
| 0.75 | sep_oct | 101.78 | 45.82 | 1.92 | 632.43 | -1.49 | 58.38 | 96.89 | 6.81 | 2.17 | 10.81 | -12.13 | -13.33 | -10.86 |
| 0.75 | oct_after_sep | 99.96 | 39.34 | 1.71 | 647.56 | -0.97 | 64.84 | 98.32 | 4.55 | 1.25 | 7.26 | -5.53 | -6.80 | -4.10 |
| 0.75 | oct_skip_sep | 107.72 | 47.23 | 2.03 | 649.65 | -1.73 | 54.12 | 97.19 | 12.14 | 5.98 | 17.25 | -12.87 | -13.99 | -11.72 |
| 0.75 | unseen_city | 110.83 | 52.19 | 2.15 | 663.99 | -1.63 | 53.53 | 94.19 | 8.51 | 3.56 | 13.03 | -13.18 | -14.72 | -11.59 |
| 1.00 | may_jun | 105.26 | 51.54 | 2.13 | 633.33 | -1.71 | 55.44 | 93.72 | -40.88 | -44.67 | -37.05 | 0.00 | 0.00 | 0.00 |
| 1.00 | jul_aug | 90.33 | 38.15 | 1.69 | 620.35 | -0.31 | 65.71 | 97.84 | -16.33 | -19.32 | -13.49 | 0.00 | 0.00 | 0.00 |
| 1.00 | sep_oct | 113.91 | 58.12 | 2.41 | 635.49 | -2.22 | 44.46 | 93.52 | 18.94 | 13.28 | 23.85 | 0.00 | 0.00 | 0.00 |
| 1.00 | oct_after_sep | 105.49 | 44.96 | 1.94 | 649.05 | -1.39 | 57.07 | 97.40 | 10.08 | 5.34 | 13.97 | 0.00 | 0.00 | 0.00 |
| 1.00 | oct_skip_sep | 120.59 | 60.30 | 2.56 | 652.74 | -2.44 | 38.42 | 93.65 | 25.01 | 18.22 | 30.96 | 0.00 | 0.00 | 0.00 |
| 1.00 | unseen_city | 124.01 | 65.56 | 2.66 | 667.61 | -2.41 | 40.13 | 88.94 | 21.68 | 15.31 | 27.50 | 0.00 | 0.00 | 0.00 |

Weight curve, report only (blend_weight_curve.csv, figures/blend_weight_curve.png): MAE on all rows at every weight from 0 to 1 in steps of 0.05, and each weight minus the chosen one on the October-like tests:

| weight_on_index | may_jun_MAE | jul_aug_MAE | sep_oct_MAE | oct_after_sep_MAE | oct_skip_sep_MAE | unseen_city_MAE | three_test_average_MAE | sep_oct_minus_chosen | sep_oct_ci_low | sep_oct_ci_high | oct_after_sep_minus_chosen | oct_after_sep_ci_low | oct_after_sep_ci_high | oct_skip_sep_minus_chosen | oct_skip_sep_ci_low | oct_skip_sep_ci_high | three_test_average_minus_chosen | three_test_average_ci_low | three_test_average_ci_high |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.00 | 146.14 | 106.67 | 94.96 | 95.41 | 95.58 | 102.33 | 115.92 | 3.40 | 2.05 | 4.89 | 0.80 | -0.03 | 1.80 | 1.38 | -0.43 | 3.66 | 8.29 | 7.58 | 9.02 |
| 0.05 | 143.78 | 104.51 | 93.84 | 95.05 | 94.84 | 101.12 | 114.04 | 2.27 | 1.17 | 3.46 | 0.44 | -0.24 | 1.25 | 0.63 | -0.83 | 2.48 | 6.40 | 5.84 | 6.99 |
| 0.10 | 141.43 | 102.44 | 92.93 | 94.81 | 94.33 | 100.15 | 112.27 | 1.37 | 0.52 | 2.27 | 0.19 | -0.32 | 0.81 | 0.13 | -0.98 | 1.53 | 4.63 | 4.21 | 5.07 |
| 0.15 | 139.10 | 100.46 | 92.25 | 94.65 | 94.06 | 99.38 | 110.61 | 0.69 | 0.12 | 1.31 | 0.04 | -0.31 | 0.45 | -0.14 | -0.89 | 0.80 | 2.97 | 2.69 | 3.26 |
| 0.20 | 136.80 | 98.60 | 91.79 | 94.58 | 94.03 | 98.85 | 109.06 | 0.23 | -0.05 | 0.54 | -0.03 | -0.20 | 0.18 | -0.18 | -0.56 | 0.29 | 1.43 | 1.29 | 1.57 |
| 0.25 | 134.51 | 96.84 | 91.56 | 94.62 | 94.20 | 98.58 | 107.64 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| 0.30 | 132.25 | 95.20 | 91.56 | 94.73 | 94.59 | 98.55 | 106.34 | -0.00 | -0.32 | 0.28 | 0.11 | -0.10 | 0.29 | 0.38 | -0.10 | 0.77 | -1.30 | -1.44 | -1.17 |
| 0.35 | 130.02 | 93.69 | 91.78 | 94.94 | 95.21 | 98.88 | 105.16 | 0.22 | -0.42 | 0.80 | 0.33 | -0.11 | 0.68 | 1.01 | 0.05 | 1.77 | -2.47 | -2.75 | -2.20 |
| 0.40 | 127.81 | 92.35 | 92.26 | 95.26 | 96.06 | 99.53 | 104.14 | 0.70 | -0.28 | 1.58 | 0.65 | -0.01 | 1.18 | 1.86 | 0.44 | 3.00 | -3.50 | -3.91 | -3.10 |
| 0.45 | 125.64 | 91.18 | 92.98 | 95.69 | 97.15 | 100.51 | 103.27 | 1.42 | 0.09 | 2.59 | 1.07 | 0.18 | 1.79 | 2.94 | 1.09 | 4.46 | -4.37 | -4.91 | -3.84 |
| 0.50 | 123.50 | 90.18 | 93.93 | 96.19 | 98.45 | 101.74 | 102.54 | 2.37 | 0.71 | 3.82 | 1.57 | 0.44 | 2.50 | 4.25 | 1.97 | 6.14 | -5.10 | -5.77 | -4.45 |
| 0.55 | 121.40 | 89.35 | 95.09 | 96.77 | 99.96 | 103.19 | 101.95 | 3.53 | 1.56 | 5.27 | 2.16 | 0.76 | 3.29 | 5.76 | 3.09 | 8.00 | -5.69 | -6.48 | -4.91 |
| 0.60 | 119.35 | 88.69 | 96.47 | 97.45 | 101.67 | 104.85 | 101.50 | 4.91 | 2.62 | 6.90 | 2.83 | 1.18 | 4.20 | 7.47 | 4.43 | 10.03 | -6.14 | -7.04 | -5.23 |
| 0.65 | 117.36 | 88.22 | 98.05 | 98.20 | 103.54 | 106.68 | 101.21 | 6.49 | 3.90 | 8.73 | 3.59 | 1.68 | 5.16 | 9.33 | 5.97 | 12.23 | -6.42 | -7.45 | -5.40 |
| 0.70 | 115.43 | 87.97 | 99.82 | 99.05 | 105.54 | 108.67 | 101.07 | 8.26 | 5.37 | 10.77 | 4.43 | 2.24 | 6.23 | 11.34 | 7.62 | 14.52 | -6.57 | -7.69 | -5.43 |
| 0.75 | 113.55 | 87.91 | 101.78 | 99.96 | 107.72 | 110.83 | 101.08 | 10.21 | 7.08 | 12.98 | 5.34 | 2.86 | 7.38 | 13.51 | 9.54 | 16.95 | -6.56 | -7.80 | -5.32 |
| 0.80 | 111.75 | 88.03 | 103.90 | 100.95 | 110.06 | 113.15 | 101.23 | 12.34 | 8.94 | 15.35 | 6.33 | 3.57 | 8.61 | 15.85 | 11.62 | 19.53 | -6.41 | -7.77 | -5.07 |
| 0.85 | 110.01 | 88.32 | 106.19 | 101.99 | 112.51 | 115.62 | 101.51 | 14.63 | 10.98 | 17.84 | 7.37 | 4.36 | 9.87 | 18.30 | 13.89 | 22.16 | -6.13 | -7.59 | -4.67 |
| 0.90 | 108.34 | 88.80 | 108.63 | 103.10 | 115.09 | 118.29 | 101.92 | 17.06 | 13.20 | 20.48 | 8.48 | 5.21 | 11.23 | 20.89 | 16.27 | 24.89 | -5.72 | -7.29 | -4.14 |
| 0.95 | 106.75 | 89.47 | 111.20 | 104.27 | 117.80 | 121.08 | 102.48 | 19.64 | 15.57 | 23.23 | 9.65 | 6.09 | 12.69 | 23.59 | 18.86 | 27.74 | -5.16 | -6.85 | -3.49 |
| 1.00 | 105.26 | 90.33 | 113.91 | 105.49 | 120.59 | 124.01 | 103.16 | 22.34 | 18.10 | 26.09 | 10.87 | 7.04 | 14.20 | 26.39 | 21.59 | 30.65 | -4.47 | -6.28 | -2.70 |

The no-index member is a judgement, not a rule result. It averages the contenders of the rule without market_index's level, like the index member; but rule step 5 would keep that rule's single winner, because the average does not measurably beat it on the three-test average (last row below). The average was preferred for its Nov-Dec-like rows (Sep-Oct and the October checks). Inside the blend at the chosen weight, against using the single winner instead (blend_no_index_member_check.csv; the unseen-city row is reported, not a reason):

| test | final_MAE | with_single_no_index_MAE | final_minus_other | ci_low | ci_high |
|---|---|---|---|---|---|
| sep_oct | 91.56 | 93.45 | -1.89 | -2.57 | -1.30 |
| oct_after_sep | 94.62 | 95.39 | -0.77 | -0.98 | -0.57 |
| oct_skip_sep | 94.20 | 94.66 | -0.45 | -0.70 | -0.24 |
| unseen_city | 98.58 | 100.72 | -2.13 | -3.08 | -1.27 |
| three-test average | 107.64 | 108.17 | -0.53 | -1.38 | 0.33 |

What the weight changes in the final predictions: each weight against the chosen one, on the 12,000 validation loads and the 31 December chart rows (check_weight_effect_on_predictions.csv):

| weight_on_index | against_weight | validation_signed_median_pct | validation_signed_mean_pct | validation_absolute_median_pct | validation_absolute_p95_pct | validation_absolute_max_pct | december_chart_mean_change_dollars | december_chart_mean_change_pct |
|---|---|---|---|---|---|---|---|---|
| 0.000 | 0.250 | 0.265 | 0.249 | 0.270 | 0.566 | 1.994 | 3.072 | 0.368 |
| 0.500 | 0.250 | -0.265 | -0.249 | 0.270 | 0.566 | 1.994 | -3.072 | -0.368 |
| 0.700 | 0.250 | -0.477 | -0.448 | 0.486 | 1.019 | 3.589 | -5.529 | -0.662 |
| 1 | 0.250 | -0.794 | -0.747 | 0.810 | 1.698 | 5.982 | -9.215 | -1.104 |

The gap between the members (no-index minus index, mean log error in %, rows without suspect prices) shrinks as more low-index months enter training. The final fit has seen September and October, so the Sep-Oct gap and bias are an upper bound for it. For the final fit there are no prices, so its gap is the mean log ratio of the two members' predictions (check_member_gap.csv):

| where | trained_on | index_member_mean_log_error_pct | no_index_member_mean_log_error_pct | gap_no_index_minus_index_pct |
|---|---|---|---|---|
| may_jun | 2025-01-01 to 2025-04-30 | -1.707 | -3.707 | -2.000 |
| jul_aug | 2025-01-01 to 2025-06-30 | -0.312 | 0.956 | 1.268 |
| sep_oct | 2025-01-01 to 2025-08-31 | -2.224 | 0.682 | 2.906 |
| oct_after_sep | 2025-01-01 to 2025-09-30 | -1.393 | 0.302 | 1.695 |
| oct_skip_sep | 2025-01-01 to 2025-08-31 | -2.445 | 0.370 | 2.815 |
| unseen_city | 2025-01-01 to 2025-08-31 | -2.409 | 0.657 | 3.066 |
| final fit: 12,000 validation loads | 2025-01-01 to 2025-10-31 |  |  | 1.000 |
| final fit: 31 December chart rows | 2025-01-01 to 2025-10-31 |  |  | 1.478 |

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
| gbm | none | gbm \| drop \| no_trend+early_year_jan_feb+quarter_end | 145.69 | 107.17 | 98.70 | 103.45 | 117.19 | 0.00 | 0.00 | 0.00 |
| gbm | raw | gbm \| drop \| no_trend+quote_signal+early_year_jan_feb+quarter_end | 121.48 | 113.34 | 90.47 | 96.28 | 108.43 | 8.76 | 7.21 | 10.33 |
| gbm | within-day | gbm \| drop \| no_trend+early_year_jan_feb+quarter_end+quote_within_day | 147.15 | 111.43 | 97.27 | 101.97 | 118.62 | -1.43 | -2.55 | -0.28 |
| linear_gbm | none | linear_gbm \| drop \| no_trend+early_year_jan_feb+quarter_end | 144.75 | 105.36 | 97.84 | 105.38 | 115.98 | 0.00 | 0.00 | 0.00 |
| linear_gbm | raw | linear_gbm \| drop \| no_trend+quote_signal+early_year_jan_feb+quarter_end | 121.56 | 108.38 | 95.00 | 101.94 | 108.31 | 7.67 | 6.56 | 8.76 |
| linear_gbm | within-day | linear_gbm \| drop \| no_trend+early_year_jan_feb+quarter_end+quote_within_day | 143.92 | 110.69 | 95.23 | 102.45 | 116.61 | -0.63 | -1.76 | 0.47 |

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

These use all labelled months, including the June and September quarter ends inside test periods, and the marker's existence and 7-day width were found from them; so its measured value in the tests is partly in-sample. March is the one quarter end every forward test trains on. Measured with the cleaner, lane references and weekday cycle fitted on January to April only (data_quality_quarter_end_march_only.csv):

| fitted_on | quarter_end_month | rest_of_month | last_7_days | change_pct | first_7_days_next_month |
|---|---|---|---|---|---|
| 2025-01-01 to 2025-04-30 | 2025-03 | 1.0147 | 1.0426 | 2.7462 | 1.0104 |

All months:

| quarter_end_month | rest_of_month | last_7_days | change_pct | first_7_days_next_month |
|---|---|---|---|---|
| 2025-03 | 0.9924 | 1.0196 | 2.7398 | 0.9870 |
| 2025-06 | 1.0389 | 1.0610 | 2.1283 | 1.0228 |
| 2025-09 | 1.0022 | 1.0197 | 1.7470 | 1.0039 |

## Where the error comes from

The log error of rows without suspect prices split into a day-level part (the mean error of each date: the whole day priced too high or too low) and the within-day part. "MAE with a perfect daily level" removes the day-level part from every prediction (error_decomposition.csv):

| test | model | configuration | rows | log_error_std | day_level_std | within_day_std | day_level_share_of_variance_pct | mean_log_error_pct | MAE_clean | MAE_clean_with_perfect_daily_level |
|---|---|---|---|---|---|---|---|---|---|---|
| may_jun | final | blend \| weight 0.25 on index member \| index: ensemble \| 6 members \| gbm \| drop \| no_trend+market_index+market_dev_trailing+early_year_ramp+quarter_end+lane_history+recency180; gbm \| drop \| no_trend+market_index+market_dev_trailing+early_year_ramp+quarter_end+quote_within_day+recency180; gbm \| drop \| no_trend+market_index+market_dev_trailing+early_year_ramp+quarter_end+recency180; linear_gbm \| drop \| no_trend+market_index+market_dev_trailing+early_year_jan_feb+quarter_end+quote_within_day; linear_gbm \| drop \| no_trend+market_index+market_dev_trailing+early_year_jan_feb+quote_within_day; linear_gbm \| drop \| no_trend+market_index+market_dev_trailing+early_year_ramp+quarter_end+lane_history+recency180 \|\| no-index: ensemble \| 4 members \| linear_gbm \| drop \| no_trend+early_year_jan_feb; linear_gbm \| drop \| no_trend+early_year_jan_feb+quarter_end; linear_gbm \| drop \| no_trend+early_year_jan_feb+quarter_end+quote_within_day; linear_gbm \| drop \| no_trend+early_year_ramp+quarter_end+quote_within_day | 9,571 | 0.0215 | 0.0135 | 0.0167 | 39.6878 | -3.2025 | 81.1151 | 31.7818 |
| may_jun | index member (the rule's result) | ensemble \| 6 members \| gbm \| drop \| no_trend+market_index+market_dev_trailing+early_year_ramp+quarter_end+lane_history+recency180; gbm \| drop \| no_trend+market_index+market_dev_trailing+early_year_ramp+quarter_end+quote_within_day+recency180; gbm \| drop \| no_trend+market_index+market_dev_trailing+early_year_ramp+quarter_end+recency180; linear_gbm \| drop \| no_trend+market_index+market_dev_trailing+early_year_jan_feb+quarter_end+quote_within_day; linear_gbm \| drop \| no_trend+market_index+market_dev_trailing+early_year_jan_feb+quote_within_day; linear_gbm \| drop \| no_trend+market_index+market_dev_trailing+early_year_ramp+quarter_end+lane_history+recency180 | 9,571 | 0.0214 | 0.0126 | 0.0173 | 34.6150 | -1.7069 | 51.5366 | 32.2422 |
| may_jun | no-index member (rule without market_index level) | ensemble \| 4 members \| linear_gbm \| drop \| no_trend+early_year_jan_feb; linear_gbm \| drop \| no_trend+early_year_jan_feb+quarter_end; linear_gbm \| drop \| no_trend+early_year_jan_feb+quarter_end+quote_within_day; linear_gbm \| drop \| no_trend+early_year_ramp+quarter_end+quote_within_day | 9,571 | 0.0220 | 0.0140 | 0.0170 | 40.3552 | -3.7072 | 92.8720 | 32.4429 |
| may_jun | baseline | baseline \| drop \| no_trend | 9,571 | 0.0465 | 0.0168 | 0.0433 | 13.0914 | -6.1133 | 153.7849 | 80.6364 |
| may_jun | best with a time trend | gbm \| drop \| trend+market_index | 9,571 | 0.0274 | 0.0164 | 0.0219 | 35.8057 | -1.9284 | 60.3653 | 39.5321 |
| jul_aug | final | blend \| weight 0.25 on index member \| index: ensemble \| 6 members \| gbm \| drop \| no_trend+market_index+market_dev_trailing+early_year_ramp+quarter_end+lane_history+recency180; gbm \| drop \| no_trend+market_index+market_dev_trailing+early_year_ramp+quarter_end+quote_within_day+recency180; gbm \| drop \| no_trend+market_index+market_dev_trailing+early_year_ramp+quarter_end+recency180; linear_gbm \| drop \| no_trend+market_index+market_dev_trailing+early_year_jan_feb+quarter_end+quote_within_day; linear_gbm \| drop \| no_trend+market_index+market_dev_trailing+early_year_jan_feb+quote_within_day; linear_gbm \| drop \| no_trend+market_index+market_dev_trailing+early_year_ramp+quarter_end+lane_history+recency180 \|\| no-index: ensemble \| 4 members \| linear_gbm \| drop \| no_trend+early_year_jan_feb; linear_gbm \| drop \| no_trend+early_year_jan_feb+quarter_end; linear_gbm \| drop \| no_trend+early_year_jan_feb+quarter_end+quote_within_day; linear_gbm \| drop \| no_trend+early_year_ramp+quarter_end+quote_within_day | 9,538 | 0.0218 | 0.0125 | 0.0179 | 32.6820 | 0.6461 | 44.7941 | 32.8709 |
| jul_aug | index member (the rule's result) | ensemble \| 6 members \| gbm \| drop \| no_trend+market_index+market_dev_trailing+early_year_ramp+quarter_end+lane_history+recency180; gbm \| drop \| no_trend+market_index+market_dev_trailing+early_year_ramp+quarter_end+quote_within_day+recency180; gbm \| drop \| no_trend+market_index+market_dev_trailing+early_year_ramp+quarter_end+recency180; linear_gbm \| drop \| no_trend+market_index+market_dev_trailing+early_year_jan_feb+quarter_end+quote_within_day; linear_gbm \| drop \| no_trend+market_index+market_dev_trailing+early_year_jan_feb+quote_within_day; linear_gbm \| drop \| no_trend+market_index+market_dev_trailing+early_year_ramp+quarter_end+lane_history+recency180 | 9,538 | 0.0213 | 0.0099 | 0.0188 | 21.6998 | -0.3123 | 38.1452 | 33.8719 |
| jul_aug | no-index member (rule without market_index level) | ensemble \| 4 members \| linear_gbm \| drop \| no_trend+early_year_jan_feb; linear_gbm \| drop \| no_trend+early_year_jan_feb+quarter_end; linear_gbm \| drop \| no_trend+early_year_jan_feb+quarter_end+quote_within_day; linear_gbm \| drop \| no_trend+early_year_ramp+quarter_end+quote_within_day | 9,538 | 0.0252 | 0.0175 | 0.0181 | 48.3278 | 0.9560 | 54.7773 | 33.3661 |
| jul_aug | baseline | baseline \| drop \| no_trend | 9,538 | 0.0463 | 0.0207 | 0.0414 | 20.0666 | -0.9238 | 87.0538 | 75.4217 |
| jul_aug | best with a time trend | gbm \| drop \| trend+market_index | 9,538 | 0.0284 | 0.0065 | 0.0276 | 5.3246 | 4.3310 | 107.9079 | 50.5559 |
| sep_oct | final | blend \| weight 0.25 on index member \| index: ensemble \| 6 members \| gbm \| drop \| no_trend+market_index+market_dev_trailing+early_year_ramp+quarter_end+lane_history+recency180; gbm \| drop \| no_trend+market_index+market_dev_trailing+early_year_ramp+quarter_end+quote_within_day+recency180; gbm \| drop \| no_trend+market_index+market_dev_trailing+early_year_ramp+quarter_end+recency180; linear_gbm \| drop \| no_trend+market_index+market_dev_trailing+early_year_jan_feb+quarter_end+quote_within_day; linear_gbm \| drop \| no_trend+market_index+market_dev_trailing+early_year_jan_feb+quote_within_day; linear_gbm \| drop \| no_trend+market_index+market_dev_trailing+early_year_ramp+quarter_end+lane_history+recency180 \|\| no-index: ensemble \| 4 members \| linear_gbm \| drop \| no_trend+early_year_jan_feb; linear_gbm \| drop \| no_trend+early_year_jan_feb+quarter_end; linear_gbm \| drop \| no_trend+early_year_jan_feb+quarter_end+quote_within_day; linear_gbm \| drop \| no_trend+early_year_ramp+quarter_end+quote_within_day | 9,379 | 0.0192 | 0.0072 | 0.0178 | 13.9309 | -0.0360 | 35.4926 | 32.7391 |
| sep_oct | index member (the rule's result) | ensemble \| 6 members \| gbm \| drop \| no_trend+market_index+market_dev_trailing+early_year_ramp+quarter_end+lane_history+recency180; gbm \| drop \| no_trend+market_index+market_dev_trailing+early_year_ramp+quarter_end+quote_within_day+recency180; gbm \| drop \| no_trend+market_index+market_dev_trailing+early_year_ramp+quarter_end+recency180; linear_gbm \| drop \| no_trend+market_index+market_dev_trailing+early_year_jan_feb+quarter_end+quote_within_day; linear_gbm \| drop \| no_trend+market_index+market_dev_trailing+early_year_jan_feb+quote_within_day; linear_gbm \| drop \| no_trend+market_index+market_dev_trailing+early_year_ramp+quarter_end+lane_history+recency180 | 9,379 | 0.0193 | 0.0075 | 0.0178 | 15.0506 | -2.2238 | 58.1247 | 31.9479 |
| sep_oct | no-index member (rule without market_index level) | ensemble \| 4 members \| linear_gbm \| drop \| no_trend+early_year_jan_feb; linear_gbm \| drop \| no_trend+early_year_jan_feb+quarter_end; linear_gbm \| drop \| no_trend+early_year_jan_feb+quarter_end+quote_within_day; linear_gbm \| drop \| no_trend+early_year_ramp+quarter_end+quote_within_day | 9,379 | 0.0196 | 0.0074 | 0.0181 | 14.3584 | 0.6818 | 38.9642 | 33.5256 |
| sep_oct | baseline | baseline \| drop \| no_trend | 9,379 | 0.0420 | 0.0118 | 0.0403 | 7.8763 | -1.0135 | 80.2796 | 74.9920 |
| sep_oct | best with a time trend | gbm \| drop \| trend+market_index | 9,379 | 0.0235 | 0.0098 | 0.0213 | 17.4392 | -1.9883 | 57.0035 | 37.0907 |
| unseen_city | final | blend \| weight 0.25 on index member \| index: ensemble \| 6 members \| gbm \| drop \| no_trend+market_index+market_dev_trailing+early_year_ramp+quarter_end+lane_history+recency180; gbm \| drop \| no_trend+market_index+market_dev_trailing+early_year_ramp+quarter_end+quote_within_day+recency180; gbm \| drop \| no_trend+market_index+market_dev_trailing+early_year_ramp+quarter_end+recency180; linear_gbm \| drop \| no_trend+market_index+market_dev_trailing+early_year_jan_feb+quarter_end+quote_within_day; linear_gbm \| drop \| no_trend+market_index+market_dev_trailing+early_year_jan_feb+quote_within_day; linear_gbm \| drop \| no_trend+market_index+market_dev_trailing+early_year_ramp+quarter_end+lane_history+recency180 \|\| no-index: ensemble \| 4 members \| linear_gbm \| drop \| no_trend+early_year_jan_feb; linear_gbm \| drop \| no_trend+early_year_jan_feb+quarter_end; linear_gbm \| drop \| no_trend+early_year_jan_feb+quarter_end+quote_within_day; linear_gbm \| drop \| no_trend+early_year_ramp+quarter_end+quote_within_day | 2,477 | 0.0212 | 0.0078 | 0.0198 | 13.4562 | -0.0999 | 39.7800 | 37.1249 |
| unseen_city | index member (the rule's result) | ensemble \| 6 members \| gbm \| drop \| no_trend+market_index+market_dev_trailing+early_year_ramp+quarter_end+lane_history+recency180; gbm \| drop \| no_trend+market_index+market_dev_trailing+early_year_ramp+quarter_end+quote_within_day+recency180; gbm \| drop \| no_trend+market_index+market_dev_trailing+early_year_ramp+quarter_end+recency180; linear_gbm \| drop \| no_trend+market_index+market_dev_trailing+early_year_jan_feb+quarter_end+quote_within_day; linear_gbm \| drop \| no_trend+market_index+market_dev_trailing+early_year_jan_feb+quote_within_day; linear_gbm \| drop \| no_trend+market_index+market_dev_trailing+early_year_ramp+quarter_end+lane_history+recency180 | 2,477 | 0.0224 | 0.0088 | 0.0206 | 15.3203 | -2.4089 | 65.5557 | 36.4762 |
| unseen_city | no-index member (rule without market_index level) | ensemble \| 4 members \| linear_gbm \| drop \| no_trend+early_year_jan_feb; linear_gbm \| drop \| no_trend+early_year_jan_feb+quarter_end; linear_gbm \| drop \| no_trend+early_year_jan_feb+quarter_end+quote_within_day; linear_gbm \| drop \| no_trend+early_year_ramp+quarter_end+quote_within_day | 2,477 | 0.0216 | 0.0079 | 0.0201 | 13.4155 | 0.6566 | 43.6011 | 38.0005 |
| unseen_city | baseline | baseline \| drop \| no_trend | 2,477 | 0.0473 | 0.0132 | 0.0454 | 7.8504 | -0.6925 | 82.7544 | 78.0697 |
| unseen_city | best with a time trend | gbm \| drop \| trend+market_index | 2,477 | 0.0274 | 0.0113 | 0.0250 | 16.9830 | -2.3171 | 67.2388 | 42.0218 |
| oct_after_sep | final | blend \| weight 0.25 on index member \| index: ensemble \| 6 members \| gbm \| drop \| no_trend+market_index+market_dev_trailing+early_year_ramp+quarter_end+lane_history+recency180; gbm \| drop \| no_trend+market_index+market_dev_trailing+early_year_ramp+quarter_end+quote_within_day+recency180; gbm \| drop \| no_trend+market_index+market_dev_trailing+early_year_ramp+quarter_end+recency180; linear_gbm \| drop \| no_trend+market_index+market_dev_trailing+early_year_jan_feb+quarter_end+quote_within_day; linear_gbm \| drop \| no_trend+market_index+market_dev_trailing+early_year_jan_feb+quote_within_day; linear_gbm \| drop \| no_trend+market_index+market_dev_trailing+early_year_ramp+quarter_end+lane_history+recency180 \|\| no-index: ensemble \| 4 members \| linear_gbm \| drop \| no_trend+early_year_jan_feb; linear_gbm \| drop \| no_trend+early_year_jan_feb+quarter_end; linear_gbm \| drop \| no_trend+early_year_jan_feb+quarter_end+quote_within_day; linear_gbm \| drop \| no_trend+early_year_ramp+quarter_end+quote_within_day | 4,773 | 0.0187 | 0.0069 | 0.0174 | 13.3985 | -0.1188 | 33.9340 | 31.4276 |
| oct_after_sep | index member (the rule's result) | ensemble \| 6 members \| gbm \| drop \| no_trend+market_index+market_dev_trailing+early_year_ramp+quarter_end+lane_history+recency180; gbm \| drop \| no_trend+market_index+market_dev_trailing+early_year_ramp+quarter_end+quote_within_day+recency180; gbm \| drop \| no_trend+market_index+market_dev_trailing+early_year_ramp+quarter_end+recency180; linear_gbm \| drop \| no_trend+market_index+market_dev_trailing+early_year_jan_feb+quarter_end+quote_within_day; linear_gbm \| drop \| no_trend+market_index+market_dev_trailing+early_year_jan_feb+quote_within_day; linear_gbm \| drop \| no_trend+market_index+market_dev_trailing+early_year_ramp+quarter_end+lane_history+recency180 | 4,773 | 0.0196 | 0.0075 | 0.0180 | 14.8937 | -1.3933 | 44.9558 | 31.7580 |
| oct_after_sep | no-index member (rule without market_index level) | ensemble \| 4 members \| linear_gbm \| drop \| no_trend+early_year_jan_feb; linear_gbm \| drop \| no_trend+early_year_jan_feb+quarter_end; linear_gbm \| drop \| no_trend+early_year_jan_feb+quarter_end+quote_within_day; linear_gbm \| drop \| no_trend+early_year_ramp+quarter_end+quote_within_day | 4,773 | 0.0189 | 0.0069 | 0.0176 | 13.3370 | 0.3017 | 34.7559 | 31.7221 |
| oct_after_sep | baseline | baseline \| drop \| no_trend | 4,773 | 0.0401 | 0.0097 | 0.0390 | 5.7800 | -1.0920 | 77.2088 | 72.2078 |
| oct_after_sep | best with a time trend | gbm \| drop \| trend+market_index | 4,773 | 0.0270 | 0.0070 | 0.0261 | 6.6467 | 1.9974 | 59.7290 | 45.6958 |
| oct_skip_sep | final | blend \| weight 0.25 on index member \| index: ensemble \| 6 members \| gbm \| drop \| no_trend+market_index+market_dev_trailing+early_year_ramp+quarter_end+lane_history+recency180; gbm \| drop \| no_trend+market_index+market_dev_trailing+early_year_ramp+quarter_end+quote_within_day+recency180; gbm \| drop \| no_trend+market_index+market_dev_trailing+early_year_ramp+quarter_end+recency180; linear_gbm \| drop \| no_trend+market_index+market_dev_trailing+early_year_jan_feb+quarter_end+quote_within_day; linear_gbm \| drop \| no_trend+market_index+market_dev_trailing+early_year_jan_feb+quote_within_day; linear_gbm \| drop \| no_trend+market_index+market_dev_trailing+early_year_ramp+quarter_end+lane_history+recency180 \|\| no-index: ensemble \| 4 members \| linear_gbm \| drop \| no_trend+early_year_jan_feb; linear_gbm \| drop \| no_trend+early_year_jan_feb+quarter_end; linear_gbm \| drop \| no_trend+early_year_jan_feb+quarter_end+quote_within_day; linear_gbm \| drop \| no_trend+early_year_ramp+quarter_end+quote_within_day | 4,773 | 0.0181 | 0.0060 | 0.0171 | 11.0351 | -0.3252 | 33.5287 | 30.9520 |
| oct_skip_sep | index member (the rule's result) | ensemble \| 6 members \| gbm \| drop \| no_trend+market_index+market_dev_trailing+early_year_ramp+quarter_end+lane_history+recency180; gbm \| drop \| no_trend+market_index+market_dev_trailing+early_year_ramp+quarter_end+quote_within_day+recency180; gbm \| drop \| no_trend+market_index+market_dev_trailing+early_year_ramp+quarter_end+recency180; linear_gbm \| drop \| no_trend+market_index+market_dev_trailing+early_year_jan_feb+quarter_end+quote_within_day; linear_gbm \| drop \| no_trend+market_index+market_dev_trailing+early_year_jan_feb+quote_within_day; linear_gbm \| drop \| no_trend+market_index+market_dev_trailing+early_year_ramp+quarter_end+lane_history+recency180 | 4,773 | 0.0181 | 0.0052 | 0.0173 | 8.3908 | -2.4446 | 60.3031 | 30.4731 |
| oct_skip_sep | no-index member (rule without market_index level) | ensemble \| 4 members \| linear_gbm \| drop \| no_trend+early_year_jan_feb; linear_gbm \| drop \| no_trend+early_year_jan_feb+quarter_end; linear_gbm \| drop \| no_trend+early_year_jan_feb+quarter_end+quote_within_day; linear_gbm \| drop \| no_trend+early_year_ramp+quarter_end+quote_within_day | 4,773 | 0.0187 | 0.0069 | 0.0174 | 13.7018 | 0.3704 | 34.9459 | 31.6045 |
| oct_skip_sep | baseline | baseline \| drop \| no_trend | 4,773 | 0.0407 | 0.0099 | 0.0395 | 5.9500 | -1.1609 | 78.4163 | 72.9391 |
| oct_skip_sep | best with a time trend | gbm \| drop \| trend+market_index | 4,773 | 0.0205 | 0.0044 | 0.0201 | 4.5583 | -1.8593 | 52.0519 | 33.7843 |

## Error by test month

| test | month | model | MAE_all | MAE_clean | mean_signed_error_pct_clean |
|---|---|---|---|---|---|
| may_jun | 2025-05 | final | 98.41 | 53.34 | -2.00 |
| may_jun | 2025-06 | final | 171.60 | 109.66 | -4.29 |
| may_jun | 2025-05 | index member (the rule's result) | 79.10 | 33.73 | -0.66 |
| may_jun | 2025-06 | index member (the rule's result) | 132.12 | 69.84 | -2.70 |
| may_jun | 2025-05 | no-index member (rule without market_index level) | 107.71 | 62.78 | -2.44 |
| may_jun | 2025-06 | no-index member (rule without market_index level) | 185.62 | 123.80 | -4.82 |
| may_jun | 2025-05 | baseline | 173.61 | 129.82 | -4.74 |
| may_jun | 2025-06 | baseline | 239.80 | 178.42 | -6.95 |
| may_jun | 2025-05 | best with a time trend | 82.97 | 37.62 | -0.61 |
| may_jun | 2025-06 | best with a time trend | 145.91 | 83.75 | -3.17 |
| jul_aug | 2025-07 | final | 93.26 | 39.17 | -0.25 |
| jul_aug | 2025-08 | final | 100.52 | 50.60 | 1.62 |
| jul_aug | 2025-07 | index member (the rule's result) | 91.53 | 37.36 | 0.25 |
| jul_aug | 2025-08 | index member (the rule's result) | 89.10 | 38.96 | -0.85 |
| jul_aug | 2025-07 | no-index member (rule without market_index level) | 98.25 | 44.24 | -0.41 |
| jul_aug | 2025-08 | no-index member (rule without market_index level) | 115.35 | 65.66 | 2.44 |
| jul_aug | 2025-07 | baseline | 148.67 | 95.20 | -2.32 |
| jul_aug | 2025-08 | baseline | 128.26 | 78.63 | 0.74 |
| jul_aug | 2025-07 | best with a time trend | 151.97 | 98.71 | 4.06 |
| jul_aug | 2025-08 | best with a time trend | 166.48 | 117.41 | 4.89 |
| sep_oct | 2025-09 | final | 88.58 | 37.28 | 0.26 |
| sep_oct | 2025-10 | final | 94.44 | 33.77 | -0.29 |
| sep_oct | 2025-09 | index member (the rule's result) | 108.12 | 57.02 | -2.04 |
| sep_oct | 2025-10 | index member (the rule's result) | 119.48 | 59.19 | -2.31 |
| sep_oct | 2025-09 | no-index member (rule without market_index level) | 94.32 | 43.13 | 1.03 |
| sep_oct | 2025-10 | no-index member (rule without market_index level) | 95.58 | 34.95 | 0.39 |
| sep_oct | 2025-09 | baseline | 133.04 | 82.21 | -0.76 |
| sep_oct | 2025-10 | baseline | 138.40 | 78.42 | -1.07 |
| sep_oct | 2025-09 | best with a time trend | 113.14 | 62.13 | -2.07 |
| sep_oct | 2025-10 | best with a time trend | 112.48 | 52.05 | -1.82 |
| unseen_city | 2025-09 | final | 100.78 | 41.85 | 0.20 |
| unseen_city | 2025-10 | final | 96.49 | 37.81 | -0.34 |
| unseen_city | 2025-09 | index member (the rule's result) | 124.71 | 66.08 | -2.24 |
| unseen_city | 2025-10 | index member (the rule's result) | 123.34 | 65.05 | -2.47 |
| unseen_city | 2025-09 | no-index member (rule without market_index level) | 106.55 | 47.73 | 1.02 |
| unseen_city | 2025-10 | no-index member (rule without market_index level) | 98.31 | 39.66 | 0.36 |
| unseen_city | 2025-09 | baseline | 141.48 | 82.90 | -0.43 |
| unseen_city | 2025-10 | baseline | 140.80 | 82.61 | -0.73 |
| unseen_city | 2025-09 | best with a time trend | 132.68 | 74.22 | -2.43 |
| unseen_city | 2025-10 | best with a time trend | 118.89 | 60.58 | -2.08 |
| oct_after_sep | 2025-10 | final | 94.62 | 33.93 | -0.10 |
| oct_after_sep | 2025-10 | index member (the rule's result) | 105.49 | 44.96 | -1.36 |
| oct_after_sep | 2025-10 | no-index member (rule without market_index level) | 95.41 | 34.76 | 0.32 |
| oct_after_sep | 2025-10 | baseline | 137.22 | 77.21 | -1.01 |
| oct_after_sep | 2025-10 | best with a time trend | 120.06 | 59.73 | 2.05 |
| oct_skip_sep | 2025-10 | final | 94.20 | 33.53 | -0.31 |
| oct_skip_sep | 2025-10 | index member (the rule's result) | 120.59 | 60.30 | -2.40 |
| oct_skip_sep | 2025-10 | no-index member (rule without market_index level) | 95.58 | 34.95 | 0.39 |
| oct_skip_sep | 2025-10 | baseline | 138.40 | 78.42 | -1.07 |
| oct_skip_sep | 2025-10 | best with a time trend | 112.48 | 52.05 | -1.82 |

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

| date | predicted_rate | market_index_filled | market_index_from_loads | quote_signal_filled | quote_signal_from_loads | market_dev_trailing | quarter_end_marker | predicted_rate_without_quarter_end_marker | index_member_prediction | no_index_member_prediction |
|---|---|---|---|---|---|---|---|---|---|---|
| 2025-12-01 | 823.41 | 0.8349 | 199 | 2.0520 | 203 | -0.0840 | 0 | 823.41 | 817.96 | 825.23 |
| 2025-12-02 | 828.78 | 0.9147 | 212 | 2.0341 | 217 | -0.0049 | 0 | 828.78 | 819.63 | 831.83 |
| 2025-12-03 | 835.12 | 0.9941 | 209 | 2.0533 | 213 | 0.0740 | 0 | 835.12 | 825.07 | 838.47 |
| 2025-12-04 | 839.68 | 1.0240 | 198 | 2.0657 | 202 | 0.1027 | 0 | 839.68 | 832.46 | 842.09 |
| 2025-12-05 | 835.53 | 0.9751 | 181 | 2.0474 | 185 | 0.0533 | 0 | 835.53 | 826.65 | 838.49 |
| 2025-12-06 | 826.89 | 0.8892 | 202 | 2.0253 | 206 | -0.0335 | 0 | 826.89 | 820.91 | 828.88 |
| 2025-12-07 | 820.28 | 0.8306 | 195 | 2.0504 | 200 | -0.0926 | 0 | 820.28 | 810.36 | 823.58 |
| 2025-12-08 | 823.46 | 0.8401 | 159 | 2.0400 | 163 | -0.0839 | 0 | 823.46 | 818.14 | 825.23 |
| 2025-12-09 | 828.81 | 0.9173 | 204 | 2.0501 | 211 | -0.0071 | 0 | 828.81 | 819.75 | 831.83 |
| 2025-12-10 | 835.15 | 0.9989 | 193 | 2.0478 | 197 | 0.0739 | 0 | 835.15 | 825.20 | 838.47 |
| 2025-12-11 | 839.71 | 1.0272 | 190 | 2.0471 | 196 | 0.1018 | 0 | 839.71 | 832.58 | 842.09 |
| 2025-12-12 | 835.40 | 0.9814 | 203 | 2.0452 | 206 | 0.0551 | 0 | 835.40 | 826.13 | 838.49 |
| 2025-12-13 | 826.83 | 0.8966 | 220 | 2.0635 | 222 | -0.0309 | 0 | 826.83 | 820.68 | 828.88 |
| 2025-12-14 | 820.62 | 0.8382 | 178 | 2.0573 | 182 | -0.0903 | 0 | 820.62 | 811.73 | 823.58 |
| 2025-12-15 | 821.20 | 0.8478 | 192 | 2.0568 | 198 | -0.0818 | 0 | 821.20 | 809.10 | 825.23 |
| 2025-12-16 | 828.75 | 0.9242 | 205 | 2.0661 | 208 | -0.0064 | 0 | 828.75 | 819.51 | 831.83 |
| 2025-12-17 | 836.01 | 1.0021 | 201 | 2.0243 | 210 | 0.0710 | 0 | 836.01 | 828.62 | 838.47 |
| 2025-12-18 | 839.71 | 1.0340 | 168 | 2.0464 | 170 | 0.1019 | 0 | 839.71 | 832.57 | 842.09 |
| 2025-12-19 | 835.43 | 0.9887 | 221 | 2.0334 | 227 | 0.0556 | 0 | 835.43 | 826.24 | 838.49 |
| 2025-12-20 | 827.04 | 0.9018 | 185 | 2.0602 | 190 | -0.0320 | 0 | 827.04 | 821.52 | 828.88 |
| 2025-12-21 | 821.36 | 0.8441 | 199 | 2.0891 | 205 | -0.0906 | 0 | 821.36 | 814.72 | 823.58 |
| 2025-12-22 | 821.62 | 0.8599 | 184 | 2.0239 | 191 | -0.0765 | 0 | 821.62 | 810.77 | 825.23 |
| 2025-12-23 | 828.76 | 0.9304 | 191 | 2.0328 | 196 | -0.0069 | 0 | 828.76 | 819.54 | 831.83 |
| 2025-12-24 | 835.07 | 1.0147 | 175 | 2.0521 | 177 | 0.0756 | 0 | 835.07 | 824.88 | 838.47 |
| 2025-12-25 | 855.85 | 1.0445 | 196 | 2.0539 | 200 | 0.1040 | 1 | 839.83 | 844.05 | 859.78 |
| 2025-12-26 | 851.85 | 0.9972 | 186 | 2.0536 | 189 | 0.0554 | 1 | 835.53 | 839.07 | 856.11 |
| 2025-12-27 | 842.23 | 0.9145 | 220 | 2.0382 | 223 | -0.0291 | 1 | 825.69 | 830.05 | 846.29 |
| 2025-12-28 | 837.68 | 0.8580 | 180 | 2.0467 | 183 | -0.0876 | 1 | 821.17 | 828.06 | 840.88 |
| 2025-12-29 | 838.29 | 0.8696 | 189 | 2.0416 | 191 | -0.0774 | 1 | 821.66 | 825.47 | 842.57 |
| 2025-12-30 | 845.11 | 0.9440 | 204 | 2.0661 | 210 | -0.0049 | 1 | 828.66 | 832.50 | 849.31 |
| 2025-12-31 | 851.44 | 1.0273 | 191 | 2.0093 | 193 | 0.0765 | 1 | 835.17 | 837.49 | 856.08 |

What the quarter-end marker does to the validation loads of 25 to 31 December (same fitted model, marker set to 0 for comparison; check_quarter_end_marker_in_december.csv):

| validation_loads_25_to_31_dec | mean_change_pct | median_change_pct | min_change_pct | max_change_pct |
|---|---|---|---|---|
| 1,389 | 2.125 | 2.046 | 1.853 | 2.681 |

## Predictions against recent prices

| equipment | what | loads | mean | median | p10 | p90 | mean_relative_to_lane_rate |
|---|---|---|---|---|---|---|---|
| Dry Van | Sep to Oct actual (suspect prices excluded) | 5,275 | 2.102 | 2.051 | 1.849 | 2.419 | 1.004 |
| Dry Van | Nov to Dec predicted | 6,780 | 2.103 | 2.058 | 1.860 | 2.417 | 1.006 |
| Flatbed | Sep to Oct actual (suspect prices excluded) | 1,746 | 2.290 | 2.239 | 2.012 | 2.651 | 1.011 |
| Flatbed | Nov to Dec predicted | 2,169 | 2.269 | 2.226 | 2.006 | 2.592 | 1.013 |
| Reefer | Sep to Oct actual (suspect prices excluded) | 2,358 | 2.370 | 2.318 | 2.087 | 2.740 | 1.010 |
| Reefer | Nov to Dec predicted | 3,051 | 2.364 | 2.316 | 2.089 | 2.701 | 1.012 |

Validation predictions: 12,000 rows, min 196.66, median 2,055.02, max 6,874.93.

