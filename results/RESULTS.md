# Results

Produced by `python run_pipeline.py` on 2026-12-10 with Python 3.12.10, numpy 2.5.5, pandas 2.3.3, scikit-learn 1.9.1, scipy 1.18.1, matplotlib 3.11.2, seed 42. Every table here is also a CSV file in this folder.

Terms used throughout:

- **MAE, MAPE, RMSE**: mean absolute error in dollars, mean absolute percentage error, root mean squared error in dollars, between predicted and posted rate.
- **All rows / no suspect**: every metric is computed twice, on all test rows and on test rows whose price is not suspect (about 1.4% of prices look corrupted, see Data problems). No test row is ever dropped from prediction; the second figure only leaves the suspect prices out of the average.
- **Forward tests**: train on earlier months, test on the two months after. **Avg** = the plain average over the three forward tests, which is what the choice rule uses.

## Chosen configuration

- Model: **gbm**. Suspect prices: **drop**. Optional inputs: time trend **no**, market_index **no**, quote_signal **yes**, market_index daily deviation **no**, early-year marker **jan_feb**, quarter-end marker **yes**.
- All inputs: log distance, equipment, weight, weight missing flag, weight capped flag, pickup and delivery coordinates, day of week, quote_signal, early-year marker (jan_feb), quarter-end marker (last 7 days).
- Final training: 48,000 labelled loads, 677 with suspect prices, 47,323 used by the model.
- 204 configurations compared: 74 in stage 1, 102 in stage 2, and 28 more that the decision tables below ran (stage 3). Stage 1 choice: linear_gbm | drop | no_trend+quote_signal.

## Headline numbers

|  | configuration | May-Jun MAE | Jul-Aug MAE | Sep-Oct MAE | Average MAE | Average MAE (no suspect) | Average MAPE % (no suspect) | Unseen cities MAE |
|---|---|---|---|---|---|---|---|---|
| chosen | gbm | drop | no_trend+quote_signal+early_year_jan_feb+quarter_end | 121.48 | 113.34 | 90.47 | 108.43 | 54.68 | 2.31 | 96.28 |
| baseline | baseline | drop | no_trend | 206.26 | 138.63 | 135.77 | 160.22 | 107.04 | 4.47 | 141.13 |
| best with a time trend | gbm | drop | trend+market_index+quote_signal | 117.46 | 145.46 | 110.65 | 124.52 | 71.00 | 2.81 | 124.94 |

"Best with a time trend" is what the same choice rule picks among the stage 1 configurations that carry a time trend; it is shown as evidence for leaving the trend out.

## Tests

| test | description | train_period | test_period | train_rows | test_rows | used_to_choose | held_out_cities |
|---|---|---|---|---|---|---|---|
| may_jun | Jan-Apr to May-Jun | 2025-01-01 to 2025-04-30 | 2025-05-01 to 2025-06-30 | 19,110 | 9,696 | yes |  |
| jul_aug | Jan-Jun to Jul-Aug | 2025-01-01 to 2025-06-30 | 2025-07-01 to 2025-08-31 | 28,806 | 9,671 | yes |  |
| sep_oct | Jan-Aug to Sep-Oct | 2025-01-01 to 2025-08-31 | 2025-09-01 to 2025-10-31 | 38,477 | 9,523 | yes |  |
| unseen_city | Unseen cities (Jan-Aug to Sep-Oct) | 2025-01-01 to 2025-08-31 | 2025-09-01 to 2025-10-31 | 28,431 | 2,516 |  | Bakersfield, Hartford, Memphis, New York, San Antonio, Toledo, Tulsa, Washington |

Held-out cities in the unseen-city test (seed 42): Bakersfield, Hartford, Memphis, New York, San Antonio, Toledo, Tulsa, Washington. Everything a model learns (repair values, lane medians, suspect-price references, scalers, encodings, weights) is fitted on the training part of each test only.

## How the configuration was chosen

1. **Lowest average MAE** on all test rows over the three forward tests, with equal weight.
2. **Close means simpler.** Two configurations are close when the 95% interval of the difference in their average MAE contains zero. The interval comes from a paired bootstrap: 2,000 rounds, each resampling whole days with replacement inside each forward test separately (loads on the same day share market conditions, so their errors are not independent), recomputing each test's MAE difference and averaging the three. The contenders are the leader and every configuration close to it. A contender that another contender beats (interval entirely above zero) is out, because closeness is not transitive and a measurably better option should never lose to a worse one. The simplest remaining contender wins: model first (baseline, linear, gbm, linear_gbm), then fewer optional inputs, then treatment (keep, drop, robust), then lower average MAE.
3. The unseen-city test is reported for every configuration and never used to choose.
4. Every configuration that was run takes part. The decision tables below hold all but one choice at the chosen configuration, which can run configurations neither stage had (stage 3); the choice is then repeated until it adds none.

Stage 1 ran 4 models x 3 treatments x every combination of time trend, market_index and quote_signal. Stage 2 added the three newer inputs (market_index daily deviation, early-year marker, quarter-end marker) in every combination to two starting points, the stage 1 choice and linear_gbm | drop | no_trend (the choice of an earlier rule that used only the Jul-Aug and Sep-Oct tests), for the three learned models with each starting point's treatment. Not run: the newer inputs with any other combination of time trend, market_index and quote_signal, or with other treatments, except where a decision table below needed them.

Top 15 of 204 by average MAE (all of them in selection.csv):

| stage | model | treatment | features | may_jun_MAE | jul_aug_MAE | sep_oct_MAE | average_MAE | diff_vs_leader | ci_low | ci_high | close_to_leader | beaten_by_a_contender | chosen |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 3 | gbm | drop | no_trend+market_index+market_dev_trailing+early_year_ramp+quarter_end | 112.76 | 92.96 | 112.35 | 106.03 | 0.00 | 0.00 | 0.00 | yes |  |  |
| 3 | gbm | drop | no_trend+market_index+market_dev_trailing+early_year_jan_feb+quarter_end | 112.52 | 93.35 | 114.07 | 106.65 | 0.62 | 0.27 | 0.94 |  |  |  |
| 3 | gbm | drop | no_trend+market_index+market_dev_centred+early_year_ramp+quarter_end | 111.81 | 95.55 | 114.65 | 107.34 | 1.31 | 0.25 | 2.32 |  |  |  |
| 3 | gbm | drop | no_trend+market_index+early_year_ramp+quarter_end | 112.55 | 94.45 | 115.74 | 107.58 | 1.56 | 0.79 | 2.29 |  |  |  |
| 3 | gbm | drop | no_trend+market_index+quote_signal+early_year_jan_feb+quarter_end | 105.85 | 106.00 | 112.46 | 108.11 | 2.08 | 0.30 | 3.89 |  |  |  |
| 2 | linear_gbm | drop | no_trend+quote_signal+early_year_jan_feb | 118.84 | 111.58 | 94.29 | 108.23 | 2.21 | -0.46 | 5.01 | yes |  |  |
| 2 | linear_gbm | drop | no_trend+quote_signal+early_year_jan_feb+quarter_end | 121.56 | 108.38 | 95.00 | 108.31 | 2.29 | -0.18 | 4.76 | yes |  |  |
| 2 | linear_gbm | drop | no_trend+quote_signal+early_year_ramp | 123.95 | 110.29 | 90.73 | 108.32 | 2.30 | -0.14 | 4.78 | yes |  |  |
| 3 | gbm | drop | no_trend+market_index+early_year_jan_feb+quarter_end | 112.37 | 95.39 | 117.27 | 108.34 | 2.32 | 1.47 | 3.14 |  |  |  |
| 2 | gbm | drop | no_trend+quote_signal+early_year_jan_feb+quarter_end | 121.48 | 113.34 | 90.47 | 108.43 | 2.40 | -0.21 | 5.08 | yes |  | yes |
| 3 | gbm | drop | no_trend+market_index+market_dev_centred+early_year_jan_feb+quarter_end | 111.95 | 96.60 | 117.12 | 108.56 | 2.53 | 1.46 | 3.58 |  |  |  |
| 2 | gbm | drop | no_trend+quote_signal+early_year_ramp+quarter_end | 121.89 | 113.32 | 90.61 | 108.61 | 2.58 | -0.02 | 5.23 | yes | gbm | drop | no_trend+quote_signal+early_year_jan_feb+quarter_end |  |
| 2 | linear_gbm | drop | no_trend+quote_signal+early_year_ramp+quarter_end | 127.81 | 107.15 | 91.99 | 108.98 | 2.96 | 0.64 | 5.31 |  |  |  |
| 2 | gbm | drop | no_trend+quote_signal+early_year_jan_feb | 120.05 | 115.61 | 91.40 | 109.02 | 3.00 | 0.08 | 5.98 |  |  |  |
| 2 | gbm | drop | no_trend+quote_signal+early_year_ramp | 120.60 | 115.20 | 91.59 | 109.13 | 3.10 | 0.29 | 6.01 |  |  |  |

## Models

Other choices held at the chosen configuration. "Avg MAE minus chosen" has its 95% day-block bootstrap interval. Full metrics for every test: decision_models.csv.

| model | Avg MAE | Avg MAE (no suspect) | Avg MAPE % | Avg MAPE % (no suspect) | Avg RMSE | Avg RMSE (no suspect) | May-Jun MAE | Jul-Aug MAE | Sep-Oct MAE | Unseen cities MAE | Avg MAE minus chosen | 95% low | 95% high | Chosen |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline | 160.22 | 107.04 | 6.75 | 4.47 | 646.37 | 149.42 | 206.26 | 138.63 | 135.77 | 141.13 | 51.79 | 48.21 | 55.27 |  |
| linear | 119.28 | 65.60 | 5.07 | 2.72 | 631.99 | 92.45 | 146.93 | 109.12 | 101.78 | 106.92 | 10.85 | 9.03 | 12.59 |  |
| gbm | 108.43 | 54.68 | 4.65 | 2.31 | 629.15 | 81.40 | 121.48 | 113.34 | 90.47 | 96.28 | 0.00 | 0.00 | 0.00 | yes |
| linear_gbm | 108.31 | 54.53 | 4.57 | 2.21 | 628.69 | 79.88 | 121.56 | 108.38 | 95.00 | 101.94 | -0.12 | -1.06 | 0.89 |  |

Lowest average on all rows: MAE ['linear_gbm'], MAPE ['linear_gbm'], RMSE ['linear_gbm']. The three metrics agree.

## Suspect prices: drop from training, robust loss, or keep

Other choices held at the chosen configuration. "Avg MAE minus chosen" has its 95% day-block bootstrap interval. Full metrics for every test: decision_suspect_prices.csv.

| suspect_price_treatment | Avg MAE | Avg MAE (no suspect) | Avg MAPE % | Avg MAPE % (no suspect) | Avg RMSE | Avg RMSE (no suspect) | May-Jun MAE | Jul-Aug MAE | Sep-Oct MAE | Unseen cities MAE | Avg MAE minus chosen | 95% low | 95% high | Chosen |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| keep | 126.89 | 73.37 | 5.53 | 3.20 | 633.77 | 107.38 | 145.77 | 126.05 | 108.86 | 121.00 | 18.46 | 17.34 | 19.67 |  |
| drop | 108.43 | 54.68 | 4.65 | 2.31 | 629.15 | 81.40 | 121.48 | 113.34 | 90.47 | 96.28 | 0.00 | 0.00 | 0.00 | yes |
| robust | 110.53 | 56.79 | 4.74 | 2.40 | 630.20 | 86.56 | 122.18 | 119.10 | 90.30 | 96.06 | 2.10 | 1.43 | 2.73 |  |

Lowest average on all rows: MAE ['drop'], MAPE ['drop'], RMSE ['drop']. The three metrics agree.

## Time trend, market_index and quote_signal

Other choices held at the chosen configuration. "Avg MAE minus chosen" has its 95% day-block bootstrap interval. Full metrics for every test: decision_market_inputs_and_trend.csv.

| inputs | Avg MAE | Avg MAE (no suspect) | Avg MAPE % | Avg MAPE % (no suspect) | Avg RMSE | Avg RMSE (no suspect) | May-Jun MAE | Jul-Aug MAE | Sep-Oct MAE | Unseen cities MAE | Avg MAE minus chosen | 95% low | 95% high | Chosen |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| trend | 129.81 | 76.29 | 5.59 | 3.23 | 633.00 | 105.63 | 112.34 | 172.07 | 105.02 | 117.38 | 21.38 | 18.94 | 23.84 |  |
| trend+quote_signal | 123.83 | 70.30 | 5.15 | 2.81 | 632.65 | 107.83 | 118.15 | 149.01 | 104.33 | 118.40 | 15.40 | 13.17 | 17.67 |  |
| trend+market_index | 116.43 | 62.70 | 5.00 | 2.65 | 630.60 | 89.76 | 110.91 | 129.47 | 108.90 | 121.87 | 8.00 | 5.82 | 10.10 |  |
| trend+market_index+quote_signal | 117.91 | 64.28 | 4.94 | 2.60 | 631.57 | 98.65 | 114.76 | 131.65 | 107.33 | 121.77 | 9.48 | 7.28 | 11.69 |  |
| no_trend | 117.19 | 63.50 | 5.00 | 2.66 | 630.86 | 87.85 | 145.69 | 107.17 | 98.70 | 103.45 | 8.76 | 7.21 | 10.33 |  |
| no_trend+quote_signal | 108.43 | 54.68 | 4.65 | 2.31 | 629.15 | 81.40 | 121.48 | 113.34 | 90.47 | 96.28 | 0.00 | 0.00 | 0.00 | yes |
| no_trend+market_index | 108.34 | 54.48 | 4.63 | 2.31 | 631.47 | 77.69 | 112.37 | 95.39 | 117.27 | 131.20 | -0.09 | -2.48 | 2.30 |  |
| no_trend+market_index+quote_signal | 108.11 | 54.33 | 4.65 | 2.33 | 630.25 | 80.46 | 105.85 | 106.00 | 112.46 | 126.11 | -0.33 | -2.06 | 1.30 |  |

Lowest average on all rows: MAE ['no_trend+market_index+quote_signal'], MAPE ['no_trend+market_index'], RMSE ['no_trend+quote_signal']. The three metrics disagree, so MAE decides.

## Newer inputs: market_index daily deviation, early-year marker, quarter-end marker

Other choices held at the chosen configuration. "Avg MAE minus chosen" has its 95% day-block bootstrap interval. Full metrics for every test: decision_newer_inputs.csv.

| inputs | Avg MAE | Avg MAE (no suspect) | Avg MAPE % | Avg MAPE % (no suspect) | Avg RMSE | Avg RMSE (no suspect) | May-Jun MAE | Jul-Aug MAE | Sep-Oct MAE | Unseen cities MAE | Avg MAE minus chosen | 95% low | 95% high | Chosen |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| no_trend+quote_signal | 115.55 | 61.88 | 4.94 | 2.62 | 631.90 | 92.99 | 129.20 | 126.32 | 91.11 | 98.11 | 7.12 | 5.71 | 8.45 |  |
| no_trend+quote_signal+quarter_end | 115.03 | 61.37 | 4.93 | 2.61 | 631.58 | 91.10 | 130.99 | 123.79 | 90.31 | 98.02 | 6.60 | 5.49 | 7.62 |  |
| no_trend+quote_signal+early_year_jan_feb | 109.02 | 55.27 | 4.67 | 2.33 | 629.39 | 83.87 | 120.05 | 115.61 | 91.40 | 96.92 | 0.59 | -0.47 | 1.68 |  |
| no_trend+quote_signal+early_year_jan_feb+quarter_end | 108.43 | 54.68 | 4.65 | 2.31 | 629.15 | 81.40 | 121.48 | 113.34 | 90.47 | 96.28 | 0.00 | 0.00 | 0.00 | yes |
| no_trend+quote_signal+early_year_ramp | 109.13 | 55.38 | 4.66 | 2.32 | 629.42 | 83.80 | 120.60 | 115.20 | 91.59 | 96.54 | 0.70 | -0.33 | 1.82 |  |
| no_trend+quote_signal+early_year_ramp+quarter_end | 108.61 | 54.85 | 4.66 | 2.32 | 629.23 | 81.58 | 121.89 | 113.32 | 90.61 | 95.77 | 0.18 | 0.04 | 0.31 |  |
| no_trend+quote_signal+market_dev_trailing | 121.61 | 68.09 | 5.17 | 2.83 | 631.13 | 102.34 | 127.37 | 131.16 | 106.32 | 104.09 | 13.18 | 10.45 | 15.96 |  |
| no_trend+quote_signal+market_dev_trailing+quarter_end | 118.43 | 64.86 | 5.05 | 2.71 | 630.68 | 96.38 | 130.80 | 124.08 | 100.41 | 103.73 | 10.00 | 7.87 | 12.21 |  |
| no_trend+quote_signal+market_dev_trailing+early_year_jan_feb | 118.79 | 65.23 | 5.03 | 2.67 | 629.76 | 98.48 | 116.35 | 130.92 | 109.10 | 106.00 | 10.36 | 7.72 | 13.05 |  |
| no_trend+quote_signal+market_dev_trailing+early_year_jan_feb+quarter_end | 115.43 | 61.80 | 4.90 | 2.55 | 629.31 | 91.84 | 119.54 | 124.04 | 102.70 | 104.58 | 7.00 | 5.24 | 8.91 |  |
| no_trend+quote_signal+market_dev_trailing+early_year_ramp | 118.52 | 64.96 | 5.01 | 2.66 | 629.64 | 98.03 | 116.75 | 130.19 | 108.63 | 106.58 | 10.09 | 7.54 | 12.70 |  |
| no_trend+quote_signal+market_dev_trailing+early_year_ramp+quarter_end | 115.58 | 61.96 | 4.91 | 2.56 | 629.24 | 91.91 | 119.94 | 124.43 | 102.38 | 105.08 | 7.15 | 5.35 | 9.07 |  |
| no_trend+quote_signal+market_dev_centred | 121.89 | 68.29 | 5.19 | 2.88 | 633.12 | 99.75 | 140.01 | 124.42 | 101.22 | 107.60 | 13.46 | 11.05 | 15.90 |  |
| no_trend+quote_signal+market_dev_centred+quarter_end | 119.94 | 66.32 | 5.13 | 2.81 | 632.64 | 96.06 | 139.03 | 121.84 | 98.94 | 105.54 | 11.51 | 9.22 | 13.86 |  |
| no_trend+quote_signal+market_dev_centred+early_year_jan_feb | 113.33 | 59.63 | 4.83 | 2.49 | 630.02 | 88.57 | 124.16 | 118.39 | 97.42 | 101.62 | 4.89 | 3.27 | 6.71 |  |
| no_trend+quote_signal+market_dev_centred+early_year_jan_feb+quarter_end | 112.81 | 59.11 | 4.82 | 2.48 | 629.82 | 86.36 | 125.55 | 115.36 | 97.53 | 101.36 | 4.38 | 3.05 | 5.89 |  |
| no_trend+quote_signal+market_dev_centred+early_year_ramp | 113.29 | 59.60 | 4.82 | 2.48 | 630.01 | 88.57 | 125.02 | 117.68 | 97.17 | 101.13 | 4.86 | 3.21 | 6.72 |  |
| no_trend+quote_signal+market_dev_centred+early_year_ramp+quarter_end | 113.06 | 59.37 | 4.82 | 2.49 | 630.01 | 86.65 | 127.17 | 115.33 | 96.69 | 100.34 | 4.63 | 3.26 | 6.08 |  |

Lowest average on all rows: MAE ['no_trend+quote_signal+early_year_jan_feb+quarter_end'], MAPE ['no_trend+quote_signal+early_year_jan_feb+quarter_end'], RMSE ['no_trend+quote_signal+early_year_jan_feb+quarter_end']. The three metrics agree.

## market_index: level against daily movement

Daily mean of each load's rate per mile over its lane's usual rate (suspect prices out), against the daily mean market_index and its deviation from a 7-day mean (data_quality_market_index_daily.csv):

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

## Quarter ends

Daily price level with the weekday cycle divided out (data_quality_quarter_end.csv):

| quarter_end_month | rest_of_month | last_7_days | change_pct | first_7_days_next_month |
|---|---|---|---|---|
| 2025-03 | 0.9924 | 1.0196 | 2.7398 | 0.9870 |
| 2025-06 | 1.0389 | 1.0610 | 2.1283 | 1.0228 |
| 2025-09 | 1.0022 | 1.0197 | 1.7470 | 1.0039 |

## Where the error comes from

The log error of rows without suspect prices split into a day-level part (the mean error of each date: the whole day priced too high or too low) and the within-day part. "MAE with a perfect daily level" removes the day-level part from every prediction. Shown for the chosen configuration, the previous choice (linear_gbm | drop | no_trend) and the baseline (error_decomposition.csv):

| test | model | configuration | rows | log_error_std | day_level_std | within_day_std | day_level_share_of_variance_pct | mean_log_error_pct | MAE_clean | MAE_clean_with_perfect_daily_level |
|---|---|---|---|---|---|---|---|---|---|---|
| may_jun | chosen | gbm | drop | no_trend+quote_signal+early_year_jan_feb+quarter_end | 9,571 | 0.0224 | 0.0089 | 0.0206 | 15.7133 | -2.5831 | 68.0103 | 37.1439 |
| may_jun | previous choice | linear_gbm | drop | no_trend | 9,571 | 0.0248 | 0.0155 | 0.0195 | 38.6769 | -5.8659 | 141.5755 | 37.6250 |
| may_jun | baseline | baseline | drop | no_trend | 9,571 | 0.0465 | 0.0168 | 0.0433 | 13.0914 | -6.1133 | 153.7849 | 80.6364 |
| jul_aug | chosen | gbm | drop | no_trend+quote_signal+early_year_jan_feb+quarter_end | 9,538 | 0.0363 | 0.0109 | 0.0346 | 8.9955 | 0.3484 | 61.6297 | 53.5808 |
| jul_aug | previous choice | linear_gbm | drop | no_trend | 9,538 | 0.0256 | 0.0176 | 0.0186 | 47.1150 | -0.7476 | 51.2982 | 34.9408 |
| jul_aug | baseline | baseline | drop | no_trend | 9,538 | 0.0463 | 0.0207 | 0.0414 | 20.0666 | -0.9238 | 87.0538 | 75.4217 |
| sep_oct | chosen | gbm | drop | no_trend+quote_signal+early_year_jan_feb+quarter_end | 9,379 | 0.0191 | 0.0060 | 0.0182 | 9.9115 | 0.5718 | 34.4027 | 30.5504 |
| sep_oct | previous choice | linear_gbm | drop | no_trend | 9,379 | 0.0217 | 0.0092 | 0.0197 | 17.8702 | -0.7822 | 41.8760 | 36.3892 |
| sep_oct | baseline | baseline | drop | no_trend | 9,379 | 0.0420 | 0.0118 | 0.0403 | 7.8763 | -1.0135 | 80.2796 | 74.9920 |
| unseen_city | chosen | gbm | drop | no_trend+quote_signal+early_year_jan_feb+quarter_end | 2,477 | 0.0234 | 0.0078 | 0.0221 | 11.0721 | 0.3479 | 37.4199 | 34.6435 |
| unseen_city | previous choice | linear_gbm | drop | no_trend | 2,477 | 0.0234 | 0.0094 | 0.0214 | 16.1143 | -0.8539 | 46.1574 | 40.5415 |
| unseen_city | baseline | baseline | drop | no_trend | 2,477 | 0.0473 | 0.0132 | 0.0454 | 7.8504 | -0.6925 | 82.7544 | 78.0697 |

## Error by test month

| test | month | model | MAE_all | MAE_clean | mean_signed_error_pct_clean |
|---|---|---|---|---|---|
| may_jun | 2025-05 | chosen | 95.99 | 50.86 | -1.80 |
| may_jun | 2025-06 | chosen | 147.67 | 85.64 | -3.27 |
| may_jun | 2025-05 | baseline | 173.61 | 129.82 | -4.74 |
| may_jun | 2025-06 | baseline | 239.80 | 178.42 | -6.95 |
| may_jun | 2025-05 | best with a time trend | 75.93 | 30.50 | -0.43 |
| may_jun | 2025-06 | best with a time trend | 160.12 | 98.48 | -3.32 |
| jul_aug | 2025-07 | chosen | 92.76 | 38.67 | -0.39 |
| jul_aug | 2025-08 | chosen | 134.58 | 85.35 | 1.24 |
| jul_aug | 2025-07 | baseline | 148.67 | 95.20 | -2.32 |
| jul_aug | 2025-08 | baseline | 128.26 | 78.63 | 0.74 |
| jul_aug | 2025-07 | best with a time trend | 133.86 | 80.21 | 1.58 |
| jul_aug | 2025-08 | best with a time trend | 157.44 | 108.51 | 2.44 |
| sep_oct | 2025-09 | chosen | 86.95 | 35.62 | 0.90 |
| sep_oct | 2025-10 | chosen | 93.86 | 33.23 | 0.30 |
| sep_oct | 2025-09 | baseline | 133.04 | 82.21 | -0.76 |
| sep_oct | 2025-10 | baseline | 138.40 | 78.42 | -1.07 |
| sep_oct | 2025-09 | best with a time trend | 110.05 | 58.99 | -1.76 |
| sep_oct | 2025-10 | best with a time trend | 111.24 | 50.82 | -1.67 |
| unseen_city | 2025-09 | chosen | 97.30 | 38.08 | 0.69 |
| unseen_city | 2025-10 | chosen | 95.30 | 36.79 | 0.08 |
| unseen_city | 2025-09 | baseline | 141.48 | 82.90 | -0.43 |
| unseen_city | 2025-10 | baseline | 140.80 | 82.61 | -0.73 |
| unseen_city | 2025-09 | best with a time trend | 130.12 | 71.63 | -2.17 |
| unseen_city | 2025-10 | best with a time trend | 120.00 | 61.73 | -2.06 |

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

The rule used against the simpler straight-line rule, chosen configuration:

| distance_rule | split | MAE_all | MAE_clean | MAPE_pct_clean | RMSE_clean |
|---|---|---|---|---|---|
| lane | may_jun | 121.48 | 68.01 | 2.72 | 99.17 |
| lane | jul_aug | 113.34 | 61.63 | 2.69 | 94.43 |
| lane | sep_oct | 90.47 | 34.40 | 1.53 | 50.59 |
| straight_ratio | may_jun | 122.05 | 68.58 | 2.75 | 99.54 |
| straight_ratio | jul_aug | 113.62 | 61.88 | 2.70 | 95.12 |
| straight_ratio | sep_oct | 91.07 | 35.02 | 1.55 | 51.72 |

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

The chart rows have no coordinates, market_index or quote_signal. Coordinates come from the labelled data; each date's market_index and quote_signal is the mean over that date's validation loads (inputs only). The model uses them only if its inputs include them.

| city | lat | lon |
|---|---|---|
| Lexington | 36.99152 | -84.99876 |
| Fort Wayne | 41.31561 | -85.36206 |

| date | predicted_rate | market_index_filled | market_index_from_loads | quote_signal_filled | quote_signal_from_loads | quarter_end_marker | predicted_rate_without_quarter_end_marker |
|---|---|---|---|---|---|---|---|
| 2025-12-01 | 812.81 | 0.8349 | 199 | 2.0520 | 203 | 0 | 812.81 |
| 2025-12-02 | 818.04 | 0.9147 | 212 | 2.0341 | 217 | 0 | 818.04 |
| 2025-12-03 | 823.98 | 0.9941 | 209 | 2.0533 | 213 | 0 | 823.98 |
| 2025-12-04 | 827.19 | 1.0240 | 198 | 2.0657 | 202 | 0 | 827.19 |
| 2025-12-05 | 824.27 | 0.9751 | 181 | 2.0474 | 185 | 0 | 824.27 |
| 2025-12-06 | 816.87 | 0.8892 | 202 | 2.0253 | 206 | 0 | 816.87 |
| 2025-12-07 | 813.55 | 0.8306 | 195 | 2.0504 | 200 | 0 | 813.55 |
| 2025-12-08 | 812.81 | 0.8401 | 159 | 2.0400 | 163 | 0 | 812.81 |
| 2025-12-09 | 817.91 | 0.9173 | 204 | 2.0501 | 211 | 0 | 817.91 |
| 2025-12-10 | 823.98 | 0.9989 | 193 | 2.0478 | 197 | 0 | 823.98 |
| 2025-12-11 | 827.61 | 1.0272 | 190 | 2.0471 | 196 | 0 | 827.61 |
| 2025-12-12 | 824.27 | 0.9814 | 203 | 2.0452 | 206 | 0 | 824.27 |
| 2025-12-13 | 816.50 | 0.8966 | 220 | 2.0635 | 222 | 0 | 816.50 |
| 2025-12-14 | 813.55 | 0.8382 | 178 | 2.0573 | 182 | 0 | 813.55 |
| 2025-12-15 | 812.81 | 0.8478 | 192 | 2.0568 | 198 | 0 | 812.81 |
| 2025-12-16 | 817.60 | 0.9242 | 205 | 2.0661 | 208 | 0 | 817.60 |
| 2025-12-17 | 824.51 | 1.0021 | 201 | 2.0243 | 210 | 0 | 824.51 |
| 2025-12-18 | 827.61 | 1.0340 | 168 | 2.0464 | 170 | 0 | 827.61 |
| 2025-12-19 | 824.40 | 0.9887 | 221 | 2.0334 | 227 | 0 | 824.40 |
| 2025-12-20 | 816.69 | 0.9018 | 185 | 2.0602 | 190 | 0 | 816.69 |
| 2025-12-21 | 812.78 | 0.8441 | 199 | 2.0891 | 205 | 0 | 812.78 |
| 2025-12-22 | 812.94 | 0.8599 | 184 | 2.0239 | 191 | 0 | 812.94 |
| 2025-12-23 | 818.04 | 0.9304 | 191 | 2.0328 | 196 | 0 | 818.04 |
| 2025-12-24 | 823.98 | 1.0147 | 175 | 2.0521 | 177 | 0 | 823.98 |
| 2025-12-25 | 821.31 | 1.0445 | 196 | 2.0539 | 200 | 1 | 827.61 |
| 2025-12-26 | 819.04 | 0.9972 | 186 | 2.0536 | 189 | 1 | 824.27 |
| 2025-12-27 | 812.57 | 0.9145 | 220 | 2.0382 | 223 | 1 | 816.87 |
| 2025-12-28 | 811.07 | 0.8580 | 180 | 2.0467 | 183 | 1 | 812.53 |
| 2025-12-29 | 810.60 | 0.8696 | 189 | 2.0416 | 191 | 1 | 812.81 |
| 2025-12-30 | 816.18 | 0.9440 | 204 | 2.0661 | 210 | 1 | 817.60 |
| 2025-12-31 | 817.26 | 1.0273 | 191 | 2.0093 | 193 | 1 | 824.51 |

What the quarter-end marker does to the validation loads of 25 to 31 December (same fitted model, marker set to 0 for comparison; check_quarter_end_marker_in_december.csv):

| validation_loads_25_to_31_dec | mean_change_pct | median_change_pct | min_change_pct | max_change_pct |
|---|---|---|---|---|
| 1,389 | 1.234 | 0.782 | -1.674 | 8.836 |

## Predictions against recent prices

| equipment | what | loads | mean | median | p10 | p90 | mean_relative_to_lane_rate |
|---|---|---|---|---|---|---|---|
| Dry Van | Sep to Oct actual (suspect prices excluded) | 5,275 | 2.102 | 2.051 | 1.849 | 2.419 | 1.004 |
| Dry Van | Nov to Dec predicted | 6,780 | 2.106 | 2.066 | 1.871 | 2.390 | 1.008 |
| Flatbed | Sep to Oct actual (suspect prices excluded) | 1,746 | 2.290 | 2.239 | 2.012 | 2.651 | 1.011 |
| Flatbed | Nov to Dec predicted | 2,169 | 2.248 | 2.218 | 2.002 | 2.522 | 1.004 |
| Reefer | Sep to Oct actual (suspect prices excluded) | 2,358 | 2.370 | 2.318 | 2.087 | 2.740 | 1.010 |
| Reefer | Nov to Dec predicted | 3,051 | 2.333 | 2.292 | 2.092 | 2.624 | 1.000 |

Validation predictions: 12,000 rows, min 202.71, median 2,044.22, max 6,848.34.

