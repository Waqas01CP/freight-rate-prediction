# Results

Produced by `python run_pipeline.py` on 2026-12-09 with Python 3.12.10, numpy 2.5.5, pandas 2.3.3, scikit-learn 1.9.1, matplotlib 3.11.2, seed 42. Every table below is also a CSV file in this folder. Money is in dollars. "No suspect" means test rows with a suspect price left out of the metric only; no test row is ever dropped from prediction.

## Chosen configuration

- Model: **linear_gbm**; suspect prices: **drop**; time trend: **no**; market_index: **no**; quote_signal: **no**.
- Inputs: log distance, equipment, weight, weight missing flag, weight capped flag, pickup and delivery coordinates, day of week, pickup city, delivery city (linear part).
- Final training: 48,000 labelled loads, 677 with suspect prices, 47,323 used by the model.
- If every configuration had to carry a time trend, the same rule would choose: gbm | drop | trend+market_index+quote_signal.

## Headline numbers

| configuration | main MAE | main MAE (no suspect) | main MAPE % (no suspect) | stability MAE | stability MAE (no suspect) | stability MAPE % (no suspect) | unseen_city MAE | unseen_city MAE (no suspect) | unseen_city MAPE % (no suspect) |
|---|---|---|---|---|---|---|---|---|---|
| Chosen: linear_gbm | drop | no_trend | 97.90 | 41.88 | 1.78 | 103.26 | 51.30 | 2.12 | 104.97 | 46.16 | 1.93 |
| Baseline: baseline | drop | no_trend | 135.77 | 80.28 | 3.42 | 138.63 | 87.05 | 3.74 | 141.13 | 82.75 | 3.78 |
| Trend required: gbm | drop | trend+market_index+quote_signal | 110.65 | 54.83 | 2.24 | 145.46 | 94.13 | 3.54 | 124.94 | 66.56 | 2.65 |

## Tests (D1)

| test | train_period | test_period | train_rows | test_rows | held_out_cities |
|---|---|---|---|---|---|
| main | 2025-01-01 to 2025-08-31 | 2025-09-01 to 2025-10-31 | 38,477 | 9,523 |  |
| stability | 2025-01-01 to 2025-06-30 | 2025-07-01 to 2025-08-31 | 28,806 | 9,671 |  |
| unseen_city | 2025-01-01 to 2025-08-31 | 2025-09-01 to 2025-10-31 | 28,431 | 2,516 | Bakersfield, Hartford, Memphis, New York, San Antonio, Toledo, Tulsa, Washington |

Held-out cities (seed 42): Bakersfield, Hartford, Memphis, New York, San Antonio, Toledo, Tulsa, Washington.

## How the configuration was chosen

1. Stability test vetoes: a configuration is eligible only if its MAE on the stability test is not clearly worse than the best one there (95% paired bootstrap interval of the difference, resampling whole days, reaches zero or below).
2. Main test ranks: among eligible configurations the lowest MAE on all test rows leads.
3. Close means simpler: among eligible configurations whose main-test MAE is close to the leader's (the interval of the difference contains zero), the simplest is chosen: model first (baseline, linear, gbm, linear_gbm), then fewer optional inputs, then treatment (keep, drop, robust).

Top 15 of 74 configurations (eligible first, then by main-test MAE); full list in selection.csv:

| model | treatment | features | main_MAE | stability_MAE | eligible | close_to_leader | main_leader | chosen |
|---|---|---|---|---|---|---|---|---|
| linear_gbm | drop | no_trend | 97.90 | 103.26 | yes | yes | yes | yes |
| linear_gbm | robust | no_trend | 98.10 | 103.59 | yes | yes |  |  |
| linear_gbm | drop | no_trend+market_index+quote_signal | 153.83 | 107.29 | yes |  |  |  |
| linear_gbm | robust | no_trend+market_index+quote_signal | 155.23 | 107.15 | yes |  |  |  |
| linear | drop | no_trend+market_index | 169.84 | 108.53 | yes |  |  |  |
| linear | drop | no_trend+market_index+quote_signal | 169.88 | 109.15 | yes |  |  |  |
| linear | robust | no_trend+market_index | 170.98 | 109.44 | yes |  |  |  |
| linear | robust | no_trend+market_index+quote_signal | 171.53 | 110.04 | yes |  |  |  |
| gbm | drop | no_trend+market_index | 171.73 | 107.61 | yes |  |  |  |
| gbm | robust | no_trend+market_index | 171.91 | 108.20 | yes |  |  |  |
| linear_gbm | drop | no_trend+market_index | 172.96 | 104.96 | yes |  |  |  |
| linear_gbm | robust | no_trend+market_index | 175.05 | 105.79 | yes |  |  |  |
| linear_gbm | robust | no_trend+quote_signal | 89.17 | 121.35 |  |  |  |  |
| linear_gbm | drop | no_trend+quote_signal | 89.87 | 121.93 |  |  |  |  |
| gbm | robust | no_trend+quote_signal | 90.05 | 131.74 |  |  |  |  |

## D6: models

Other choices held at the chosen configuration. "Main MAE minus chosen" is on all main-test rows, with its 95% day-block bootstrap interval.

| model | Main MAE (all rows) | Main MAE (no suspect) | Main MAPE % (all rows) | Main MAPE % (no suspect) | Main RMSE (all rows) | Main RMSE (no suspect) | Stability MAE (all rows) | Stability MAE (no suspect) | Unseen city MAE (all rows) | Unseen city MAE (no suspect) | Main MAE minus chosen | 95% low | 95% high | Chosen |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline | 135.77 | 80.28 | 5.92 | 3.42 | 638.28 | 115.34 | 138.63 | 87.05 | 141.13 | 82.75 | 37.88 | 35.76 | 40.10 |  |
| linear | 103.75 | 47.75 | 4.53 | 2.00 | 633.01 | 73.59 | 106.88 | 54.97 | 110.12 | 51.43 | 5.85 | 5.10 | 6.64 |  |
| gbm | 99.42 | 43.42 | 4.42 | 1.90 | 631.15 | 64.18 | 105.20 | 53.26 | 108.95 | 50.33 | 1.53 | 1.06 | 2.00 |  |
| linear_gbm | 97.90 | 41.88 | 4.30 | 1.78 | 630.82 | 62.31 | 103.26 | 51.30 | 104.97 | 46.16 | 0.00 | 0.00 | 0.00 | yes |

Lowest on the main test, all rows: MAE ['linear_gbm'], MAPE ['linear_gbm'], RMSE ['linear_gbm']. The three metrics agree.

## D3: suspect prices

Other choices held at the chosen configuration. "Main MAE minus chosen" is on all main-test rows, with its 95% day-block bootstrap interval.

| suspect_price_treatment | Main MAE (all rows) | Main MAE (no suspect) | Main MAPE % (all rows) | Main MAPE % (no suspect) | Main RMSE (all rows) | Main RMSE (no suspect) | Stability MAE (all rows) | Stability MAE (no suspect) | Unseen city MAE (all rows) | Unseen city MAE (no suspect) | Main MAE minus chosen | 95% low | 95% high | Chosen |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| keep | 111.50 | 55.82 | 4.93 | 2.43 | 632.17 | 83.86 | 116.84 | 65.01 | 121.98 | 63.46 | 13.60 | 12.64 | 14.60 |  |
| drop | 97.90 | 41.88 | 4.30 | 1.78 | 630.82 | 62.31 | 103.26 | 51.30 | 104.97 | 46.16 | 0.00 | 0.00 | 0.00 | yes |
| robust | 98.10 | 42.07 | 4.30 | 1.78 | 630.96 | 62.85 | 103.59 | 51.63 | 105.34 | 46.59 | 0.21 | -0.18 | 0.60 |  |

Lowest on the main test, all rows: MAE ['drop'], MAPE ['robust'], RMSE ['drop']. The three metrics disagree, so MAE decides.

## D4: market_index, quote_signal and the time trend

Other choices held at the chosen configuration. "Main MAE minus chosen" is on all main-test rows, with its 95% day-block bootstrap interval.

| features | Main MAE (all rows) | Main MAE (no suspect) | Main MAPE % (all rows) | Main MAPE % (no suspect) | Main RMSE (all rows) | Main RMSE (no suspect) | Stability MAE (all rows) | Stability MAE (no suspect) | Unseen city MAE (all rows) | Unseen city MAE (no suspect) | Main MAE minus chosen | 95% low | 95% high | Chosen |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| trend | 150.46 | 95.35 | 6.62 | 4.01 | 632.09 | 122.77 | 229.62 | 179.53 | 155.20 | 97.25 | 52.57 | 46.94 | 58.25 |  |
| trend+quote_signal | 158.57 | 103.61 | 6.99 | 4.39 | 632.69 | 129.53 | 225.14 | 174.99 | 164.23 | 106.47 | 60.68 | 55.96 | 65.50 |  |
| trend+market_index | 108.28 | 52.40 | 4.67 | 2.18 | 634.41 | 78.83 | 206.67 | 156.25 | 114.69 | 56.12 | 10.38 | 6.59 | 14.22 |  |
| trend+market_index+quote_signal | 101.97 | 46.00 | 4.41 | 1.91 | 632.64 | 68.23 | 176.88 | 126.02 | 108.07 | 49.40 | 4.07 | 1.97 | 6.10 |  |
| no_trend | 97.90 | 41.88 | 4.30 | 1.78 | 630.82 | 62.31 | 103.26 | 51.30 | 104.97 | 46.16 | 0.00 | 0.00 | 0.00 | yes |
| no_trend+quote_signal | 89.87 | 33.76 | 3.93 | 1.40 | 629.04 | 51.44 | 121.93 | 70.38 | 96.85 | 37.96 | -8.02 | -9.99 | -6.18 |  |
| no_trend+market_index | 172.96 | 118.02 | 7.31 | 4.94 | 652.42 | 151.41 | 104.96 | 52.93 | 178.90 | 121.33 | 75.07 | 68.90 | 81.70 |  |
| no_trend+market_index+quote_signal | 153.83 | 98.60 | 6.54 | 4.14 | 645.84 | 126.13 | 107.29 | 55.32 | 160.47 | 102.64 | 55.93 | 51.03 | 61.01 |  |

Lowest on the main test, all rows: MAE ['no_trend+quote_signal'], MAPE ['no_trend+quote_signal'], RMSE ['no_trend+quote_signal']. The three metrics agree.

## Distance rule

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

| distance_rule | split | MAE_all | MAE_clean | MAPE_pct_clean | RMSE_clean |
|---|---|---|---|---|---|
| lane | main | 97.90 | 41.88 | 1.78 | 62.31 |
| lane | stability | 103.26 | 51.30 | 2.12 | 74.91 |
| straight_ratio | main | 97.71 | 41.68 | 1.82 | 61.82 |
| straight_ratio | stability | 103.45 | 51.47 | 2.17 | 75.16 |

## Error by test month

| test | month | model | MAE_all | MAE_clean | mean_signed_error_pct_clean |
|---|---|---|---|---|---|
| main | 2025-09 | chosen | 95.23 | 43.96 | -0.64 |
| main | 2025-10 | chosen | 100.46 | 39.87 | -0.87 |
| main | 2025-09 | baseline | 133.04 | 82.21 | -0.76 |
| main | 2025-10 | baseline | 138.40 | 78.42 | -1.07 |
| main | 2025-09 | trend required | 110.05 | 58.99 | -1.76 |
| main | 2025-10 | trend required | 111.24 | 50.82 | -1.67 |
| stability | 2025-07 | chosen | 118.85 | 65.08 | -2.11 |
| stability | 2025-08 | chosen | 87.16 | 37.06 | 0.73 |
| stability | 2025-07 | baseline | 148.67 | 95.20 | -2.32 |
| stability | 2025-08 | baseline | 128.26 | 78.63 | 0.74 |
| stability | 2025-07 | trend required | 133.86 | 80.21 | 1.58 |
| stability | 2025-08 | trend required | 157.44 | 108.51 | 2.44 |

## Cleaning counts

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

## Suspect prices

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

Rate per mile divided by the reference rate (lane and equipment, else lane, else equipment and distance band):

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

## Market inputs by month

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

## December chart (D5)

market_index and quote_signal for each December date are the mean of that date's validation loads (inputs only); the model uses them only if its inputs include them. Coordinates come from the labelled data:

| city | lat | lon |
|---|---|---|
| Lexington | 36.99152 | -84.99876 |
| Fort Wayne | 41.31561 | -85.36206 |

| date | predicted_rate | market_index_filled | market_index_from_loads | quote_signal_filled | quote_signal_from_loads | predicted_rate_if_trend_required |
|---|---|---|---|---|---|---|
| 2025-12-01 | 821.58 | 0.8349 | 199 | 2.0520 | 203 | 819.66 |
| 2025-12-02 | 828.36 | 0.9147 | 212 | 2.0341 | 217 | 826.30 |
| 2025-12-03 | 833.38 | 0.9941 | 209 | 2.0533 | 213 | 831.45 |
| 2025-12-04 | 836.39 | 1.0240 | 198 | 2.0657 | 202 | 831.45 |
| 2025-12-05 | 832.51 | 0.9751 | 181 | 2.0474 | 185 | 829.42 |
| 2025-12-06 | 825.33 | 0.8892 | 202 | 2.0253 | 206 | 824.65 |
| 2025-12-07 | 818.41 | 0.8306 | 195 | 2.0504 | 200 | 818.76 |
| 2025-12-08 | 821.58 | 0.8401 | 159 | 2.0400 | 163 | 820.81 |
| 2025-12-09 | 828.36 | 0.9173 | 204 | 2.0501 | 211 | 826.30 |
| 2025-12-10 | 833.38 | 0.9989 | 193 | 2.0478 | 197 | 831.45 |
| 2025-12-11 | 836.39 | 1.0272 | 190 | 2.0471 | 196 | 832.67 |
| 2025-12-12 | 832.51 | 0.9814 | 203 | 2.0452 | 206 | 829.82 |
| 2025-12-13 | 825.33 | 0.8966 | 220 | 2.0635 | 222 | 824.03 |
| 2025-12-14 | 818.41 | 0.8382 | 178 | 2.0573 | 182 | 820.37 |
| 2025-12-15 | 821.58 | 0.8478 | 192 | 2.0568 | 198 | 820.81 |
| 2025-12-16 | 828.36 | 0.9242 | 205 | 2.0661 | 208 | 826.28 |
| 2025-12-17 | 833.38 | 1.0021 | 201 | 2.0243 | 210 | 831.54 |
| 2025-12-18 | 836.39 | 1.0340 | 168 | 2.0464 | 170 | 833.53 |
| 2025-12-19 | 832.51 | 0.9887 | 221 | 2.0334 | 227 | 830.09 |
| 2025-12-20 | 825.33 | 0.9018 | 185 | 2.0602 | 190 | 824.94 |
| 2025-12-21 | 818.41 | 0.8441 | 199 | 2.0891 | 205 | 818.82 |
| 2025-12-22 | 821.58 | 0.8599 | 184 | 2.0239 | 191 | 820.44 |
| 2025-12-23 | 828.36 | 0.9304 | 191 | 2.0328 | 196 | 827.16 |
| 2025-12-24 | 833.38 | 1.0147 | 175 | 2.0521 | 177 | 831.78 |
| 2025-12-25 | 836.39 | 1.0445 | 196 | 2.0539 | 200 | 834.54 |
| 2025-12-26 | 832.51 | 0.9972 | 186 | 2.0536 | 189 | 831.45 |
| 2025-12-27 | 825.33 | 0.9145 | 220 | 2.0382 | 223 | 826.30 |
| 2025-12-28 | 818.41 | 0.8580 | 180 | 2.0467 | 183 | 820.91 |
| 2025-12-29 | 821.58 | 0.8696 | 189 | 2.0416 | 191 | 822.37 |
| 2025-12-30 | 828.36 | 0.9440 | 204 | 2.0661 | 210 | 826.28 |
| 2025-12-31 | 833.38 | 1.0273 | 191 | 2.0093 | 193 | 836.39 |

## Predictions against recent prices

| equipment | what | loads | mean | median | p10 | p90 | mean_relative_to_lane_rate |
|---|---|---|---|---|---|---|---|
| Dry Van | Sep to Oct actual (suspect prices excluded) | 5,275 | 2.102 | 2.051 | 1.849 | 2.419 | 1.004 |
| Dry Van | Nov to Dec predicted (chosen) | 6,780 | 2.086 | 2.041 | 1.844 | 2.398 | 0.998 |
| Dry Van | Nov to Dec predicted (trend required) | 6,780 | 2.109 | 2.064 | 1.878 | 2.403 | 1.010 |
| Flatbed | Sep to Oct actual (suspect prices excluded) | 1,746 | 2.290 | 2.239 | 2.012 | 2.651 | 1.011 |
| Flatbed | Nov to Dec predicted (chosen) | 2,169 | 2.254 | 2.207 | 1.993 | 2.585 | 1.006 |
| Flatbed | Nov to Dec predicted (trend required) | 2,169 | 2.236 | 2.203 | 2.002 | 2.511 | 0.999 |
| Reefer | Sep to Oct actual (suspect prices excluded) | 2,358 | 2.370 | 2.318 | 2.087 | 2.740 | 1.010 |
| Reefer | Nov to Dec predicted (chosen) | 3,051 | 2.352 | 2.300 | 2.073 | 2.699 | 1.006 |
| Reefer | Nov to Dec predicted (trend required) | 3,051 | 2.321 | 2.275 | 2.078 | 2.616 | 0.994 |

Validation predictions: 12,000 rows, min 193.97, median 2,034.01, max 6,830.86. With the trend required they would differ by a median of 0.37%.

