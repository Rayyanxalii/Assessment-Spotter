# Freight Rate Prediction

**By Rayyan**

This project predicts the price of freight loads: truck trips that carry goods from one city to another. It is my solution to Spotter's Machine Learning Engineer assessment.

## The problem

I was given 48,000 loads from January to October 2025 with their prices, and 12,000 loads from November and December 2025 without prices. The task is to:

1. Learn from the priced loads and predict the price of the other 12,000.
2. Predict one fixed trip (Lexington to Fort Wayne, 360 miles, Dry Van, 32,000 lb) for every day of December, to see how the model reacts when only the date changes.

Each load has its pickup and delivery city, coordinates, distance, trailer type, weight, date, and two market columns: `market_index` and `quote_signal`.

## Results

I trained on January to August and tested on September and October. The numbers are the average error per load (MAE):

| | Simple baseline | My model |
|---|---|---|
| Normal prices | $77.15 | **$38.29** (1.65%) |
| All loads, including extreme prices | $132.86 | **$94.36** (4.2%) |

The baseline is distance x the typical price per mile for that trailer type and trip length. "Extreme prices" are the 1.5% of test loads priced below half or above double what similar trips cost. They look like data errors, so I report the results both ways.

### All metrics

This is a regression problem, so I use error metrics. Accuracy, precision, recall and F1 are for predicting categories. MAE is my main metric because it reads directly as dollars per load.

| Metric | Baseline, normal prices | My model, normal prices | Baseline, all loads | My model, all loads |
|---|---|---|---|---|
| **MAE**: average error in dollars | $77.15 | **$38.29** | $132.86 | **$94.36** |
| **RMSE**: like MAE, but large errors count more | $105.81 | **$55.26** | $638.33 | **$630.12** |
| **MAPE**: average error as a percentage | 3.48% | **1.65%** | 5.99% | **4.17%** |
| **R²**: share of price differences explained, 1 is perfect | 0.994 | **0.998** | 0.825 | **0.830** |
| **Within 5% of the real price** | 75.1% | **98.5%** | 74.0% | **97.0%** |

R² is high even for the baseline because distance explains most of the price, so it does not separate the models well.

## What I found in the data

- **Distance drives the price.** It explains about 98% of it, but long trips cost less per mile than short ones.
- **`quote_signal` is a trap.** In most months it follows the price per mile almost perfectly, but the direction flips from month to month, and in August it is only noise. It looks like noise in November and December too, so I do not use it.
- **Prices climb during the last month of each quarter**, then drop.
- **Eight cities appear only in the loads to predict.** They affect 12% of those loads.

![quote_signal against price per mile, by month](eda_charts/4_quote_signal.png)

## How I cleaned the data

| Problem | Fix |
|---|---|
| Negative weights | Removed the minus sign, because the sizes look like normal weights |
| Missing weights | Filled with the median weight |
| Missing `market_index` | Filled with the average of the same day |
| Extreme prices (677 loads) | Removed from the training data only |

No load is ever removed from the 12,000 to predict.

## How I split the data

I always test on months that come after the training months, because the real task is to predict the future. A random split would let the model learn from later loads and make it look better than it is.

| Purpose | Train | Test |
|---|---|---|
| Practice test 1: compare all models | January-April | May-June |
| Practice test 2: compare all models | January-June | July-August |
| Final check | January-August | September-October |
| Final predictions | January-October | November-December |

## The model

The model works in two steps:

1. **Ridge regression** predicts the price. It is linear regression with a penalty on large weights. It learns the main rules, such as distance, trailer type and how prices move over time.
2. **Gradient boosting** corrects the small patterns Ridge missed. It does not see the trend and market columns, because tree models struggle to follow prices beyond the levels they were trained on.

Both learn on a log scale, so effects work as percentages.

I compared 15 models on the two practice tests, using the same split. The tree models other than CatBoost used the coordinates without the city names. The numbers are the average error per load on normal prices:

| Model | Type | May-June | July-August |
|---|---|---|---|
| **Ridge + gradient boosting (submitted)** | Combined | **$39** | **$38** |
| Huber | Linear | $41 | $39 |
| Ridge | Linear | $40 | $40 |
| Plain linear regression | Linear | $42 | $39 |
| ElasticNet | Linear | $42 | $44 |
| CatBoost | Trees | $51 | $35 |
| Lasso | Linear | $43 | $46 |
| XGBoost | Trees | $49 | $46 |
| LightGBM | Trees | $53 | $50 |
| Gradient boosting (scikit-learn) | Trees | $54 | $51 |
| Random forest | Trees | $82 | $50 |
| Extra trees | Trees | $90 | $53 |
| Neural network (average of 3 runs) | Other | $68 | $119 |
| Single decision tree | Trees | $99 | $94 |
| K-nearest neighbors | Other | $203 | $141 |
| Baseline price rule | No learning | $149 | $82 |

- **Why the combined model:** it beat Ridge alone in all four practice periods I tried ($37.68 against $39.51 on average), and again in the final check ($38.29 against $40.72).
- **Linear models did well** because prices move over time, and a linear model can follow a trend forward. Tree models on their own struggled.
- **CatBoost** won July-August but was clearly worse in May-June. Over four practice periods it averaged $46.

`src/train_model.py` repeats the comparison for the baseline, Ridge, gradient boosting and the combined model. The other models were side experiments with sensible but untuned settings, and their code is not included.

The main features I added are the log of the distance, the weekday, the number of days since 1 January, how close the date is to the end of a quarter, and curved effects for the coordinates. Cities the model has never seen are priced from their coordinates.

## The December predictions

The December file has no `market_index`, so I use each day's average from the November-December loads. The price rises from $825 to $883 over the month. The weekly waves come mostly from the market, and the climb comes mainly from the end of the quarter.

![December predictions](scorer_results/candidate_december.png)

## Limits

- The training data has no November or December, so the model knows nothing about holidays. It treats Christmas Day like any other Thursday.
- The quarter-end pattern was seen in only three quarters.
- In the final check, the model's October predictions were slightly too low on average, so prices can still move in ways it does not see.

## How to run it

I used Python 3.14.

1. Put the four provided data files in a `data/` folder. They are not included here.

   ```
   data/train_test.csv
   data/validation.csv
   data/validation_predictions_template.csv
   data/december_chart_inputs.csv
   ```

2. Install the dependencies:

   ```bash
   python -m pip install -r requirements.txt
   ```

3. Train the final model and save the predictions. This creates `validation_predictions.csv` and fills the `predicted_rate` column in `data/december_chart_inputs.csv`:

   ```bash
   python src/predict.py
   ```

4. Check both files and draw the December chart:

   ```bash
   python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
   ```

To see the work behind the model:

```bash
python src/check_data.py    # data problems
python src/eda.py           # charts, saved in eda_charts/
python src/train_model.py   # model comparison and the final check
```

## Files

| File | What it does |
|---|---|
| `src/check_data.py` | Looks for problems in the raw data |
| `src/clean_data.py` | Fixes the problems |
| `src/eda.py` | Draws the charts that explore the data |
| `src/evaluate.py` | Splits the data by date and measures the errors |
| `src/baseline.py` | The simple price rule the model has to beat |
| `src/train_model.py` | Builds the features and compares the models |
| `src/predict.py` | Trains the final model and saves the predictions |
| `score.py` | Spotter's scorer, unchanged |
| `validation_predictions.csv` | My predictions for the 12,000 loads |
| `eda_charts/` | Charts from exploring the data |
| `scorer_results/` | The December chart made by the scorer |
