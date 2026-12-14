# Freight Rate Prediction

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
| Normal prices | $77.15 | **$40.72** (1.8%) |
| All loads, including extreme prices | $132.86 | **$96.77** (4.3%) |

The baseline is distance x the typical price per mile for that trailer type and trip length. "Extreme prices" are the 1.5% of test loads priced below half or above double what similar trips cost. They look like data errors, so I report the results both ways.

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
| Choose the model | January-April | May-June |
| Choose the model | January-June | July-August |
| Final check | January-August | September-October |
| Final predictions | January-October | November-December |

## The model

I use Ridge regression, which is linear regression with a penalty on large weights. It predicts the logarithm of the price, so each effect works as a percentage.

| Average error, normal prices | Baseline | Gradient boosting | Ridge |
|---|---|---|---|
| May-June | $148.97 | $54.04 | **$40.43** |
| July-August | $81.56 | $50.92 | **$39.86** |

Ridge won because prices move over time. Tree models struggle to predict price levels they have not seen, while a linear model can follow a trend forward.

The main features I added are the log of the distance, the weekday, the number of days since 1 January, how close the date is to the end of a quarter, and curved effects for the coordinates. Cities the model has never seen are priced from their coordinates.

## The December predictions

The December file has no `market_index`, so I use each day's average from the November-December loads. The price rises from $817 to $875 over the month. The weekly waves come mostly from the market, and the climb comes mainly from the end of the quarter.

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
