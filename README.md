# Freight Rate Prediction

**By Rayyan**

My solution to Spotter's Machine Learning Engineer assessment. It predicts the price of freight loads, with an average error of **$38 per load** on normal prices, against **$77** for a simple baseline.

## 1. The problem

- I have 48,000 loads **with prices**, from January to October 2025.
- I have to predict 12,000 loads **without prices**, from November and December 2025.
- The answer is a number, so this is a **regression** problem.
- The model has to predict the **future**. This shaped how I tested everything.

Each load has its cities, coordinates, distance, trailer type, weight, date, `market_index` and `quote_signal`.

## 2. What I found in the data

- **Distance is the strongest feature.** It explains about 98% of the price.
- **Longer trips cost more in total, but less per mile.** Trips under 100 miles cost about $2.95 per mile, and trips over 2,000 miles about $1.91.
- **Distance hides other features.** Weight and `market_index` look useless at first (correlation 0.04). Compared only with similar trips, they rise to 0.47 and 0.44.
- **Prices climb in the last month of each quarter**, then drop.
- **Eight cities appear only in the loads to predict.** They affect 12% of those loads.

![How distance, weight, market, date and weekday relate to price](eda_charts/3_relationships.png)

### The trap: `quote_signal`

- In most months it follows the price per mile almost perfectly.
- Its direction flips between months, and in August it is only noise.
- It looks like noise in November and December too, so I **removed it**.

![quote_signal against price per mile, by month](eda_charts/4_quote_signal.png)

## 3. How I cleaned the data

| Problem | Fix |
|---|---|
| Negative weights | Removed the minus sign, because the sizes look normal |
| Missing weights | Filled with the median weight |
| Missing `market_index` | Filled with the average of the same day |
| Wrong prices (677 loads) | Removed from the training data only |

- **Example of a wrong price:** two Reefer loads from Greensboro to Cincinnati cost $806 and $4,445.
- **How I found them:** a price is wrong if it is below half or above double what similar trips cost.
- No load is ever removed from the 12,000 to predict.

## 4. Features I created

| Feature | Why |
|---|---|
| Log of distance | The cost per mile falls along a curve |
| Weekday | Prices are slightly higher midweek |
| Days since 1 January | Prices rise slowly through the year |
| Closeness to the end of a quarter | Without it, the July-August error jumps from $38 to about $155 |
| Curved effects for coordinates | Help to price cities the model has never seen |

**Standardization:** Ridge penalizes large weights, so I put the number columns on the same scale first. Tree models do not need this.

## 5. How I tested

I split the data **by date**: train on earlier months, test on later ones.

| Purpose | Train | Test |
|---|---|---|
| Practice test 1 | January-April | May-June |
| Practice test 2 | January-June | July-August |
| Final check | January-August | September-October |
| Final predictions | January-October | November-December |

- **Why not a random split?** It made the wrong model look best: $31 in the random test, but more than $50 on future months.
- **Baseline:** distance x the typical price per mile of similar trips, learned from the training months only. Any real model has to beat it.

## 6. Choosing the model

I compared 15 models. The numbers are the average error per load on normal prices:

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

- **Tree models struggled.** Prices move over time, and trees cannot go far beyond the prices they have seen.
- **Ridge can follow the trend**, so I chose it first because it is simple.
- **Then I tested Ridge with gradient boosting.** It beat Ridge in all four practice periods ($37.68 against $39.51 on average), so I switched.
- **CatBoost** won July-August, but averaged $46 over the same four periods.

**How the final model works:**

1. **Ridge** predicts the price. `GridSearchCV` with date-based splits chose its penalty (`alpha` = 30).
2. **Gradient boosting** makes a small correction for the patterns Ridge missed.

The tree models other than CatBoost used coordinates instead of city names. Only Ridge was tuned; the other models used sensible fixed settings.

## 7. Results

Final check on September and October:

| Metric | Baseline, normal prices | My model, normal prices | Baseline, all loads | My model, all loads |
|---|---|---|---|---|
| **MAE**: average error in dollars | $77.15 | **$38.29** | $132.86 | **$94.36** |
| **RMSE**: like MAE, but large errors count more | $105.81 | **$55.26** | $638.33 | **$630.12** |
| **MAPE**: average error as a percentage | 3.48% | **1.65%** | 5.99% | **4.17%** |
| **R²**: share of price differences explained, 1 is perfect | 0.994 | **0.998** | 0.825 | **0.830** |
| **Within 5% of the real price** | 75.1% | **98.5%** | 74.0% | **97.0%** |

R² is high even for the baseline because distance explains most of the price, so it does not separate the models well.

- **MAE is my main metric**, because it reads directly as dollars per load.
- Accuracy, precision, recall and F1 are for predicting categories, so they do not apply here.
- "Normal prices" leaves out the 1.5% of test loads with wrong-looking prices. "All loads" includes them.

## 8. The code

| Open this | What it shows |
|---|---|
| `src/evaluate.py`: `split_by_date` | Splitting the data by date |
| `src/train_model.py`: `add_features` | Creating the features |
| `src/train_model.py`: `make_linear_model` | Standardization and Ridge |
| `src/train_model.py`: `CombinedModel` | The final model |
| `src/predict.py` | Training on all ten months and making the final predictions |

<details>
<summary>All files</summary>

| File | What it does |
|---|---|
| `src/check_data.py` | Looks for problems in the raw data |
| `src/clean_data.py` | Fixes the problems |
| `src/eda.py` | Draws the charts that explore the data |
| `src/evaluate.py` | Splits the data by date and measures the errors |
| `src/baseline.py` | The simple price rule the model has to beat |
| `src/train_model.py` | Builds the features and the final model |
| `src/compare_models.py` | Compares the 15 models on four practice periods |
| `src/tune_model.py` | Finds the best `alpha` for Ridge |
| `src/predict.py` | Trains the final model and saves the predictions |
| `score.py` | Spotter's scorer, unchanged |
| `validation_predictions.csv` | My predictions for the 12,000 loads |

</details>

## 9. December predictions

One fixed trip, where only the date changes. The price rises from $825 to $883.

- **The weekly waves** come mostly from the market.
- **The climb** comes mainly from the end of the quarter.
- The December file has no `market_index`, so I use each day's average from the loads to predict.

![December predictions](scorer_results/candidate_december.png)

## 10. Limits

- The model has never seen a November or December, so it knows nothing about holidays.
- The quarter-end pattern was seen in only three quarters.
- October predictions were about $26 too low on average in the final check, so prices can still move in ways the model does not see.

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
python src/train_model.py   # practice tests and the final check
python src/tune_model.py    # choosing alpha for Ridge
```

To compare all 15 models, which takes several minutes and needs three extra libraries:

```bash
python -m pip install -r requirements-compare.txt
python src/compare_models.py
```
