# Freight Rate Prediction Challenge

See `Freight_Rate_ML_Assessment.pdf` for the assessment instructions.

## Solution

Ridge regression on the log of the price. It was chosen because it gave the steadiest errors when predicting months it had not seen. Average error (MAE) when trained on January to August and tested on September and October:

| | Baseline | Ridge |
|---|---|---|
| Normal prices | $77.15 | **$40.72** |
| All loads, including extreme prices | $132.86 | **$96.77** |

The baseline is distance x the typical price per mile for that trailer type and trip length. "Extreme prices" are the 1.5% of test loads priced below half or above double what similar trips cost.

### How to run it

Tested with Python 3.14.

1. The data files are not in this repository. Put the provided files in a `data/` folder:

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

3. Train the final model and create the predictions. This writes `validation_predictions.csv` and fills the `predicted_rate` column in `data/december_chart_inputs.csv`:

   ```bash
   python predict.py
   ```

4. Check both files and draw the December chart in `scorer_results/candidate_december.png`:

   ```bash
   python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
   ```

Optional, to see the work behind the model:

```bash
python check_data.py    # data problems
python eda.py           # charts in eda_charts/
python train_model.py   # model comparison and the September-October check
```

### Files

| File | Purpose |
|---|---|
| `check_data.py` | Looks for problems in the raw data |
| `clean_data.py` | Fixes weights and missing values, drops `quote_signal`, removes extreme prices from training |
| `eda.py` | Correlations, distributions and the shape of each relationship |
| `evaluate.py` | Splits the data by date and measures errors |
| `baseline.py` | Simple price rule that the model must beat |
| `train_model.py` | Builds the features, compares the models and runs the final check |
| `predict.py` | Trains on January to October and writes the predictions |
| `score.py` | Provided scorer, unchanged |

### Main decisions

- **Split by date.** The task is to predict the two months after the training data ends, so every test uses later months than the training. A random split would hide errors caused by prices changing over time.
- **`quote_signal` is not used.** It follows the price per mile almost exactly, but its direction flips between months, and it is only noise in August. In November and December it looks like noise too (see `eda_charts/4_quote_signal.png`).
- **New cities.** Eight cities appear only in `validation.csv`. The model prices them from their coordinates.
- **December inputs.** That file has no `market_index`, so each day uses the average from `validation.csv` for the same date.

### Known limits

- The training data has no November or December, so the model knows nothing about holidays.
- Prices climb during the last month of a quarter. This was seen in only three quarters, and it drives the rise in the December chart.

# Original instructions

## What to do

1. Train and validate your model using `data/train_test.csv`.
2. Predict every load in `data/validation.csv`. Each load has a unique `load_id`.
3. Fill the matching `predicted_rate` values in `data/validation_predictions_template.csv` and save it as `validation_predictions.csv`.
4. Predict every row in `data/december_chart_inputs.csv` by filling its `predicted_rate` column.
5. Install the scorer requirements and run:

```bash
python -m pip install -r requirements.txt
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
```

The scorer validates both files and creates `scorer_results/candidate_december.png`.

## Submit

- GitHub repository containing your code, dependencies, and run instructions
- `validation_predictions.csv`
- PDF or DOCX report containing your validation, data split approach and `candidate_december.png`
- 2-3 minute Loom link
