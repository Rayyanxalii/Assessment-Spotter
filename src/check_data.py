"""Step 1: look for problems in the data. Changes no files."""
from pathlib import Path

import pandas as pd

DATA = Path(__file__).parent.parent / "data"

train = pd.read_csv(DATA / "train_test.csv", parse_dates=["date"])
valid = pd.read_csv(DATA / "validation.csv", parse_dates=["date"])


def title(text):
    print(f"\n=== {text} ===")


title("1. Size and missing values")
for name, df in [("train", train), ("validation", valid)]:
    missing = df.isna().sum()
    print(name, df.shape)
    print(missing[missing > 0].to_string() or "no missing values")

title("2. Impossible values and duplicates")
for name, df in [("train", train), ("validation", valid)]:
    print(f"{name}: weight <= 0: {(df.weight <= 0).sum()}, "
          f"distance <= 0: {(df.distance <= 0).sum()}, "
          f"duplicate rows (ignoring load_id): {df.drop(columns='load_id').duplicated().sum()}")
print(f"train: posted_rate <= 0: {(train.posted_rate <= 0).sum()}")

title("3. Text columns")
print(train.equipment.value_counts(dropna=False).to_string())
new_cities = (set(valid.pickup) | set(valid.delivery)) - (set(train.pickup) | set(train.delivery))
print("cities in validation but not in train:", sorted(new_cities) or "none")

title("4. Strange prices (rate per mile)")
rpm = train.posted_rate / train.distance
print(rpm.describe(percentiles=[0.01, 0.5, 0.99]).round(2).to_string())
middle = rpm.median()
print("rows above 2x the median:", (rpm > 2 * middle).sum())
print("rows below half the median:", (rpm < 0.5 * middle).sum())

title("5. Change over time")
train["rpm"] = rpm
monthly = train.groupby(train.date.dt.month)
table = pd.DataFrame({
    "loads": monthly.size(),
    "median_rpm": monthly.rpm.median(),
    "avg_market_index": monthly.market_index.mean(),
    "avg_quote_signal": monthly.quote_signal.mean(),
    # Spearman is less affected by extreme prices than the default correlation
    "quote_vs_rpm": monthly.apply(lambda m: m.quote_signal.corr(m.rpm, method="spearman")),
})
print(table.round(3).to_string())
