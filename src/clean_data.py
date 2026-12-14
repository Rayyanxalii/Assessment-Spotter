"""Step 2: clean the data. The original CSV files are never changed."""
from pathlib import Path

import pandas as pd

DATA = Path(__file__).parent.parent / "data"

# A normal price is 0.85 to 1.4 times the typical price of similar trips.
# Nothing falls between that and these limits, so no good rows are lost.
LOWEST_PRICE_RATIO = 0.5
HIGHEST_PRICE_RATIO = 2.0
DISTANCE_GROUPS = 20


def load_data(file_name):
    return pd.read_csv(DATA / file_name, parse_dates=["date"])


def clean_features(df, typical_weight):
    """Fix the input columns. Keeps every row, so it is safe for validation.csv."""
    df = df.copy()
    # The minus sign is a typing error: the sizes look like normal weights
    df["weight"] = df["weight"].abs().fillna(typical_weight)
    # market_index barely changes within a day, so the day's average is a good guess
    daily_average = df.groupby("date")["market_index"].transform("mean")
    df["market_index"] = df["market_index"].fillna(daily_average)
    # quote_signal flips direction between months and is only noise in Nov and Dec
    return df.drop(columns="quote_signal")


def compare_with_similar_trips(df):
    """1.0 means a typical price for that distance and trailer, 2.0 means double."""
    price_per_mile = df["posted_rate"] / df["distance"]
    # Short trips cost more per mile, so compare each trip with similar ones only
    distance_group = pd.qcut(df["distance"], DISTANCE_GROUPS, labels=False)
    typical = price_per_mile.groupby([distance_group, df["equipment"]]).transform("median")
    return price_per_mile / typical


def remove_extreme_prices(df):
    """Drop rows with wrong-looking prices. Only for data that has prices."""
    ratio = compare_with_similar_trips(df)
    return df[ratio.between(LOWEST_PRICE_RATIO, HIGHEST_PRICE_RATIO)]


def main():
    raw_train = load_data("train_test.csv")
    raw_validation = load_data("validation.csv")

    typical_weight = raw_train["weight"].abs().median()
    train = remove_extreme_prices(clean_features(raw_train, typical_weight))
    validation = clean_features(raw_validation, typical_weight)

    for name, before, after in [("train", raw_train, train), ("validation", raw_validation, validation)]:
        print(f"\n=== {name} ===")
        print(f"rows:             {len(before)} -> {len(after)}")
        print(f"negative weights: {(before.weight < 0).sum()} -> {(after.weight < 0).sum()}")
        print(f"missing values:   {before.isna().sum().sum()} -> {after.isna().sum().sum()}")
        print(f"has quote_signal: {'quote_signal' in before} -> {'quote_signal' in after}")


if __name__ == "__main__":
    main()
