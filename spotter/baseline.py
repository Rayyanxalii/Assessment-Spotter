"""Step 3: a simple price rule with no machine learning. Real models must beat it."""
import numpy as np
import pandas as pd

from evaluate import print_errors, split_by_date

DISTANCE_GROUPS = 20


def predict_baseline(train, test):
    """Price = distance x the typical price per mile for that trailer and trip length."""
    # Group limits and typical prices come from the training months only
    limits = np.quantile(train["distance"], np.linspace(0, 1, DISTANCE_GROUPS + 1))
    # Open the ends so shorter or longer trips than any in training still get a group
    limits[0], limits[-1] = -np.inf, np.inf

    train_group = pd.cut(train["distance"], limits, labels=False)
    test_group = pd.cut(test["distance"], limits, labels=False)
    price_per_mile = train["posted_rate"] / train["distance"]
    typical = price_per_mile.groupby([train["equipment"], train_group]).median()

    keys = pd.MultiIndex.from_arrays([test["equipment"], test_group])
    return pd.Series(typical.reindex(keys).to_numpy(), index=test.index) * test["distance"]


def main():
    train, test = split_by_date()
    for name, part in [("train", train), ("test", test)]:
        print(f"{name}: {len(part)} loads, {part.date.min():%d %b} to {part.date.max():%d %b %Y}")
    print_errors("Baseline", test, predict_baseline(train, test))


if __name__ == "__main__":
    main()
