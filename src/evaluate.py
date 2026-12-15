"""Step 3: split the data by date and measure prediction errors. Used by every model."""
import numpy as np

from clean_data import clean_features, load_data, remove_extreme_prices

# We must predict the two months after our data ends, so we test on the last two months
TEST_START = "2025-09-01"
# Used to compare and tune models. All end before TEST_START, so the final check stays separate
PRACTICE_PERIODS = {
    "Apr-May": ("2025-04-01", "2025-06-01"),
    "May-Jun": ("2025-05-01", "2025-07-01"),
    "Jun-Jul": ("2025-06-01", "2025-08-01"),
    "Jul-Aug": ("2025-07-01", "2025-09-01"),
}


def split_by_date(test_start=TEST_START, test_end=None):
    """Train on every load before test_start, test on the loads from then until test_end."""
    data = load_data("train_test.csv")
    if test_end is not None:
        data = data[data["date"] < test_end]
    train = data[data["date"] < test_start]
    test = data[data["date"] >= test_start]
    # Learn the typical weight from training months only, so nothing leaks from the test months
    typical_weight = train["weight"].abs().median()
    train = remove_extreme_prices(clean_features(train, typical_weight))
    # Extreme prices stay in the test data, because the real validation set may have them too
    return train, clean_features(test, typical_weight)


def errors(actual, predicted):
    difference = predicted - actual
    return {
        "MAE": difference.abs().mean(),
        "RMSE": np.sqrt((difference ** 2).mean()),
        "MAPE": (difference.abs() / actual).mean() * 100,
        # Share of the price differences between loads that the model explains. 1 is perfect
        "R2": 1 - (difference ** 2).sum() / ((actual - actual.mean()) ** 2).sum(),
        "WITHIN_5": (difference.abs() / actual < 0.05).mean() * 100,
    }


def print_errors(model_name, test, predicted):
    """Show errors on all test loads, and again without the extreme prices."""
    normal = remove_extreme_prices(test).index
    print(f"\n{model_name}")
    for name, rows in [("all loads", test.index), ("normal prices", normal)]:
        result = errors(test.loc[rows, "posted_rate"], predicted.loc[rows])
        print(f"  {name:<14} ({len(rows)} rows)  MAE ${result['MAE']:.2f}  "
              f"RMSE ${result['RMSE']:.2f}  MAPE {result['MAPE']:.2f}%  "
              f"R2 {result['R2']:.3f}  within 5%: {result['WITHIN_5']:.1f}%")
