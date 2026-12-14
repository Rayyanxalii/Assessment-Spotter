"""Step 5: build features, compare the models, and check the winner on later months."""
import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor, make_column_transformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from baseline import predict_baseline
from evaluate import print_errors, split_by_date

# Models are compared on these months only, so September and October stay unseen until the end
PRACTICE_TESTS = [("May-June", "2025-05-01", "2025-07-01"), ("July-August", "2025-07-01", "2025-09-01")]
# Prices start climbing about a month before each quarter ends
QUARTER_END_DAYS = 30
# Lowest average error in a GridSearchCV over four practice periods, April to August
RIDGE_ALPHA = 30
CATEGORIES = ["equipment", "weekday", "pickup", "delivery"]
# Only Ridge sees these, because trees cannot follow prices beyond the levels they were trained on
TREND_FEATURES = ["market_index", "days_since_start", "quarter_end"]


def add_features(df):
    """Build the model inputs. Uses nothing that comes from the price."""
    features = df[["equipment", "pickup", "delivery", "weight", "market_index"]].copy()
    features["weekday"] = df["date"].dt.day_name()

    # With logs, "each extra mile adds a little less" becomes something a linear model can learn
    features["log_distance"] = np.log(df["distance"])
    features["log_distance_squared"] = features["log_distance"] ** 2

    features["days_since_start"] = (df["date"] - pd.Timestamp("2025-01-01")).dt.days
    days_to_quarter_end = (df["date"] + pd.offsets.QuarterEnd(0) - df["date"]).dt.days
    features["quarter_end"] = (1 - days_to_quarter_end / QUARTER_END_DAYS).clip(lower=0)

    # Coordinates let the model price cities it has never seen. Squares allow curved price areas
    for place in ["pickup", "delivery"]:
        lat, lon = df[f"{place}_lat"], df[f"{place}_lon"]
        features[f"{place}_lat"], features[f"{place}_lon"] = lat, lon
        features[f"{place}_lat_squared"], features[f"{place}_lon_squared"] = lat ** 2, lon ** 2
        features[f"{place}_lat_x_lon"] = lat * lon
    return features


def predict_log_price(model):
    """Learn the log of the price, so effects act as percentages. Predictions come back in dollars."""
    return TransformedTargetRegressor(model, func=np.log, inverse_func=np.exp)


def make_linear_model():
    prepare = make_column_transformer(
        # A new city gets 0 in every city column, so only its coordinates are used
        (OneHotEncoder(handle_unknown="ignore"), CATEGORIES),
        remainder=StandardScaler(),
    )
    # Ridge is linear regression that stays stable when columns overlap, like cities and coordinates
    return predict_log_price(make_pipeline(prepare, Ridge(alpha=RIDGE_ALPHA)))


def make_boosting_model(max_iter=800, learning_rate=0.05):
    prepare = make_column_transformer(
        (OneHotEncoder(sparse_output=False), ["equipment", "weekday"]),
        ("drop", ["pickup", "delivery"]),
        remainder="passthrough",
    )
    trees = HistGradientBoostingRegressor(
        max_iter=max_iter, learning_rate=learning_rate, max_leaf_nodes=15, min_samples_leaf=40, random_state=0)
    return predict_log_price(make_pipeline(prepare, trees))


class CombinedModel:
    """Ridge predicts the price, then gradient boosting corrects the small patterns it missed."""

    def fit(self, features, prices):
        self.ridge = make_linear_model().fit(features, prices)
        # 1.05 means the real price was 5% above Ridge's prediction
        correction = prices / self.ridge.predict(features)
        # Fewer, gentler steps than the stand-alone model, because only small corrections are left
        self.boosting = make_boosting_model(max_iter=300, learning_rate=0.03)
        self.boosting.fit(features.drop(columns=TREND_FEATURES), correction)
        return self

    def predict(self, features):
        return self.ridge.predict(features) * self.boosting.predict(features.drop(columns=TREND_FEATURES))


def train_and_predict(model, train, test):
    model.fit(add_features(train), train["posted_rate"])
    return pd.Series(model.predict(add_features(test)), index=test.index)


def main():
    for name, start, end in PRACTICE_TESTS:
        train, test = split_by_date(start, end)
        print(f"\n===== Practice test: {name} =====")
        print_errors("Baseline", test, predict_baseline(train, test))
        print_errors("Ridge", test, train_and_predict(make_linear_model(), train, test))
        print_errors("Gradient boosting", test, train_and_predict(make_boosting_model(), train, test))
        print_errors("Ridge + gradient boosting", test, train_and_predict(CombinedModel(), train, test))

    train, test = split_by_date()
    print("\n===== Final check: September-October =====")
    print_errors("Baseline", test, predict_baseline(train, test))
    print_errors("Ridge", test, train_and_predict(make_linear_model(), train, test))
    print_errors("Ridge + gradient boosting", test, train_and_predict(CombinedModel(), train, test))


if __name__ == "__main__":
    main()
