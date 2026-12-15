"""Compare 15 models on four practice periods. This is how the final model was chosen.

Needs extra libraries: python -m pip install -r requirements-compare.txt
Takes about 15 minutes, mostly because of CatBoost.
"""
import numpy as np
import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.linear_model import ElasticNet, HuberRegressor, Lasso, LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

from baseline import predict_baseline
from clean_data import remove_extreme_prices
from evaluate import PRACTICE_PERIODS, errors, split_by_date
from train_model import (CATEGORIES, CombinedModel, make_boosting_model, make_linear_model,
                         predict_log_price, train_and_predict)

try:
    from catboost import CatBoostRegressor
    from lightgbm import LGBMRegressor
    from xgboost import XGBRegressor
except ImportError as error:
    raise SystemExit(f"{error}. Run: python -m pip install -r requirements-compare.txt")

NEURAL_NETWORK_RUNS = 3


def with_scaling(model):
    """For models that need all numbers on the same scale. They see the city names."""
    prepare = make_column_transformer(
        (OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORIES),
        remainder=StandardScaler(),
    )
    return predict_log_price(make_pipeline(prepare, model))


def for_trees(model):
    """Trees do not need scaling. They see the coordinates instead of the city names."""
    prepare = make_column_transformer(
        (OneHotEncoder(sparse_output=False), ["equipment", "weekday"]),
        ("drop", ["pickup", "delivery"]),
        remainder="passthrough",
    )
    return predict_log_price(make_pipeline(prepare, model))


class CatBoostOnLogPrice:
    """CatBoost reads category columns directly, and scikit-learn's wrappers cannot copy it."""

    def __init__(self, iterations=2000):
        self.model = CatBoostRegressor(
            iterations=iterations, learning_rate=0.05, depth=6,
            random_seed=0, verbose=0, allow_writing_files=False)

    def fit(self, features, prices):
        self.model.fit(features, np.log(prices), cat_features=CATEGORIES)
        return self

    def predict(self, features):
        return np.exp(self.model.predict(features))


def make_neural_network(seed):
    return with_scaling(MLPRegressor(
        hidden_layer_sizes=(64, 32), early_stopping=True, max_iter=200, random_state=seed))


# Each entry builds a new, untrained model
MODELS = {
    "Ridge + gradient boosting": CombinedModel,
    "Ridge": make_linear_model,
    "Plain linear regression": lambda: with_scaling(LinearRegression()),
    "Huber": lambda: with_scaling(HuberRegressor(max_iter=1000)),
    "Lasso": lambda: with_scaling(Lasso(alpha=0.0001, max_iter=5000)),
    "ElasticNet": lambda: with_scaling(ElasticNet(alpha=0.0001, max_iter=5000)),
    "K-nearest neighbors": lambda: with_scaling(KNeighborsRegressor(n_neighbors=15)),
    "Single decision tree": lambda: for_trees(DecisionTreeRegressor(min_samples_leaf=20, random_state=0)),
    "Random forest": lambda: for_trees(RandomForestRegressor(
        n_estimators=200, min_samples_leaf=3, max_features=0.5, n_jobs=-1, random_state=0)),
    "Extra trees": lambda: for_trees(ExtraTreesRegressor(
        n_estimators=200, min_samples_leaf=3, max_features=0.5, n_jobs=-1, random_state=0)),
    "Gradient boosting": make_boosting_model,
    "LightGBM": lambda: for_trees(LGBMRegressor(
        n_estimators=800, learning_rate=0.05, num_leaves=15, min_child_samples=40, random_state=0, verbose=-1)),
    "XGBoost": lambda: for_trees(XGBRegressor(
        n_estimators=800, learning_rate=0.05, max_depth=5, subsample=0.8, colsample_bytree=0.8, random_state=0)),
    "CatBoost": CatBoostOnLogPrice,
}


def average_error(test, predicted):
    """MAE on normal prices, because no model can predict the extreme ones."""
    normal = remove_extreme_prices(test).index
    return errors(test.loc[normal, "posted_rate"], predicted.loc[normal])["MAE"]


def neural_network_error(train, test):
    """Average of several runs, because the result depends on the random starting point."""
    return np.mean([average_error(test, train_and_predict(make_neural_network(seed), train, test))
                    for seed in range(NEURAL_NETWORK_RUNS)])


def main():
    splits = {name: split_by_date(*dates) for name, dates in PRACTICE_PERIODS.items()}
    results = {"Baseline price rule": {
        name: average_error(test, predict_baseline(train, test)) for name, (train, test) in splits.items()}}

    for model_name, make_model in MODELS.items():
        print(f"Testing {model_name}...", flush=True)
        results[model_name] = {name: average_error(test, train_and_predict(make_model(), train, test))
                               for name, (train, test) in splits.items()}
    print("Testing Neural network...", flush=True)
    results["Neural network"] = {name: neural_network_error(train, test)
                                 for name, (train, test) in splits.items()}

    table = pd.DataFrame(results).T
    table["Average"] = table.mean(axis=1)
    table = table.sort_values("Average")
    print("\nAverage error per load in dollars (MAE, normal prices), best model first")
    print(table.round(2).to_string())
    print(f"\nBest model: {table.index[0]}")


if __name__ == "__main__":
    main()
