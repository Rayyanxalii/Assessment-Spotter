"""Find the best alpha for Ridge. Every test uses later months than its training data."""
import numpy as np
from sklearn.model_selection import GridSearchCV

from evaluate import PRACTICE_PERIODS, split_by_date
from train_model import RIDGE_ALPHA, add_features, make_linear_model

ALPHAS = [0.001, 0.01, 0.1, 1, 10, 20, 30, 40, 50, 100, 300, 1000]


def time_based_splits(dates):
    """GridSearchCV's normal split would train on later months than it tests, so we give it ours."""
    return [(np.where(dates < start)[0], np.where((dates >= start) & (dates < end))[0])
            for start, end in PRACTICE_PERIODS.values()]


def main():
    # January to August only. The final check months are not used for tuning
    data, _ = split_by_date()
    search = GridSearchCV(
        make_linear_model(),
        {"regressor__ridge__alpha": ALPHAS},
        cv=time_based_splits(data["date"]),
        scoring="neg_mean_absolute_error",
    )
    search.fit(add_features(data), data["posted_rate"])

    print("alpha     average error")
    for alpha, score in zip(ALPHAS, search.cv_results_["mean_test_score"]):
        print(f"{alpha:<9} ${-score:.2f}")
    print(f"\nBest alpha: {search.best_params_['regressor__ridge__alpha']} (the model uses {RIDGE_ALPHA})")


if __name__ == "__main__":
    main()
