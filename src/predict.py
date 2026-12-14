"""Step 6: train on every month we have, then predict the November and December loads."""
from pathlib import Path

import pandas as pd

from clean_data import DATA, clean_features, load_data, remove_extreme_prices
from train_model import add_features, make_linear_model

PREDICTIONS_FILE = Path(__file__).parent.parent / "validation_predictions.csv"
DECEMBER_FILE = DATA / "december_chart_inputs.csv"


def train_final_model(train):
    return make_linear_model().fit(add_features(train), train["posted_rate"])


def save_validation_predictions(model, validation):
    predicted = pd.Series(model.predict(add_features(validation)).round(2), index=validation["load_id"])
    template = pd.read_csv(DATA / "validation_predictions_template.csv")
    # Match by load_id, so the result is right even if the two files are in a different order
    template["predicted_rate"] = template["load_id"].map(predicted)
    template.to_csv(PREDICTIONS_FILE, index=False)


def add_missing_december_columns(december, train, validation):
    """The December file has no coordinates or market_index, so take them from the other files."""
    filled = december.assign(date=pd.to_datetime(december["date"]))
    for place in ["pickup", "delivery"]:
        cities = train.drop_duplicates(place).set_index(place)
        for part in ["lat", "lon"]:
            filled[f"{place}_{part}"] = filled[place].map(cities[f"{place}_{part}"])
    # validation.csv covers the same days, so its daily average is the real market level
    filled["market_index"] = filled["date"].map(validation.groupby("date")["market_index"].mean())
    return filled


def save_december_predictions(model, train, validation):
    december = pd.read_csv(DECEMBER_FILE)
    inputs = add_missing_december_columns(december, train, validation)
    december["predicted_rate"] = model.predict(add_features(inputs)).round(2)
    december.to_csv(DECEMBER_FILE, index=False)


def main():
    raw_train = load_data("train_test.csv")
    typical_weight = raw_train["weight"].abs().median()
    train = remove_extreme_prices(clean_features(raw_train, typical_weight))
    validation = clean_features(load_data("validation.csv"), typical_weight)

    model = train_final_model(train)
    print(f"Trained on {len(train)} loads, {train.date.min():%d %b} to {train.date.max():%d %b %Y}")

    save_validation_predictions(model, validation)
    save_december_predictions(model, train, validation)
    print(f"Saved {PREDICTIONS_FILE.name} and filled predicted_rate in {DECEMBER_FILE.name}")


if __name__ == "__main__":
    main()
