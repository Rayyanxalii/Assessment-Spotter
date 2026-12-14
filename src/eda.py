"""Explore the data: correlations, distributions, and the shape of each relationship."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import pandas as pd

from clean_data import clean_features, compare_with_similar_trips, load_data, remove_extreme_prices

CHARTS = Path(__file__).parent.parent / "eda_charts"
BLUE, ORANGE, INK, GRAY, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e7e7e7"
BLUE_TO_RED = LinearSegmentedColormap.from_list("blue_red", ["#257de0", "#efefef", "#dc3c3d"])
WEEKDAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

plt.rcParams.update({
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": GRID,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "axes.axisbelow": True,
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "text.color": INK, "axes.labelcolor": GRAY, "xtick.color": GRAY, "ytick.color": GRAY,
})


def prepare_data():
    raw = load_data("train_test.csv")
    data = remove_extreme_prices(clean_features(raw, raw["weight"].abs().median()))
    # These columns are only for exploring. Those built from the price must never be model inputs
    return data.assign(
        quote_signal=raw["quote_signal"],
        day_of_year=data["date"].dt.dayofyear,
        weekday=data["date"].dt.dayofweek,
        price_per_mile=data["posted_rate"] / data["distance"],
        price_vs_similar=compare_with_similar_trips(data),
    )


def save(figure, file_name):
    figure.tight_layout()
    figure.savefig(CHARTS / file_name, dpi=150)
    plt.close(figure)


def middle_by_group(x, y, groups=20):
    """Typical y along x. Shows the true shape without assuming a straight line."""
    group = pd.qcut(x, groups, labels=False, duplicates="drop")
    return x.groupby(group).median(), y.groupby(group).median()


def plot_correlations(data):
    columns = ["posted_rate", "price_per_mile", "price_vs_similar", "distance", "weight", "market_index",
               "quote_signal", "day_of_year", "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"]
    table = data[columns].corr()
    figure, axis = plt.subplots(figsize=(10, 8.5))
    axis.imshow(table, cmap=BLUE_TO_RED, vmin=-1, vmax=1)
    axis.grid(False)
    axis.set_xticks(range(len(columns)), columns, rotation=45, ha="right")
    axis.set_yticks(range(len(columns)), columns)
    for row in range(len(columns)):
        for column in range(len(columns)):
            value = table.iloc[row, column]
            axis.text(column, row, f"{value:.2f}", ha="center", va="center", fontsize=8,
                      color="white" if abs(value) > 0.8 else INK)
    axis.set_title("Correlation: 1 = rise together, -1 = opposite, 0 = no straight-line link")
    save(figure, "1_correlations.png")


def plot_distributions(data):
    figure, axes = plt.subplots(2, 4, figsize=(16, 7))
    columns = {
        "posted_rate": "Price ($)", "price_per_mile": "Price per mile ($)", "distance": "Distance (miles)",
        "weight": "Weight (lb)", "market_index": "market_index", "quote_signal": "quote_signal",
    }
    for axis, (column, label) in zip(axes.flat, columns.items()):
        axis.hist(data[column], bins=40, color=BLUE, edgecolor="white", linewidth=0.5)
        axis.set_title(label)
    trailers = data["equipment"].value_counts()
    axes[1, 2].bar(trailers.index, trailers, color=BLUE, width=0.5)
    axes[1, 2].set_title("Trailer type")
    months = data["date"].dt.month.value_counts().sort_index()
    axes[1, 3].bar(months.index, months, color=BLUE, width=0.6)
    axes[1, 3].set_xticks(months.index)
    axes[1, 3].set_title("Month (2025)")
    for axis in axes[:, 0]:
        axis.set_ylabel("Number of loads")
    save(figure, "2_distributions.png")


def plot_relationships(data):
    sample = data.sample(4000, random_state=0)
    similar = "Price vs similar trips (1 = typical)"
    panels = [
        ("distance", "posted_rate", "Distance and price: almost straight", "Distance (miles)", "Price ($)"),
        ("distance", "price_per_mile", "Distance and price per mile: curved", "Distance (miles)", "Price per mile ($)"),
        ("weight", "price_vs_similar", "Weight: nearly straight", "Weight (lb)", similar),
        ("market_index", "price_vs_similar", "market_index: nearly straight", "market_index", similar),
        ("day_of_year", "price_vs_similar", "Day of year: rises, then falls", "Day of 2025", similar),
        ("weekday", "price_vs_similar", "Weekday: highest midweek, but only by about 2%", "", similar),
    ]
    figure, axes = plt.subplots(2, 3, figsize=(16, 9))
    for axis, (x, y, title, x_label, y_label) in zip(axes.flat, panels):
        if x == "weekday":
            typical = data.groupby(x)[y].median()
            axis.plot(typical.index, typical, color=ORANGE, linewidth=2, marker="o", markersize=8)
            axis.set_xticks(range(7), WEEKDAYS)
        else:
            axis.scatter(sample[x], sample[y], s=5, color=BLUE, alpha=0.2, linewidths=0, label="One load")
            axis.plot(*middle_by_group(data[x], data[y]), color=ORANGE, linewidth=2, label="Typical value")
        axis.set(title=title, xlabel=x_label, ylabel=y_label)
    legend = axes[0, 0].legend(frameon=False, markerscale=3)
    for handle in legend.legend_handles:
        handle.set_alpha(1)
    save(figure, "3_relationships.png")


def plot_quote_signal(data):
    figure, axes = plt.subplots(2, 5, figsize=(16, 7), sharex=True, sharey=True)
    for axis, (month, loads) in zip(axes.flat, data.groupby(data["date"].dt.month)):
        correlation = loads["quote_signal"].corr(loads["price_per_mile"])
        loads = loads.sample(1000, random_state=0)
        axis.scatter(loads["quote_signal"], loads["price_per_mile"], s=5, color=BLUE, alpha=0.3, linewidths=0)
        axis.set_title(f"{loads['date'].iloc[0]:%B}: {correlation:+.2f}")
    figure.suptitle("quote_signal against price per mile: the direction flips between months (number = correlation)",
                    x=0.01, ha="left", fontweight="bold")
    figure.supxlabel("quote_signal", color=GRAY)
    for axis in axes[:, 0]:
        axis.set_ylabel("Price per mile ($)")
    save(figure, "4_quote_signal.png")


def print_shapes(data):
    """Compare how much a straight line explains with how much any shape explains."""
    pairs = [("distance", "posted_rate")] + [
        (x, "price_per_mile") for x in ["distance", "quote_signal"]] + [
        (x, "price_vs_similar") for x in ["weight", "market_index", "day_of_year", "weekday", "pickup_lat",
                                          "pickup_lon", "delivery_lat", "delivery_lon"]]
    print(f"{'column':<14}{'compared with':<18}{'straight line':>14}{'any shape':>11}")
    for x, y in pairs:
        group = pd.qcut(data[x], 20, labels=False, duplicates="drop")
        group_average = data.groupby(group)[y].transform("mean")
        straight, any_shape = data[x].corr(data[y]) ** 2, group_average.corr(data[y]) ** 2
        print(f"{x:<14}{y:<18}{straight:>14.1%}{any_shape:>11.1%}")


def main():
    CHARTS.mkdir(exist_ok=True)
    data = prepare_data()
    plot_correlations(data)
    plot_distributions(data)
    plot_relationships(data)
    plot_quote_signal(data)
    print_shapes(data)
    print(f"\nCharts saved in {CHARTS}")


if __name__ == "__main__":
    main()
