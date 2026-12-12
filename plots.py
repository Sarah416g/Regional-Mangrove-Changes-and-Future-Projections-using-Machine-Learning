"""
Name: Sarah Coulibaly
Course: CSE 163
Section: AA

This module draws every figure in the project. analysis.py does the
calculations and passes the results to these functions, which save the
charts as PNG files in the results folder.

All charts use matplotlib's built-in 'ggplot' style. Loss is shown in
brown and gain in teal everywhere.
"""

import os
import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

plt.style.use("ggplot")
plt.rcParams["font.family"] = "DejaVu Sans"

RESULTS = "results"
LOSS = "#a6611a"
GAIN = "#018571"
OCEAN = "#dbe9f6"
LAND = "#f2f2f2"

# Brown (loss) to teal (gain) colors for six classes on the maps
CLASS_COLORS = ["#8c510a", "#d8b365", "#f6e8c3", "#c7eae5", "#5ab4ac",
                "#01665e"]


def save(fig: plt.Figure, file_name: str) -> None:
    """
    Takes in a matplotlib Figure (plt.Figure) and a file name (str).
    Saves the figure as a PNG file in the results folder, closes it, and
    returns None.
    """
    fig.savefig(os.path.join(RESULTS, file_name), dpi=200,
                bbox_inches="tight")
    plt.close(fig)


def global_difference(totals: pd.Series, file_name: str) -> None:
    """
    Takes in a Series (pd.Series) of global extent by year and a file
    name (str). Draws a bar for each year showing how far that year was
    above (teal) or below (brown) 1985, saves the chart, and returns
    None.
    """
    difference = (totals - totals.iloc[0]) / 1000
    colors = difference.apply(lambda value: LOSS if value < 0 else GAIN)
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.bar(difference.index, difference.values, color=colors, width=0.85)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_title("Global mangrove extent compared with 1985")
    ax.set_xlabel("Year")
    ax.set_ylabel("Difference from 1985\n(thousand hectares)")
    save(fig, file_name)


def region_heatmap(by_region: pd.DataFrame, file_name: str) -> None:
    """
    Takes in a DataFrame (pd.DataFrame) of total extent, where rows are
    years and columns are regions, and a file name (str). Draws a
    heatmap of each region's percent change since 1985, with brown cells
    below 1985 and teal cells above it, saves the chart, and returns
    None.
    """
    percent = (by_region / by_region.iloc[0] - 1) * 100
    order = ["Oceania", "North America", "South America", "Africa", "Asia"]
    grid = percent[order].T
    limit = abs(grid.values).max()
    fig, ax = plt.subplots(figsize=(10, 3.4))
    image = ax.imshow(grid.values, aspect="auto", cmap="BrBG",
                      vmin=-limit, vmax=limit)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels(order)
    years = list(grid.columns)
    ax.set_xticks(range(0, len(years), 5))
    ax.set_xticklabels(years[::5])
    ax.grid(False)
    # Write the 2025 value at the end of each row
    for i in range(len(order)):
        ax.text(len(years) - 0.4, i, " " + str(round(grid.iloc[i, -1], 1)) +
                "%", va="center", fontsize=9)
    bar = fig.colorbar(image, ax=ax, pad=0.08)
    bar.set_label("% change from 1985")
    ax.set_title("Percent change in mangrove extent since 1985, by region")
    save(fig, file_name)


def gains_losses_area(yearly: pd.DataFrame, file_name: str) -> None:
    """
    Takes in a DataFrame (pd.DataFrame) of yearly gains and losses and a
    file name (str). Draws gains as a teal area above zero, losses as a
    brown area below zero, and the net change as black points, saves the
    chart, and returns None.
    """
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.fill_between(yearly["year"], 0, yearly["gains"] / 1000, color=GAIN,
                    alpha=0.75, label="Gains (sum of increasing countries)")
    ax.fill_between(yearly["year"], 0, yearly["losses"] / 1000, color=LOSS,
                    alpha=0.75, label="Losses (sum of decreasing countries)")
    ax.plot(yearly["year"], yearly["net"] / 1000, "o", color="black",
            markersize=4, label="Net change")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.legend(loc="lower left", fontsize=8, facecolor="white")
    ax.set_title("Yearly gains, losses and net change")
    ax.set_xlabel("Year")
    ax.set_ylabel("Thousand hectares")
    save(fig, file_name)


def country_lollipop(top: pd.DataFrame, file_name: str) -> None:
    """
    Takes in a DataFrame (pd.DataFrame) of countries with a "net_change"
    column and a file name (str). Draws a lollipop chart with a line
    from zero to a dot at each country's net change, sorted from largest
    loss to largest gain, saves the chart, and returns None.
    """
    top = top.sort_values("net_change")
    values = top["net_change"] / 1000
    colors = values.apply(lambda value: LOSS if value < 0 else GAIN)
    spots = range(len(top))
    fig, ax = plt.subplots(figsize=(7, 6.5))
    ax.hlines(spots, 0, values, color=colors, linewidth=2)
    ax.scatter(values, spots, color=colors, s=60, zorder=3)
    ax.set_yticks(list(spots))
    ax.set_yticklabels(top["cnty_name"])
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_title("Largest net changes by country, 1985-2025")
    ax.set_xlabel("Net change (thousand hectares)")
    save(fig, file_name)


def classed_map(world: gpd.GeoDataFrame, data: gpd.GeoDataFrame, column: str,
                edges: list[float], labels: list[str], title: str,
                legend_title: str, file_name: str,
                names_to_label: list[str] | None = None) -> None:
    """
    Takes in a GeoDataFrame (gpd.GeoDataFrame) of all countries, a
    GeoDataFrame (gpd.GeoDataFrame) of countries with values, the column
    (str) to color by, the class edges (list[float]) passed to pd.cut,
    six legend labels (list[str]), a title (str), a legend title (str),
    a file name (str), and an optional list of country names (list[str])
    to write on the map. Draws a choropleth map with six color classes,
    a light blue ocean, and light gray for countries without data, saves
    the map, and returns None.
    """
    data = data.copy()
    data["group"] = pd.cut(data[column], bins=edges, labels=False)
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.set_facecolor(OCEAN)
    world.plot(ax=ax, color=LAND, edgecolor="#bbbbbb", linewidth=0.3)
    handles = []
    for i in range(len(labels)):
        part = data[data["group"] == i]
        if len(part) > 0:
            part.plot(ax=ax, color=CLASS_COLORS[i], edgecolor="#555555",
                      linewidth=0.3)
        handles.append(Patch(facecolor=CLASS_COLORS[i], edgecolor="#555555",
                             label=labels[i] + " (" + str(len(part)) + ")"))
    handles.append(Patch(facecolor=LAND, edgecolor="#bbbbbb",
                         label="No data"))
    if names_to_label is not None:
        for name in names_to_label:
            row = data[data["cnty_name"] == name]
            if len(row) > 0:
                point = row.geometry.iloc[0].representative_point()
                ax.annotate(name, xy=(point.x, point.y), fontsize=7.5,
                            xytext=(4, -12), textcoords="offset points",
                            bbox={"boxstyle": "round,pad=0.2",
                                  "facecolor": "white", "alpha": 0.85,
                                  "edgecolor": "#888888"})
    ax.legend(handles=handles, loc="lower left", title=legend_title,
              fontsize=8, title_fontsize=8, facecolor="white")
    ax.set_xlim(-180, 180)
    ax.set_ylim(-58, 84)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.grid(False)
    ax.set_title(title)
    save(fig, file_name)


def model_bars(test: pd.DataFrame, best: str, file_name: str) -> None:
    """
    Takes in the test results DataFrame (pd.DataFrame), the name of the
    chosen model (str) and a file name (str). Draws a horizontal bar for
    each model's test error with the value written at the end of each
    bar. The baseline is gray, the chosen model is red and the rest are
    blue. Saves the chart and returns None.
    """
    colors = []
    for name in test["model"]:
        if name == best:
            colors.append("#E24A33")
        elif name.startswith("Baseline"):
            colors.append("#999999")
        else:
            colors.append("#348ABD")
    spots = range(len(test))
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    ax.barh(list(spots), test["mae_percent"], color=colors, height=0.65)
    for i in spots:
        value = test["mae_percent"].iloc[i]
        ax.text(value + 0.01, i, format(value, ".3f"), va="center",
                fontsize=9)
    ax.set_yticks(list(spots))
    ax.set_yticklabels(test["model"])
    ax.invert_yaxis()
    ax.set_xlim(0, test["mae_percent"].max() * 1.15)
    ax.set_title("Test error of each model, 2019-2025 (lower is better)")
    ax.set_xlabel("Mean absolute error (percentage points)")
    save(fig, file_name)


def prediction_error_heatmap(sums: pd.DataFrame, file_name: str) -> None:
    """
    Takes in a DataFrame (pd.DataFrame) of actual ("next_area") and
    predicted ("predicted_area") totals by region and year, and a file
    name (str). Draws a heatmap of the prediction error in percent with
    the number written in each cell, where teal means the prediction was
    too high and brown means it was too low. Saves the chart and returns
    None.
    """
    sums = sums.copy()
    sums["error"] = (sums["predicted_area"] - sums["next_area"]) / \
        sums["next_area"] * 100
    grid = sums.pivot(index="region", columns="target_year", values="error")
    limit = abs(grid.values).max()
    fig, ax = plt.subplots(figsize=(9, 3.4))
    image = ax.imshow(grid.values, aspect="auto", cmap="BrBG",
                      vmin=-limit, vmax=limit)
    for i in range(grid.shape[0]):
        for j in range(grid.shape[1]):
            ax.text(j, i, str(round(grid.iloc[i, j], 2)), ha="center",
                    va="center", fontsize=8)
    ax.set_yticks(range(grid.shape[0]))
    ax.set_yticklabels(grid.index)
    ax.set_xticks(range(grid.shape[1]))
    ax.set_xticklabels(grid.columns)
    ax.grid(False)
    bar = fig.colorbar(image, ax=ax)
    bar.set_label("Prediction error (%)")
    ax.set_title("One-year-ahead prediction error by region (test years)")
    save(fig, file_name)


def region_panels(average: pd.Series, observed: pd.Series,
                  projected: pd.Series, file_name: str) -> None:
    """
    Takes in three Series (pd.Series) indexed by region, which are the
    average 5-year change over 2000-2025, the observed 2020-2025 change,
    and the projected 2025-2030 change, plus a file name (str). Draws
    one small bar chart per region, each with its own y-axis so that
    small regions are not hidden by large ones. Saves the chart and
    returns None.
    """
    order = ["Asia", "Oceania", "South America", "North America", "Africa"]
    labels = ["2000-2025\naverage", "2020-2025\nobserved",
              "2025-2030\nprojected"]
    colors = ["#8EBA42", "#348ABD", "#E24A33"]
    fig, axes = plt.subplots(1, 5, figsize=(14, 3.8))
    for i in range(len(order)):
        name = order[i]
        values = [average[name] / 1000, observed[name] / 1000,
                  projected[name] / 1000]
        ax = axes[i]
        ax.bar(range(3), values, color=colors, width=0.7)
        ax.axhline(0, color="black", linewidth=0.8)
        for j in range(3):
            ax.text(j, values[j], str(round(values[j], 1)), ha="center",
                    va="bottom" if values[j] >= 0 else "top", fontsize=8)
        ax.set_xticks(range(3))
        ax.set_xticklabels(labels, fontsize=7)
        ax.set_title(name, fontsize=11)
        # Leave room above and below the bars for the numbers
        low = min(values + [0])
        high = max(values + [0])
        room = (high - low) * 0.2
        ax.set_ylim(low - room, high + room)
    axes[0].set_ylabel("Five-year change\n(thousand hectares)")
    fig.suptitle("Past and projected five-year change by region")
    fig.tight_layout()
    save(fig, file_name)


def cluster_map(world: gpd.GeoDataFrame, mapped: gpd.GeoDataFrame,
                file_name: str) -> None:
    """
    Takes in a GeoDataFrame (gpd.GeoDataFrame) of all countries, a
    GeoDataFrame (gpd.GeoDataFrame) of countries with a "cluster" column
    from the Local Moran's I test, and a file name (str). Draws a map of
    the cluster labels, saves it, and returns None.
    """
    colors = {"High-High": GAIN, "Low-Low": LOSS, "High-Low": "#80cdc1",
              "Low-High": "#dfc27d", "Not significant": "#cccccc"}
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.set_facecolor(OCEAN)
    world.plot(ax=ax, color=LAND, edgecolor="#bbbbbb", linewidth=0.3)
    handles = []
    for label in colors:
        part = mapped[mapped["cluster"] == label]
        if len(part) > 0:
            part.plot(ax=ax, color=colors[label], edgecolor="#555555",
                      linewidth=0.3)
            handles.append(Patch(facecolor=colors[label],
                                 edgecolor="#555555",
                                 label=label + " (" + str(len(part)) + ")"))
    ax.legend(handles=handles, loc="lower left", fontsize=8,
              title="Local Moran cluster (p < 0.05)", title_fontsize=8,
              facecolor="white")
    ax.set_xlim(-180, 180)
    ax.set_ylim(-58, 84)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.grid(False)
    ax.set_title("Local clusters of percent change, 2000-2020 (k = 4)")
    save(fig, file_name)
