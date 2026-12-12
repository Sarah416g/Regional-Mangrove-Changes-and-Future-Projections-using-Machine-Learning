"""
Name: Sarah Coulibaly
Course: CSE 163
Section: AA

This is the main program for the project. Running it loads the data,
answers all four research questions, prints the key numbers, and saves
every figure and table into the results folder.

Run with:  python analysis.py
"""

import os
import pandas as pd
import geopandas as gpd

import data_processing
import ml_models
import spatial_analysis
import plots

EXTENT_FILE = "data/Mangrove_Extent.csv"
BOUNDARY_FILE = "data/naturalearth_lowres/naturalearth_lowres.shp"
RESULTS = "results"

# The five regions, in the order they are printed
REGIONS = ["Asia", "Africa", "North America", "South America", "Oceania"]

# Years used for the machine learning splits
VALIDATION_TRAIN_END = 2014
VALIDATION_START = 2015
VALIDATION_END = 2018
TEST_START = 2019
TEST_END = 2025
FUTURE_YEAR = 2030


def question_one(extent: pd.DataFrame, long_data: pd.DataFrame,
                 world: gpd.GeoDataFrame) -> None:
    """
    Takes in a DataFrame (pd.DataFrame) of mangrove extent, the long
    DataFrame (pd.DataFrame) of extent, and a GeoDataFrame
    (gpd.GeoDataFrame) of countries. Answers research question 1 (how
    mangrove extent, gains and losses changed from 1985 to 2025), prints
    the results, saves figures 1-5, and returns None.
    """
    print("===== Research Question 1 =====")

    # Global total over time
    totals = data_processing.global_totals(long_data)
    start = totals[data_processing.FIRST_YEAR]
    end = totals[data_processing.LAST_YEAR]
    print("Global extent 1985:", round(start), "ha")
    print("Global extent 2025:", round(end), "ha")
    print("Change:", round(end - start), "ha (",
          round((end - start) / start * 100, 2), "% )")
    print("Lowest year:", totals.idxmin(), round(totals.min()), "ha")
    print("Highest year:", totals.idxmax(), round(totals.max()), "ha")

    plots.global_difference(totals, "fig1_global_extent.png")

    # Each region over time, with the region name at the end of its line
    by_region = data_processing.region_totals(long_data)
    by_region.to_csv(os.path.join(RESULTS, "region_totals.csv"))
    plots.region_heatmap(by_region, "fig2_region_extent.png")

    print("Change by region, 1985 to 2025:")
    for region in REGIONS:
        first = by_region[region].iloc[0]
        last = by_region[region].iloc[-1]
        print("  ", region, round(last - first), "ha (",
              round((last - first) / first * 100, 2), "% )")

    # Yearly gains and losses (added up from country-level changes)
    yearly = data_processing.gains_and_losses(extent)
    yearly.to_csv(os.path.join(RESULTS, "yearly_gains_losses.csv"),
                  index=False)
    plots.gains_losses_area(yearly, "fig3_gains_losses.png")
    worst = yearly.sort_values("net").iloc[0]
    print("Worst net year:", int(worst["year"]), round(worst["net"]), "ha")

    # Country changes 1985 to 2025
    changes = data_processing.change_between(extent, 1985, 2025)
    changes.to_csv(os.path.join(RESULTS, "country_change_1985_2025.csv"),
                   index=False)
    ranked = changes.sort_values("net_change")
    biggest = ranked.head(10)
    print("Largest net losses:")
    print(biggest[["cnty_name", "net_change", "percent_change"]]
          .to_string(index=False))
    print("Largest net gains:")
    print(ranked.tail(10)[["cnty_name", "net_change", "percent_change"]]
          .to_string(index=False))

    # Lollipop chart of the ten biggest losers and ten biggest gainers
    top = pd.concat([ranked.head(10), ranked.tail(10)])
    plots.country_lollipop(top, "fig4_top_countries.png")

    # Map of net change
    mapped = data_processing.join_to_map(world, changes)
    plots.classed_map(
        world, mapped, "net_change",
        [-1e9, -20000, -5000, 0, 5000, 20000, 1e9],
        ["Loss over 20,000 ha", "Loss 5,000-20,000 ha", "Loss under 5,000 ha",
         "Gain under 5,000 ha", "Gain 5,000-20,000 ha",
         "Gain over 20,000 ha"],
        "Net change in mangrove extent by country, 1985-2025",
        "Net change 1985-2025", "fig5_net_change_map.png",
        names_to_label=["Indonesia", "Myanmar", "Nigeria", "Cuba",
                        "Australia", "India"])

    # PySAL: are historical percent changes (1985-2025) clustered?
    clustered = mapped.dropna(subset=["percent_change"])
    clustered = clustered.reset_index(drop=True)
    weights = spatial_analysis.make_weights(clustered)
    moran = spatial_analysis.global_moran(clustered["percent_change"],
                                          weights)
    print("Moran's I for percent change 1985-2025:", round(moran["I"], 3),
          " p-value:", moran["p_value"], " countries:", len(clustered))


def question_two(extent: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    """
    Takes in a DataFrame (pd.DataFrame) of mangrove extent. Answers
    research question 2 by training and comparing the machine learning
    models, prints the results, and saves figures 6 and 7. Returns a
    tuple (tuple[pd.DataFrame, str]) of the machine learning table and
    the name of the best model.
    """
    print("===== Research Question 2 =====")
    table = ml_models.build_table(extent)
    print("ML table rows:", len(table), " countries:",
          table["iso"].nunique())

    # Step 1: choose the best setting using a validation period
    validation = ml_models.compare_models(table, VALIDATION_TRAIN_END,
                                          VALIDATION_START, VALIDATION_END)
    validation.to_csv(os.path.join(RESULTS, "model_validation.csv"),
                      index=False)
    print("Validation results (train to 2014, validate 2015-2018):")
    print(validation.round(3).to_string(index=False))
    best = ml_models.pick_best(validation)
    print("Best model on validation:", best)

    # Step 2: retrain everything up to 2018 and test on 2019-2025
    test = ml_models.compare_models(table, VALIDATION_END, TEST_START,
                                    TEST_END)
    test.to_csv(os.path.join(RESULTS, "model_test.csv"), index=False)
    print("Test results (train to 2018, test 2019-2025):")
    print(test.round(3).to_string(index=False))

    plots.model_bars(test, best, "fig6_model_comparison.png")

    # Predicted vs actual, added up to each region and year
    predictions = ml_models.test_predictions(table, best, VALIDATION_END,
                                             TEST_START, TEST_END)
    regions = extent[["iso", "region"]]
    predictions = predictions.merge(regions, on="iso")
    sums = predictions.groupby(["region", "target_year"])[
        ["next_area", "predicted_area"]].sum().reset_index()
    plots.prediction_error_heatmap(sums, "fig7_predicted_vs_actual.png")

    percent_off = abs(sums["predicted_area"] - sums["next_area"]) / \
        sums["next_area"] * 100
    # Look inside the chosen model if it is linear (easy to interpret)
    if best == "Linear Regression":
        model = ml_models.get_model(best)
        train = ml_models.split_by_year(table, 1991, TEST_END)
        model.fit(train[ml_models.FEATURES], train["next_change"])
        print("Linear Regression coefficients (trained on all years):")
        for i in range(len(ml_models.FEATURES)):
            print("  ", ml_models.FEATURES[i], round(model.coef_[i], 4))

    print("Region-year predictions are off by", round(percent_off.mean(), 3),
          "% on average (max", round(percent_off.max(), 3), "%)")
    return table, best


def question_three(extent: pd.DataFrame, table: pd.DataFrame, best: str,
                   world: gpd.GeoDataFrame) -> None:
    """
    Takes in a DataFrame (pd.DataFrame) of mangrove extent, the machine
    learning DataFrame (pd.DataFrame), the name of the best model (str),
    and a GeoDataFrame (gpd.GeoDataFrame) of countries. Answers research
    question 3 by projecting mangrove area to 2030 and comparing it with
    past change, prints the results, saves figures 8 and 9, and returns
    None.
    """
    print("===== Research Question 3 =====")
    future = ml_models.project_future(extent, table, best, FUTURE_YEAR)
    future.to_csv(os.path.join(RESULTS, "projection_2030.csv"), index=False)

    ranked = future.sort_values("projected_change")
    print("Largest projected losses 2025-2030:")
    print(ranked.head(8)[["cnty_name", "projected_change",
                          "projected_percent"]].round(2).to_string(
                              index=False))
    print("Largest projected gains 2025-2030:")
    print(ranked.tail(8)[["cnty_name", "projected_change",
                          "projected_percent"]].round(2).to_string(
                              index=False))
    total_now = future["area_2025"].sum()
    total_future = future["projected_area"].sum()
    print("Global 2025:", round(total_now), " projected 2030:",
          round(total_future), " change:", round(total_future - total_now))

    # Compare each region's projected 5-year change with its last 5 years
    history = data_processing.change_between(extent, 2020, 2025)
    old = history.groupby("region")["net_change"].sum()
    new = future.groupby("region")["projected_change"].sum()
    long_term = data_processing.change_between(extent, 2000, 2025)
    average = long_term.groupby("region")["net_change"].sum() / 5
    print("Region comparison (hectares per 5 years):")
    for region in REGIONS:
        print("  ", region, " 2020-2025:", round(old[region]),
              " average 5-yr 2000-2025:", round(average[region]),
              " projected 2025-2030:", round(new[region]))

    plots.region_panels(average, old, new, "fig8_region_projection.png")

    mapped = data_processing.join_to_map(world, future)
    mapped = mapped.reset_index(drop=True)

    # PySAL: are the projected changes clustered like the past ones?
    weights = spatial_analysis.make_weights(mapped)
    moran = spatial_analysis.global_moran(mapped["projected_percent"],
                                          weights)
    print("Moran's I for projected percent change 2025-2030:",
          round(moran["I"], 3), " p-value:", moran["p_value"])
    clusters = spatial_analysis.local_clusters(mapped["projected_percent"],
                                               weights)
    mapped["cluster"] = clusters
    for label in ["High-High", "Low-Low"]:
        names = list(mapped[mapped["cluster"] == label]["cnty_name"])
        print("  Projected", label, ":", names)
    plots.classed_map(
        world, mapped, "projected_percent",
        [-1e9, -3, -1, 0, 1, 3, 1e9],
        ["Loss over 3%", "Loss 1-3%", "Loss under 1%", "Gain under 1%",
         "Gain 1-3%", "Gain over 3%"],
        "Projected percent change in mangrove extent, 2025-2030",
        "Projected change 2025-2030", "fig9_projection_map.png",
        names_to_label=list(ranked.head(3)["cnty_name"]) +
        list(ranked.tail(3)["cnty_name"]))


def question_four(extent: pd.DataFrame, world: gpd.GeoDataFrame) -> None:
    """
    Takes in a DataFrame (pd.DataFrame) of mangrove extent and a
    GeoDataFrame (gpd.GeoDataFrame) of countries. Answers research
    question 4 by testing whether percent changes from 2000 to 2020 are
    clustered in space, prints the results, saves figures 10 and 11, and
    returns None.
    """
    print("===== Research Question 4 =====")
    changes = data_processing.change_between(extent, 2000, 2020)
    changes = changes.dropna(subset=["percent_change"])
    mapped = data_processing.join_to_map(world, changes)
    mapped = mapped.reset_index(drop=True)
    print("Countries with boundaries used:", len(mapped))

    weights = spatial_analysis.make_weights(mapped)
    moran = spatial_analysis.global_moran(mapped["percent_change"], weights)
    print("Global Moran's I:", round(moran["I"], 3), " expected:",
          round(moran["expected_I"], 3), " p-value:", moran["p_value"])

    # Check with only losses (0 or 1: did the country lose mangroves?)
    mapped["lost"] = (mapped["percent_change"] < 0).astype(int)
    loss_moran = spatial_analysis.global_moran(mapped["lost"], weights)
    print("Moran's I for loss (yes/no):", round(loss_moran["I"], 3),
          " p-value:", loss_moran["p_value"])
    print("Countries that lost mangroves 2000-2020:", mapped["lost"].sum(),
          "of", len(mapped))

    # Repeat with a different number of neighbors to check the result
    for k in [3, 6, 8]:
        other = spatial_analysis.make_weights(mapped, k)
        check = spatial_analysis.global_moran(mapped["percent_change"],
                                              other)
        print("  k =", k, " Moran's I:", round(check["I"], 3),
              " p-value:", check["p_value"])

    mapped["cluster"] = spatial_analysis.local_clusters(
        mapped["percent_change"], weights)
    print("Local clusters:")
    print(mapped["cluster"].value_counts().to_string())
    for label in ["High-High", "Low-Low", "High-Low", "Low-High"]:
        names = list(mapped[mapped["cluster"] == label]["cnty_name"])
        print("  ", label, ":", names)
    mapped.drop(columns="geometry").to_csv(
        os.path.join(RESULTS, "percent_change_2000_2020.csv"), index=False)

    plots.classed_map(
        world, mapped, "percent_change",
        [-1e9, -10, -2, 0, 2, 10, 1e9],
        ["Loss over 10%", "Loss 2-10%", "Loss under 2%", "Gain under 2%",
         "Gain 2-10%", "Gain over 10%"],
        "Percent change in mangrove extent by country, 2000-2020",
        "Percent change 2000-2020", "fig10_percent_change_map.png")
    plots.cluster_map(world, mapped, "fig11_cluster_map.png")


def main() -> None:
    """
    Takes in no parameters. Loads and prepares the data, runs the
    analysis for all four research questions, and returns None.
    """
    os.makedirs(RESULTS, exist_ok=True)
    extent = data_processing.load_extent(EXTENT_FILE)
    world = data_processing.load_boundaries(BOUNDARY_FILE)
    world = world[world["continent"] != "Antarctica"]
    extent = data_processing.add_region(extent, world)
    long_data = data_processing.to_long_format(extent)

    # Save the fixed versions of the EDA tables (with country names kept)
    data_processing.annual_changes(extent).to_csv(
        os.path.join(RESULTS, "annual_changes.csv"), index=False)

    question_one(extent, long_data, world)
    table, best = question_two(extent)
    question_three(extent, table, best, world)
    question_four(extent, world)


if __name__ == "__main__":
    main()
