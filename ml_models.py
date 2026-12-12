"""
Name: Sarah Coulibaly
Course: CSE 163
Section: AA

This module has the machine learning part of the project (research
questions 2 and 3). It builds a table of features from past mangrove
changes, trains and compares several scikit-learn models, and uses the
best model to project mangrove area into the future.

The models predict next year's percent change in a country's mangrove
area. A percent change is used instead of the area itself because
countries have very different amounts of mangroves (from 1 hectare to
over 3 million), and a percent puts them all on the same scale.
"""

import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

import data_processing


# Any of the three kinds of model compared in this project
Model = LinearRegression | DecisionTreeRegressor | RandomForestRegressor


# Countries with less than this many hectares in a year are left out of
# the model, because tiny areas make the percent changes jump around
# (for example, going from 1 to 2 hectares is a 100% increase).
MIN_AREA = 1000

# The regions used as one-hot features
REGIONS = ["Africa", "Asia", "North America", "Oceania", "South America"]

# The feature columns given to every model
FEATURES = ["last_change", "avg_change_5"] + REGIONS


def percent(new: float, old: float) -> float:
    """
    Takes in a new value and an old value (float) and returns the
    percent change (float) from the old value to the new value. Returns
    0 if the old value is 0.
    """
    if old == 0:
        return 0.0
    return (new - old) / old * 100


def make_features(area_by_year: dict[int, float], year: int,
                  region: str) -> dict[str, float]:
    """
    Takes in a dictionary (dict[int, float]) from year to area for one
    country, a year (int), and the country's region (str). Returns a
    dictionary (dict[str, float]) of the features used to predict the
    change from that year to the next year: "last_change" is the percent
    change over the last year, "avg_change_5" is the average yearly
    percent change over the last five years, and there is one 0/1 value
    for each region.
    """
    last_change = percent(area_by_year[year], area_by_year[year - 1])

    total = 0
    for back in range(5):
        total = total + percent(area_by_year[year - back],
                                area_by_year[year - back - 1])
    avg_change_5 = total / 5

    features = {"last_change": last_change, "avg_change_5": avg_change_5}
    for name in REGIONS:
        if name == region:
            features[name] = 1
        else:
            features[name] = 0
    return features


def build_table(extent: pd.DataFrame) -> pd.DataFrame:
    """
    Takes in a DataFrame (pd.DataFrame) of mangrove extent with a region
    column. Returns the machine learning DataFrame (pd.DataFrame), where
    each row is one country in one year and has the features, the area
    that year ("area"), the target year ("target_year"), next year's
    area ("next_area"), and the target ("next_change"), which is the
    percent change to next year.
    """
    # A loop is used here (instead of a single pandas operation) because
    # each feature looks back over several earlier years of one country,
    # and project_future below has to build its years one at a time
    rows = []
    for i, country in extent.iterrows():
        area_by_year = {}
        for column in data_processing.year_columns():
            area_by_year[int(column)] = country[column]

        # Start in 1990 so there are five earlier years for the features
        for year in range(1990, data_processing.LAST_YEAR):
            if area_by_year[year] >= MIN_AREA:
                row = make_features(area_by_year, year, country["region"])
                row["iso"] = country["iso"]
                row["area"] = area_by_year[year]
                row["target_year"] = year + 1
                row["next_area"] = area_by_year[year + 1]
                row["next_change"] = percent(area_by_year[year + 1],
                                             area_by_year[year])
                rows.append(row)
    return pd.DataFrame(rows)


def split_by_year(table: pd.DataFrame, first_year: int,
                  last_year: int) -> pd.DataFrame:
    """
    Takes in the machine learning DataFrame (pd.DataFrame) and two years
    (int). Returns a DataFrame (pd.DataFrame) of only the rows whose
    target year is between the two years, including both of them.
    """
    mask = (table["target_year"] >= first_year) & \
        (table["target_year"] <= last_year)
    return table[mask]


def model_options() -> list[tuple[str, Model]]:
    """
    Takes in no parameters and returns a list (list[tuple[str, Model]])
    of (name, model) pairs for every model type and hyperparameter
    setting that is compared.
    """
    options = []
    options.append(("Linear Regression", LinearRegression()))
    for depth in [2, 4, 8]:
        options.append(("Decision Tree (max_depth=" + str(depth) + ")",
                        DecisionTreeRegressor(max_depth=depth,
                                              random_state=163)))
    for trees in [50, 200]:
        for depth in [4, 8]:
            name = "Random Forest (" + str(trees) + " trees, max_depth=" + \
                str(depth) + ")"
            options.append((name, RandomForestRegressor(
                n_estimators=trees, max_depth=depth, random_state=163)))
    return options


def area_error(rows: pd.DataFrame,
               predicted_changes: pd.Series | np.ndarray) -> float:
    """
    Takes in rows of the machine learning DataFrame (pd.DataFrame) and
    the predicted percent changes (pd.Series or np.ndarray) for those
    rows. Turns each predicted percent change into a predicted area for
    next year and returns the mean absolute error (float) in hectares.
    """
    predicted_areas = rows["area"] * (1 + predicted_changes / 100)
    return mean_absolute_error(rows["next_area"], predicted_areas)


def compare_models(table: pd.DataFrame, train_end: int, test_start: int,
                   test_end: int) -> pd.DataFrame:
    """
    Takes in the machine learning DataFrame (pd.DataFrame) and three
    years (int). Trains every model from model_options on rows with a
    target year up to train_end and tests it on rows from test_start to
    test_end. Also scores a baseline that always predicts 0% change (the
    area stays the same). Returns a DataFrame (pd.DataFrame) with one
    row per model and the columns model, mae_percent (mean absolute
    error of the percent change) and mae_hectares (mean absolute error
    of next year's area).
    """
    train = split_by_year(table, 1991, train_end)
    test = split_by_year(table, test_start, test_end)

    results = []
    zeros = test["next_change"] * 0
    results.append({"model": "Baseline (no change)",
                    "mae_percent": mean_absolute_error(test["next_change"],
                                                       zeros),
                    "mae_hectares": area_error(test, zeros)})

    for name, model in model_options():
        model.fit(train[FEATURES], train["next_change"])
        predictions = model.predict(test[FEATURES])
        results.append({"model": name,
                        "mae_percent": mean_absolute_error(
                            test["next_change"], predictions),
                        "mae_hectares": area_error(test, predictions)})
    return pd.DataFrame(results)


def pick_best(results: pd.DataFrame) -> str:
    """
    Takes in a results DataFrame (pd.DataFrame) from compare_models and
    returns the name (str) of the machine learning model with the lowest
    percent error. The baseline is not counted.
    """
    models_only = results[results["model"] != "Baseline (no change)"]
    best_row = models_only.sort_values("mae_percent").iloc[0]
    return best_row["model"]


def get_model(name: str) -> Model | None:
    """
    Takes in a model name (str) and returns a new, untrained model
    (Model) from model_options with that name, or None if there is no
    model with that name.
    """
    for option_name, model in model_options():
        if option_name == name:
            return model
    return None


def test_predictions(table: pd.DataFrame, model_name: str, train_end: int,
                     test_start: int, test_end: int) -> pd.DataFrame:
    """
    Takes in the machine learning DataFrame (pd.DataFrame), a model name
    (str) and three years (int). Trains the named model on rows up to
    train_end and returns the test rows (pd.DataFrame) from test_start
    to test_end with two new columns, "predicted_change" and
    "predicted_area".
    """
    train = split_by_year(table, 1991, train_end)
    test = split_by_year(table, test_start, test_end).copy()
    model = get_model(model_name)
    model.fit(train[FEATURES], train["next_change"])
    test["predicted_change"] = model.predict(test[FEATURES])
    test["predicted_area"] = test["area"] * \
        (1 + test["predicted_change"] / 100)
    return test


def project_future(extent: pd.DataFrame, table: pd.DataFrame,
                   model_name: str, future_year: int) -> pd.DataFrame:
    """
    Takes in a DataFrame (pd.DataFrame) of mangrove extent, the machine
    learning DataFrame (pd.DataFrame), a model name (str) and a future
    year (int). Trains the named model on all rows, then projects every
    country's area one year at a time from 2026 to future_year, using
    each predicted year to make the features for the next year.
    Countries smaller than MIN_AREA are kept at their 2025 area, since
    the model was not trained on them. Returns a DataFrame
    (pd.DataFrame) with the ISO code, name, region, 2025 area, projected
    area, projected change in hectares and projected percent change.
    """
    model = get_model(model_name)
    model.fit(table[FEATURES], table["next_change"])

    rows = []
    for i, country in extent.iterrows():
        area_by_year = {}
        for column in data_processing.year_columns():
            area_by_year[int(column)] = country[column]

        for year in range(data_processing.LAST_YEAR, future_year):
            if area_by_year[data_processing.LAST_YEAR] >= MIN_AREA:
                features = make_features(area_by_year, year,
                                         country["region"])
                one_row = pd.DataFrame([features])[FEATURES]
                change = model.predict(one_row)[0]
                area_by_year[year + 1] = area_by_year[year] * \
                    (1 + change / 100)
            else:
                area_by_year[year + 1] = area_by_year[year]

        start = area_by_year[data_processing.LAST_YEAR]
        end = area_by_year[future_year]
        rows.append({"iso": country["iso"],
                     "cnty_name": country["cnty_name"],
                     "region": country["region"],
                     "area_2025": start,
                     "projected_area": end,
                     "projected_change": end - start,
                     "projected_percent": percent(end, start)})
    return pd.DataFrame(rows)
