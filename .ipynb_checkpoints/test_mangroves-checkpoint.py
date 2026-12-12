"""
Name: Sarah Coulibaly
Course: CSE 163
Section: AA

Tests for the project code. Most tests use a tiny made-up file,
test_data/small_extent.csv, where the right answers are easy to work
out by hand:
  - 'Steady Land' (AAA) always has 100 hectares
  - 'Growing Land' (BBB) starts at 1000 hectares in 1985 and gains
    exactly 10 hectares every year (1400 hectares in 2025)
  - 'Aruba' (ABW) always has 0 hectares and has no boundary shape,
    so its region has to come from EXTRA_REGIONS
The last test also checks the real data file.

Run with:  python test_mangroves.py
"""

import math
import pandas as pd
import geopandas as gpd
from shapely.geometry import box

import data_processing
import ml_models
import spatial_analysis


SMALL_FILE = "test_data/small_extent.csv"
REAL_FILE = "data/Mangrove_Extent.csv"


def close(a: float, b: float) -> bool:
    """
    Takes in two numbers (float) and returns True (bool) if they are
    equal up to a tiny rounding error, or False (bool) otherwise.
    """
    return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-9)


def fake_boundaries() -> gpd.GeoDataFrame:
    """
    Takes in no parameters and returns a small GeoDataFrame
    (gpd.GeoDataFrame) with square shapes for the two made-up countries,
    so the tests do not depend on the real shapefile.
    """
    data = {"name": ["Steady Land", "Growing Land"],
            "iso_a3": ["AAA", "BBB"],
            "continent": ["Africa", "Asia"],
            "geometry": [box(0, 0, 1, 1), box(2, 0, 3, 1)]}
    return gpd.GeoDataFrame(data, crs="EPSG:4326")


def load_small() -> pd.DataFrame:
    """
    Takes in no parameters, loads the small test file, adds regions to
    it, and returns it as a DataFrame (pd.DataFrame).
    """
    extent = data_processing.load_extent(SMALL_FILE)
    return data_processing.add_region(extent, fake_boundaries())


def test_clean_data() -> None:
    """
    Takes in no parameters and tests whether clean_data removes summary
    and blank rows and turns numbers with commas into real numbers.
    Checks the expected results with assert statements and returns None.
    A failed assertion raises an AssertionError.
    """
    raw = pd.DataFrame({"iso": ["AAA", None, None],
                        "cnty_name": ["Steady Land", "Total (Ha)", None]})
    for year in data_processing.year_columns():
        raw[year] = ["1,234", "1,234", None]
    cleaned = data_processing.clean_data(raw)
    assert len(cleaned) == 1
    assert cleaned.loc[0, "1985"] == 1234
    assert cleaned.loc[0, "2025"] == 1234


def test_year_columns() -> None:
    """
    Takes in no parameters and tests whether the year columns run from
    1985 to 2025. Checks the expected results with assert statements and
    returns None. A failed assertion raises an AssertionError.
    """
    years = data_processing.year_columns()
    assert len(years) == 41
    assert years[0] == "1985"
    assert years[-1] == "2025"


def test_add_region() -> None:
    """
    Takes in no parameters and tests regions that come from the boundary
    file and from EXTRA_REGIONS. Checks the expected results with assert
    statements and returns None. A failed assertion raises an
    AssertionError.
    """
    extent = load_small()
    regions = list(extent["region"])
    # AAA and BBB come from the boundary file, ABW from EXTRA_REGIONS
    assert regions == ["Africa", "Asia", "North America"]


def test_to_long_format() -> None:
    """
    Takes in no parameters and tests the long table and the global and
    regional totals made from it. Checks the expected results with
    assert statements and returns None. A failed assertion raises an
    AssertionError.
    """
    extent = load_small()
    long_data = data_processing.to_long_format(extent)
    # 3 countries times 41 years
    assert len(long_data) == 123
    totals = data_processing.global_totals(long_data)
    assert totals[1985] == 100 + 1000 + 0
    assert totals[2025] == 100 + 1400 + 0
    regions = data_processing.region_totals(long_data)
    assert regions.loc[2000, "Asia"] == 1150


def test_annual_changes() -> None:
    """
    Takes in no parameters and tests the yearly changes and whether the
    country names are kept. Checks the expected results with assert
    statements and returns None. A failed assertion raises an
    AssertionError.
    """
    extent = load_small()
    changes = data_processing.annual_changes(extent)
    # The names are kept (this was missing in the first EDA files)
    assert list(changes["cnty_name"]) == ["Steady Land", "Growing Land",
                                          "Aruba"]
    assert list(changes["1986"]) == [0, 10, 0]
    assert "1985" not in changes.columns


def test_gains_and_losses() -> None:
    """
    Takes in no parameters and tests whether yearly gains, losses and
    net change are added up correctly. Checks the expected results with
    assert statements and returns None. A failed assertion raises an
    AssertionError.
    """
    extent = load_small()
    yearly = data_processing.gains_and_losses(extent)
    assert len(yearly) == 40
    assert list(yearly["gains"].unique()) == [10]
    assert list(yearly["losses"].unique()) == [0]
    assert list(yearly["net"].unique()) == [10]


def test_change_between() -> None:
    """
    Takes in no parameters and tests net and percent change, including a
    country that starts at 0 hectares. Checks the expected results with
    assert statements and returns None. A failed assertion raises an
    AssertionError.
    """
    extent = load_small()
    changes = data_processing.change_between(extent, 1985, 2025)
    assert list(changes["net_change"]) == [0, 400, 0]
    assert close(changes["percent_change"].iloc[0], 0)
    assert close(changes["percent_change"].iloc[1], 40)
    # A country starting with 0 hectares gets NaN, not a crash
    assert math.isnan(changes["percent_change"].iloc[2])


def test_join_to_map() -> None:
    """
    Takes in no parameters and tests whether only countries with a shape
    are kept when joining to the map. Checks the expected results with
    assert statements and returns None. A failed assertion raises an
    AssertionError.
    """
    extent = load_small()
    changes = data_processing.change_between(extent, 1985, 2025)
    mapped = data_processing.join_to_map(fake_boundaries(), changes)
    # Aruba has no shape, so only two countries are left
    assert len(mapped) == 2
    assert set(mapped["iso"]) == {"AAA", "BBB"}


def test_percent() -> None:
    """
    Takes in no parameters and tests the percent function, including
    dividing by 0. Checks the expected results with assert statements
    and returns None. A failed assertion raises an AssertionError.
    """
    assert close(ml_models.percent(110, 100), 10)
    assert close(ml_models.percent(50, 100), -50)
    assert ml_models.percent(5, 0) == 0


def test_make_features() -> None:
    """
    Takes in no parameters and tests the feature values against numbers
    worked out by hand. Checks the expected results with assert
    statements and returns None. A failed assertion raises an
    AssertionError.
    """
    area_by_year = {}
    for year in range(1985, 2026):
        area_by_year[year] = 1000 + 10 * (year - 1985)
    features = ml_models.make_features(area_by_year, 1990, "Asia")
    # From 1989 (1040) to 1990 (1050)
    assert close(features["last_change"], 10 / 1040 * 100)
    expected = (10 / 1040 + 10 / 1030 + 10 / 1020 + 10 / 1010 +
                10 / 1000) * 100 / 5
    assert close(features["avg_change_5"], expected)
    assert features["Asia"] == 1
    assert features["Africa"] == 0


def test_build_table() -> None:
    """
    Takes in no parameters and tests the size filter, number of rows and
    target values of the machine learning table. Checks the expected
    results with assert statements and returns None. A failed assertion
    raises an AssertionError.
    """
    extent = load_small()
    table = ml_models.build_table(extent)
    # Only Growing Land has at least MIN_AREA hectares, and it gives
    # one row for each year from 1990 to 2024
    assert len(table) == 35
    assert set(table["iso"]) == {"BBB"}
    assert table["target_year"].min() == 1991
    assert table["target_year"].max() == 2025
    first = table.iloc[0]
    assert close(first["next_change"], 10 / 1050 * 100)


def test_split_by_year() -> None:
    """
    Takes in no parameters and tests whether splitting by target year
    keeps the right rows. Checks the expected results with assert
    statements and returns None. A failed assertion raises an
    AssertionError.
    """
    extent = load_small()
    table = ml_models.build_table(extent)
    part = ml_models.split_by_year(table, 2019, 2025)
    assert len(part) == 7


def test_compare_models() -> None:
    """
    Takes in no parameters and tests the model comparison table and
    whether Linear Regression beats the baseline on straight-line data.
    Checks the expected results with assert statements and returns None.
    A failed assertion raises an AssertionError.
    """
    extent = load_small()
    table = ml_models.build_table(extent)
    results = ml_models.compare_models(table, 2014, 2015, 2018)
    # One baseline plus eight model settings
    assert len(results) == 9
    assert results["model"].iloc[0] == "Baseline (no change)"
    # The data follows a perfect straight-line pattern, so linear
    # regression should beat the "no change" baseline
    linear = results[results["model"] == "Linear Regression"]
    baseline = results[results["model"] == "Baseline (no change)"]
    assert linear["mae_percent"].iloc[0] < baseline["mae_percent"].iloc[0]


def test_project_future() -> None:
    """
    Takes in no parameters and tests whether projections keep small
    places the same and continue steady growth. Checks the expected
    results with assert statements and returns None. A failed assertion
    raises an AssertionError.
    """
    extent = load_small()
    table = ml_models.build_table(extent)
    future = ml_models.project_future(extent, table, "Linear Regression",
                                      2030)
    assert len(future) == 3
    # Small countries stay the same
    steady = future[future["iso"] == "AAA"].iloc[0]
    assert steady["projected_change"] == 0
    # Growing Land should keep growing by close to 10 hectares a year
    growing = future[future["iso"] == "BBB"].iloc[0]
    assert abs(growing["projected_change"] - 50) < 5


def test_global_moran() -> None:
    """
    Takes in no parameters and tests whether Moran's I is positive when
    similar values are next to each other. Checks the expected results
    with assert statements and returns None. A failed assertion raises
    an AssertionError.
    """
    # Six squares in a row: three low values next to three high values
    shapes = []
    for i in range(6):
        shapes.append(box(i, 0, i + 1, 1))
    gdf = gpd.GeoDataFrame({"value": [1, 1, 1, 10, 10, 10]},
                           geometry=shapes, crs="EPSG:4326")
    weights = spatial_analysis.make_weights(gdf, k=2)
    result = spatial_analysis.global_moran(gdf["value"], weights)
    assert result["I"] > 0.3


def test_load_extent() -> None:
    """
    Takes in no parameters and tests basic facts about the real GMW data
    file, including whether the country totals match GMW's own total
    row. Checks the expected results with assert statements and returns
    None. A failed assertion raises an AssertionError.
    """
    extent = data_processing.load_extent(REAL_FILE)
    assert len(extent) == 129
    assert len(extent["iso"].unique()) == 129
    for column in data_processing.year_columns():
        assert extent[column].min() >= 0
    # Indonesia's 1985 value checked by hand against the CSV
    indonesia = extent[extent["iso"] == "IDN"].iloc[0]
    assert indonesia["1985"] == 3350916
    # Our sum of all countries should match GMW's own 'Total (Ha)' row.
    # Each country value is rounded to the nearest hectare, so the sum can
    # be off by at most half a hectare per country (129 * 0.5 = 64.5)
    total = data_processing.load_global_total(REAL_FILE)
    for year in data_processing.year_columns():
        assert abs(extent[year].sum() - total[year]) <= 64.5


def main() -> None:
    """
    Takes in no parameters and runs all 16 testing functions. Prints a
    success message if all assertions pass and returns None. A failed
    assertion stops the program.
    """
    test_clean_data()
    test_year_columns()
    test_add_region()
    test_to_long_format()
    test_annual_changes()
    test_gains_and_losses()
    test_change_between()
    test_join_to_map()
    test_percent()
    test_make_features()
    test_build_table()
    test_split_by_year()
    test_compare_models()
    test_project_future()
    test_global_moran()
    test_load_extent()
    print("All tests passed!")


if __name__ == "__main__":
    main()
