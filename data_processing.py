"""
Name: Sarah Coulibaly
Course: CSE 163
Section: AA

This module loads and cleans the Global Mangrove Watch (GMW) country data
and the Natural Earth country boundaries. It also has helper functions
that calculate changes in mangrove extent. The other modules in this
project import these functions.
"""

import pandas as pd
import geopandas as gpd


# The first and last years in the GMW country data
FIRST_YEAR = 1985
LAST_YEAR = 2025

# Some places in the GMW data do not have their own shape in the Natural
# Earth low resolution boundaries (small islands and territories, and
# French Guiana, which that file merges into France), so their continent
# is not known from the boundary file. This dictionary gives each of them
# a region by hand.
EXTRA_REGIONS = {
    "ABW": "North America", "AIA": "North America", "ATG": "North America",
    "BES_B": "North America", "BLM": "North America", "BMU": "North America",
    "BRB": "North America", "CUW": "North America", "CYM": "North America",
    "DMA": "North America", "GLP": "North America", "GRD": "North America",
    "KNA": "North America", "LCA": "North America", "MAF": "North America",
    "MTQ": "North America", "SXM": "North America", "TCA": "North America",
    "VCT": "North America", "VGB": "North America", "VIR": "North America",
    "ASM": "Oceania", "CCK": "Oceania", "COK": "Oceania", "FSM": "Oceania",
    "GUM": "Oceania", "KIR": "Oceania", "MHL": "Oceania", "MNP": "Oceania",
    "NRU": "Oceania", "PLW": "Oceania", "PYF": "Oceania", "TON": "Oceania",
    "TUV": "Oceania", "WLF": "Oceania", "WSM": "Oceania",
    "ATF_EI": "Africa", "ATF_GI": "Africa", "COM": "Africa",
    "MUS": "Africa", "MUS_CA": "Africa", "MYT": "Africa", "STP": "Africa",
    "SYC": "Africa",
    "BHR": "Asia", "MDV": "Asia", "SGP": "Asia",
    "GUF": "South America"
}


def year_columns() -> list[str]:
    """
    Takes in no parameters and returns a list (list[str]) of the year
    column names from 1985 to 2025 in order.
    """
    years = []
    for year in range(FIRST_YEAR, LAST_YEAR + 1):
        years.append(str(year))
    return years


def clean_data(data: pd.DataFrame) -> pd.DataFrame:
    """
    Takes in a DataFrame (pd.DataFrame) containing the raw GMW country
    data. Removes rows without an ISO code or country name (blank rows
    and the summary rows at the bottom, such as "Total (Ha)"), removes
    the commas in numbers like "26,457", and converts every year column
    to numbers. Returns the cleaned DataFrame (pd.DataFrame) with a
    reset index. This is the same cleaning step used in the EDA script.
    """
    countries = data.dropna(subset=["iso", "cnty_name"]).copy()
    years = year_columns()
    countries[years] = countries[years].astype(str).apply(
        lambda column: column.str.replace(",", ""))
    countries[years] = countries[years].apply(pd.to_numeric,
                                              errors="coerce")
    return countries.reset_index(drop=True)


def load_extent(file_name: str) -> pd.DataFrame:
    """
    Takes in a file path (str) to the raw GMW country CSV. Reads the
    file, cleans it with clean_data, and returns a DataFrame
    (pd.DataFrame) where each row is a country and each year column is
    the mangrove extent in hectares.
    """
    return clean_data(pd.read_csv(file_name))


def load_global_total(file_name: str) -> pd.Series:
    """
    Takes in a file path (str) to the raw GMW country CSV. Finds the
    "Total (Ha)" row that GMW includes at the bottom of the sheet and
    returns it as a Series (pd.Series) of numbers indexed by year. It is
    used to check the totals calculated in this project.
    """
    data = pd.read_csv(file_name)
    total = data[data["cnty_name"] == "Total (Ha)"].iloc[0]
    values = total[year_columns()].astype(str).str.replace(",", "")
    return pd.to_numeric(values)


def load_boundaries(file_name: str) -> gpd.GeoDataFrame:
    """
    Takes in a file path (str) to the Natural Earth shapefile and
    returns a GeoDataFrame (gpd.GeoDataFrame) with only the country
    name, ISO code, continent and geometry columns.
    """
    countries = gpd.read_file(file_name)
    countries = countries[["name", "iso_a3", "continent", "geometry"]]
    return countries


def add_region(extent: pd.DataFrame,
               countries: gpd.GeoDataFrame) -> pd.DataFrame:
    """
    Takes in a DataFrame (pd.DataFrame) of cleaned mangrove extent and a
    GeoDataFrame (gpd.GeoDataFrame) of country boundaries. Looks up each
    country's continent from the boundaries, or from EXTRA_REGIONS if
    the country has no shape, and returns a copy of the extent DataFrame
    (pd.DataFrame) with a new "region" column.
    """
    continent_lookup = dict(zip(countries["iso_a3"],
                                countries["continent"]))
    result = extent.copy()
    # Look up the continent first, then fill any gaps from EXTRA_REGIONS
    result["region"] = result["iso"].map(continent_lookup)
    result["region"] = result["region"].fillna(
        result["iso"].map(EXTRA_REGIONS))
    result["region"] = result["region"].fillna("Unknown")
    return result


def to_long_format(extent: pd.DataFrame) -> pd.DataFrame:
    """
    Takes in a DataFrame (pd.DataFrame) of mangrove extent with one
    column per year and returns a long DataFrame (pd.DataFrame) with the
    columns iso, cnty_name, region, year and area, where each row is one
    country in one year.
    """
    long_data = extent.melt(id_vars=["iso", "cnty_name", "region"],
                            value_vars=year_columns(),
                            var_name="year", value_name="area")
    long_data["year"] = long_data["year"].astype(int)
    return long_data


def global_totals(long_data: pd.DataFrame) -> pd.Series:
    """
    Takes in a long DataFrame (pd.DataFrame) of mangrove extent and
    returns a Series (pd.Series) of the total global mangrove area in
    hectares for each year.
    """
    return long_data.groupby("year")["area"].sum()


def region_totals(long_data: pd.DataFrame) -> pd.DataFrame:
    """
    Takes in a long DataFrame (pd.DataFrame) of mangrove extent and
    returns a DataFrame (pd.DataFrame) where each row is a year, each
    column is a region, and each value is that region's total mangrove
    area in hectares.
    """
    totals = long_data.groupby(["year", "region"])["area"].sum()
    return totals.unstack()


def annual_changes(extent: pd.DataFrame) -> pd.DataFrame:
    """
    Takes in a DataFrame (pd.DataFrame) of mangrove extent and
    calculates the change in area from the previous year for every
    country and year after 1985. Returns a DataFrame (pd.DataFrame) of
    annual changes in hectares that keeps the ISO code, country name and
    region, so each row can still be identified.
    """
    years = year_columns()
    result = extent[["iso", "cnty_name", "region"]].copy()
    for i in range(1, len(years)):
        this_year = years[i]
        last_year = years[i - 1]
        result[this_year] = extent[this_year] - extent[last_year]
    return result


def gains_and_losses(extent: pd.DataFrame) -> pd.DataFrame:
    """
    Takes in a DataFrame (pd.DataFrame) of mangrove extent. Adds up all
    country-level increases (gains) and all country-level decreases
    (losses, as negative numbers) for each year from 1986 to 2025.
    Returns a DataFrame (pd.DataFrame) with the columns year, gains,
    losses and net.
    """
    changes = annual_changes(extent)[year_columns()[1:]]
    # clip(lower=0) keeps only increases, clip(upper=0) only decreases
    result = pd.DataFrame()
    result["year"] = changes.columns.astype(int)
    result["gains"] = changes.clip(lower=0).sum().values
    result["losses"] = changes.clip(upper=0).sum().values
    result["net"] = result["gains"] + result["losses"]
    return result


def change_between(extent: pd.DataFrame, start_year: int,
                   end_year: int) -> pd.DataFrame:
    """
    Takes in a DataFrame (pd.DataFrame) of mangrove extent and two years
    (int). Returns a DataFrame (pd.DataFrame) with each country's ISO
    code, name, region, area in both years, net change in hectares and
    percent change. The percent change is NaN when the starting area is
    0, since dividing by zero is not possible.
    """
    start = str(start_year)
    end = str(end_year)
    result = extent[["iso", "cnty_name", "region"]].copy()
    result["start_area"] = extent[start]
    result["end_area"] = extent[end]
    result["net_change"] = extent[end] - extent[start]
    # Replace a starting area of 0 with NaN so the division gives NaN
    start_area = result["start_area"].replace(0, float("nan"))
    result["percent_change"] = result["net_change"] / start_area * 100
    return result


def join_to_map(countries: gpd.GeoDataFrame,
                table: pd.DataFrame) -> gpd.GeoDataFrame:
    """
    Takes in a GeoDataFrame (gpd.GeoDataFrame) of country boundaries and
    a DataFrame (pd.DataFrame) with an "iso" column. Joins them on the
    three-letter country code and returns a GeoDataFrame
    (gpd.GeoDataFrame) of only the countries found in both.
    """
    merged = countries.merge(table, left_on="iso_a3", right_on="iso",
                             how="inner")
    return merged
