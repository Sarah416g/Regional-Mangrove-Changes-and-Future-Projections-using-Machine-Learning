"""
Name: Sarah Coulibaly
Course: CSE 163
Section: AA

This module has the spatial statistics for research question 4. It
uses PySAL (the libpysal and esda packages) to test whether countries
with similar percent changes in mangrove extent are located near each
other.
"""

import numpy as np
import pandas as pd
import geopandas as gpd
from libpysal.weights import KNN, W
from esda.moran import Moran, Moran_Local


# Number of nearest neighbors each country is compared to
NEIGHBORS = 4

# Significance level for the local cluster test
P_LIMIT = 0.05


def make_weights(gdf: gpd.GeoDataFrame, k: int = NEIGHBORS) -> W:
    """
    Takes in a GeoDataFrame (gpd.GeoDataFrame) of countries and a number
    of neighbors (int). Returns PySAL spatial weights (W) where each
    country's neighbors are the k countries with the closest center
    points. Nearest neighbors are used instead of shared borders because
    many mangrove countries are islands with no land borders at all. The
    weights are row-standardized, so each country's neighbor weights add
    up to 1.
    """
    # Project to an equal-area projection so distances between the
    # center points make sense, then find the centers
    centers = gdf.to_crs("ESRI:54034").copy()
    centers["geometry"] = centers.geometry.centroid
    # silence_warnings hides a note that the Americas and the rest of the
    # world form two separate neighbor groups, which is expected here
    weights = KNN.from_dataframe(centers, k=k, silence_warnings=True)
    weights.transform = "r"
    return weights


def global_moran(values: pd.Series, weights: W) -> dict[str, float]:
    """
    Takes in a Series (pd.Series) of values and spatial weights (W).
    Runs a global Moran's I test with 999 random permutations and
    returns a dictionary (dict[str, float]) with Moran's I, the value
    expected if there were no pattern, and the pseudo p-value. A
    positive I with a small p-value means similar values are clustered.
    """
    # A fixed seed makes the random permutations the same every run
    np.random.seed(163)
    result = Moran(values, weights, permutations=999)
    return {"I": result.I, "expected_I": result.EI, "p_value": result.p_sim}


def local_clusters(values: pd.Series, weights: W) -> list[str]:
    """
    Takes in a Series (pd.Series) of values and spatial weights (W) and
    runs a Local Moran's I (LISA) test for every country. Returns a list
    (list[str]) with one label per country: "High-High" (high value,
    neighbors also high), "Low-Low" (low value, neighbors also low),
    "High-Low" or "Low-High" (the country is unlike its neighbors), or
    "Not significant" when the p-value is above P_LIMIT.
    """
    result = Moran_Local(values, weights, permutations=999, seed=163)
    names = {1: "High-High", 2: "Low-High", 3: "Low-Low", 4: "High-Low"}
    labels = []
    for i in range(len(values)):
        if result.p_sim[i] < P_LIMIT:
            labels.append(names[result.q[i]])
        else:
            labels.append("Not significant")
    return labels
