# Regional Mangrove Change and Future Projections Using Machine Learning

CSE 163 Final Project: Sarah G Coulibaly

This project studies how mangrove extent has changed in every mangrove-holding
country from 1985 to 2025. It uses machine learning to predict future change
and spatial statistics (PySAL) to test whether changes cluster geographically.
The full write-up is in the report PDF.

## 1. Setup and installation

The code was developed and tested with **Python 3.13**, using the library
versions listed in `requirements.txt`. Using the same versions is the safest
way to get identical results.

Install the required libraries from the root of this repository:

```
pip install -r requirements.txt
```

If you use conda, you can make an environment first:

```
conda create -n mangroves python=3.13
conda activate mangroves
pip install -r requirements.txt
```

## 2. Data

All data files are already included in the `data/` folder, so **you do not
need to download anything** to run the project.

| File | What it is | Original source |
|------|------------|-----------------|
| `data/Mangrove_Extent.csv` | **The main data.** Global Mangrove Watch (GMW) v4.1.12 country statistics: mangrove extent (hectares) for 129 countries and territories, every year 1985-2025, exported to CSV from the GMW country statistics sheet (`gmw_v4_timeseries_4112_gmw_country_stats_corr_area_formatted.xlsx`). It is raw: numbers have commas and there are blank and total rows at the bottom. The code cleans it (`clean_data` in `data_processing.py`). | https://zenodo.org/records/21346457 |
| `data/Mangrove_Extent_Lower95.csv`, `data/Mangrove_Extent_Upper95.csv` | The lower and upper 95% confidence bounds from the same GMW sheet. They are used in the EDA notebook but not in the final analysis. | https://zenodo.org/records/21346457 |
| `data/naturalearth_lowres/` | Natural Earth 1:110m country boundaries (shapefile). This copy is the one that came bundled with geopandas 0.14 (`geopandas/datasets/naturalearth_lowres`). | https://www.naturalearthdata.com/downloads/ |

To get the boundary file yourself, run `pip download geopandas==0.14.4 --no-deps`,
unzip the `.whl` file, and copy the files in `geopandas/datasets/naturalearth_lowres/`.

## 3. Files

| File | Description |
|------|-------------|
| `analysis.py` | **The main program. Run this one.** It answers all four research questions, prints the key numbers, and saves every figure and table to `results/`. |
| `data_processing.py` | Loads the GMW and Natural Earth data, gives each country a region, and calculates totals, yearly gains/losses, and change between any two years. |
| `ml_models.py` | Builds the machine learning table, trains and compares Linear Regression, Decision Tree and Random Forest models with different hyperparameters, and projects mangrove area to 2030. |
| `plots.py` | Draws all 11 figures (matplotlib's ggplot style): bar, heatmap, area, lollipop, dot and dumbbell charts, and geopandas maps. `analysis.py` calls it. |
| `spatial_analysis.py` | PySAL code: k-nearest-neighbor spatial weights, global Moran's I, and Local Moran's I (LISA) clusters. |
| `test_mangroves.py` | Tests for all the modules above. |
| `eda/mangrove_analysis.py` | The exploratory data analysis (EDA) script from Project Part 2. It cleans the raw data and saves summary tables and six graphs to `eda/eda_outputs/`. Not needed for the final results. |
| `eda/test_mangrove_analysis.py` | Tests for the EDA script. |
| `eda/mangrove_eda.ipynb` | The EDA notebook used while exploring the data. |
| `test_data/small_extent.csv` | A tiny made-up dataset (3 countries) whose correct answers can be worked out by hand. The tests use it. |
| `requirements.txt` | The Python libraries needed. |
| `results/` | Output folder. Every file in it is re-created when `analysis.py` runs. |

## 4. How to run

From the **root folder of the repository** (the folder this README is in):

1. Run the analysis:

   ```
   python analysis.py
   ```

   This takes about 10 seconds. It prints the results for each research question
   and writes 11 figures (`fig1_...png` to `fig11_...png`) and several CSV
   tables to `results/`. Figure numbers in the file names match the figures in
   the report.

2. Run the tests:

   ```
   python test_mangroves.py
   ```

   It prints `All tests passed!` if everything works.

3. (Optional) Check code style:

   ```
   flake8 *.py eda/*.py
   ```

4. (Optional) Re-run the EDA from Project Part 2. This step must be run from
   inside the `eda` folder, because the EDA script reads `../data/`:

   ```
   cd eda
   python mangrove_analysis.py
   python test_mangrove_analysis.py
   ```

## 5. Other notes

- **Run the commands from the repository root.** The file paths in the code
  (`data/...`, `results/...`) are relative to that folder.
- The results are the same every time. All random parts (Random Forests and
  the PySAL permutation tests) use a fixed random seed (163).
- With 4 nearest neighbors, the Americas form one neighbor group and
  Africa/Asia/Oceania form another (no American country's 4 closest
  neighbors are across an ocean). This is expected, so the PySAL warning
  about it is turned off in `spatial_analysis.py`.
- `results/analysis_output.txt` is a saved copy of the printed output.
