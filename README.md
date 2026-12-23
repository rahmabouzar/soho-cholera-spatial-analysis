# Soho 1854: Cholera Spatial Analysis

Spatial point-pattern mining of John Snow's 1854 London cholera map, in Python. The pipeline cleans the data, runs several spatial analyses and builds a single self-contained interactive HTML report, available in **French** and **Arabic**.

## Features

- **Hotspot detection:** kernel density estimation, Getis-Ord Gi*, a Kulldorff-type circular scan statistic and weighted DBSCAN
- **Spatial autocorrelation and outliers:** global and local Moran's I (LISA)
- **Collocation:** Cross-K style comparison of real pump locations with random placements along the streets
- **Nearest-pump allocation:** Thiessen (Voronoi) assignment
- **Interactive report:** SVG map with switchable layers, result summaries and stated limitations

## Key results

| Measure | Result |
|---|---|
| Deaths / death locations / pumps | 392 / 133 / 13 |
| Deaths closest to one pump (#9) | 67.9% |
| Circular scan | 361 observed vs. 109.6 expected, relative risk 3.29, p = 0.001 |
| DBSCAN | 3 clusters, the largest with 281 deaths |
| Global Moran's I | 0.019, p = 0.197 (not significant) |
| Pump–death collocation | Above the 95% envelope at 5 of 20 distances |

The scan statistic points to a strong concentration of deaths. Moran's I measures whether neighbouring locations have similar death *counts*, so its non-significance does not contradict that clustering. The collocation envelope is pointwise, so read that result with caution.

## Getting started

```bash
git clone https://github.com/<your-username>/soho-cholera-spatial-analysis.git
cd soho-cholera-spatial-analysis
pip install -r requirements.txt
python run.py
```

Run the script from the project root. It writes `outputs/results.json` and `outputs/report.html`. Open the HTML file in any modern browser.

## Project structure

```
├── analyze.py        # data cleaning and spatial analyses
├── run.py            # runs the pipeline and builds the report
├── template.html     # report template (HTML, CSS, JavaScript)
├── data/             # shapefiles: deaths, pumps, streets
└── outputs/          # generated results and report
```

## Data

The shapefiles come from the `snow_maps` example dataset distributed with [PySAL (libpysal)](https://pysal.org/libpysal/), based on John Snow, *On the Mode of Communication of Cholera*. See `data/SOURCE.md`.

Of the 324 raw locations, 191 with no recorded death are removed. Coordinates are reprojected from EPSG:3857 to EPSG:27700 (British National Grid, metres).

## Limitations

- This is a partial version of the map (392 deaths).
- Distances are straight-line, not walking distances along the street network.
- There is no reference population, so exposure is approximated by street length.
- The scan tests radii up to 200 m, and the best circle reaches that maximum, so the hotspot may be wider.

## Tech stack

Python, GeoPandas, PySAL (libpysal, esda), scikit-learn, SciPy, NumPy, SVG and JavaScript.

## Author

Bouzar Rahma
