# Assignment 2: Night-Time Policing in Indian Cities (Topic 22)

**Student:** Amar Kumawat | **Roll No.:** 12413018 | **Branch:** Data Science and Analytics (2024-2028)
**Course:** Data Mining and Visualization | IIIT Sonepat
**Repository:** https://github.com/YOUR-USERNAME/DMV-Assignment-2-Night-Time-Policing

## Problem
Quantify the mismatch between night-time risk (incidents, vulnerable-group incidents, poor lighting)
and police deployment (patrol units, response time) across wards of a metropolitan city.

## How to run
```bash
pip install -r requirements.txt
python src/generate_data.py     # creates data/night_policing.csv (seed = 12413018)
python src/analysis.py          # prints results, saves charts to outputs/
```

## Contents
| Path | Purpose |
|---|---|
| `src/generate_data.py` | Synthetic dataset (50 wards x 30 days x 24 h) |
| `src/analysis.py` | Exploration, preprocessing, leakage-free pipeline, PCA, k-Means, OLAP, ANOVA, dashboard |
| `data/` | Generated dataset |
| `outputs/` | Charts, `dashboard_assignment2.png`, `console_output.txt` |

## Techniques covered
Lifecycle and veracity audit, imputation, Z-score and Tukey IQR outliers, rolling-mean smoothing,
Pearson and chi-square redundancy tests, time-based leakage-free scikit-learn pipeline, PCA, k-Means,
stratified sampling, normalisation, discretization, OLAP (roll-up, drill-down, slice, dice, pivot),
one-way ANOVA, Tufte-style dashboard.
