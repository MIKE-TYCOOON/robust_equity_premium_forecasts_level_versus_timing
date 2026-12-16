# Equity-premium forecast replication

Python 3.9+ with NumPy, pandas, SciPy and openpyxl. From this directory run:

```sh
python -m pip install -r requirements.txt
python run.py --workbook /path/to/PredictorData2017.xlsx --out ./results2017
python run.py --workbook /path/to/PredictorData2025.xlsx --out ./results2025
```

Each command independently starts from a public workbook. For the validation-length sensitivity use `--validation 12 6 24`. The output path is supplied by the caller. The package uses raw predictor units and the same expanding windows, 12-month validation and grids in both vintages.

| Workbook | Public source | SHA-256 |
|---|---|---|
| PredictorData2017.xlsx | [Research mirror](https://raw.githubusercontent.com/yniu87/EquityPremium/master/PredictorData2017.xlsx) | 0331d045c1f0b92c64d7f5a99173db90caf6cc9024b18bdd5e020fff2aaf1f49 |
| PredictorData2025.xlsx | [Amit Goyal's public workbook](https://docs.google.com/spreadsheets/d/1qwpl2R_DNujpU5YUkk8lacP1tTeMb9iJ/export?format=xlsx) | 8d210b779442a5a9206702060aac67c1de4283186c0f167ebdb4488d149be872 |

Expected main-window HuberRidge R² values (%): 2017 vintage 0.459049 (Eq. 7) and 0.145266 (free intercept); 2025 vintage 0.470352 and 0.166806. The Eq. 7 2017-vintage gate against Table 2 requires a mean within 0.30 percentage points of 0.55 and at least seven matching predictor signs. Its observed sign count is ten. The 2017 workbook is a mirror; the paper's precise input vintage is unverified.

`Table2_*.csv` provides R² and Clark–West comparisons against the prevailing mean. `Decomposition.csv` gives mean-X intercept shrinkage, Huber level and slope contributions in monthly percentage points. `Controls.csv` provides recursively tuned level forecasts. `MDE.csv` provides family LA-R² and analytical MDE from Bartlett NW6 and paired moving block24 (5,000 draws). This package covers the public US analyses listed here.
