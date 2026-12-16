# Level, Not Timing: Robust Regularized Forecasts of the Equity Premium

Code and manuscript for the paper *"Level, Not Timing: What Robust Regularized Forecasts of the Equity Premium Actually Do"* by Misha Lyashenko (Università della Svizzera italiana, Lugano).

## What the paper does

Robust and regularized regressions are often reported to beat the prevailing-mean forecast of the equity premium. The paper asks whether these gains come from timing (responding to the predictor) or from the level of the forecast, which a predictor-free constant could reproduce.

Every linear forecast splits exactly into a level at the training mean of the predictor and a slope term. Using this split, the paper:

1. replicates the Huber-Ridge forecasts of Hao and Wang (2023, *Journal of Forecasting*) on U.S. data and decomposes their gain over OLS into an intercept-penalty effect, a Huber level effect and a slope effect;
2. shows that the Huber level is a robust location of the window residuals and checks a one-step formula for it in the U.S., in five developed markets and in 16 countries of the Jordà-Schularick-Taylor database;
3. compares 13 forecast families with a validation-tuned level control;
4. evaluates a convexity-corrected log-mean forecast of the level.

## Repository layout

| Folder | Contents |
|---|---|
| `manuscript/` | LaTeX source and PDF of the working paper, and the main results tables |
| `us_replication_package_hao_and_wang_2023/` | Self-contained code that reproduces the U.S. replication, the level-slope decomposition, the level controls and the power calculations from public data |
| `research_code/` | Scripts used for the remaining analyses, archived as they were run (see the README in that folder) |
| `DATA_SOURCES_AND_LICENSES.md` | Where to download each data set, file checksums, and which data cannot be shared |

## Reproducing the U.S. results

Python 3.9 or newer.

```sh
cd us_replication_package_hao_and_wang_2023
python -m pip install -r requirements.txt
python run.py --workbook /path/to/PredictorData2017.xlsx --out ./results_2017_vintage
python run.py --workbook /path/to/PredictorData2025.xlsx --out ./results_2025_vintage
```

Download links and SHA-256 checksums for both workbooks are in `DATA_SOURCES_AND_LICENSES.md`. Expected Huber-Ridge out-of-sample R² values are listed in the package README.

## Building the manuscript

```sh
cd manuscript
pdflatex level_not_timing_equity_premium_manuscript.tex
pdflatex level_not_timing_equity_premium_manuscript.tex
```

## Status

Working paper, December 2026. The manuscript is incomplete: sections after the introduction are being written.

## Citation

Lyashenko, M. (2026). Level, not timing: What robust regularized forecasts of the equity premium actually do. Working paper, Università della Svizzera italiana.
