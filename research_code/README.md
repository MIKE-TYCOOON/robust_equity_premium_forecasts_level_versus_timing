# Research code

These scripts produced the results reported in the paper beyond the U.S. replication package. They are archived as they were run and are not a packaged library.

## Important

- The scripts expect the original project layout, with `scripts/`, `data/` and `outputs/` folders next to each other. File paths inside the scripts are relative to that layout.
- Each analysis was run against a protocol file written before computation (`PROTOCOL_BEFORE_RUN.json`). The protocols are referenced by the scripts but are not included here.
- Some modules read the licensed five-market data, which are not included (see `../DATA_SOURCES_AND_LICENSES.md`).

## Contents

### `us_goyal_welch_analyses/`

| Script | Purpose |
|---|---|
| `check_hao_wang_goyal_replication.py` | Replication of Hao and Wang (2023), Table 2, on the 2025 Goyal-Welch vintage |
| `run_hao_wang_archival.py` | Same replication on the 2017 vintage |
| `extend_hao_wang_goyal.py` | Extension of the replication sample |
| `check_hao_wang_level_controls.py` | Level-slope decomposition and tuned level controls |
| `check_goyal_level_vs_timing.py` | Comparison of forecast families with the level control |
| `check_huber_tuning_displacement.py` | Huber level shift under tuned cutoffs (also used by the split below) |
| `run_lt_split_20261113.py` | Level-timing split on the Goyal-Welch-Zafirov predictors |

### `jst_sixteen_country_analyses/`

| Script | Purpose |
|---|---|
| `jst_panel_design_20261113.py` | Country eligibility, level paths and power calculations, fixed before models were run |
| `run_jst_panel_20261113.py` | Forecasts, level-adjusted R², and the one-step level formula across 16 countries |
| `jst_crash_level_20261114.py` | Level effects after market crashes and in normal years |

### `independent_verification/`

Independent re-implementations used to check the convexity results and the U.S. convexity-corrected benchmark.

| Script | Purpose |
|---|---|
| `shared_helpers/audit_common.py`, `shared_helpers/forecast_inputs.py` | Common data loading and helpers |
| `convexity_law_audit/convexity_law_audit.py` | Huber-mean gap against half the variance; convexity-corrected forecasts for housing and bonds |
| `disaster_share_audit/disaster_share_audit.py` | Bias of the Huber location on simple annual returns |
| `convexity_corrected_benchmark_us_audit/convexity_corrected_benchmark_us_audit.py` | Convexity-corrected benchmark on monthly U.S. data |
