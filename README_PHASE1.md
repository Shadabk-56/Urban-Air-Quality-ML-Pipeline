# Phase 1 – Implementation of Neo et al. (2023), "Artificial intelligence-assisted air quality monitoring for smart city management", PeerJ Computer Science 9:e1306

## What this code does
Re-implements the paper's pipeline: DoE Malaysia hourly data (4 Selangor stations, 2010–2016) -> linear-interpolation imputation -> min-max scaling ->
random 70/30 split -> AdaBoost, RF, MLP, SVR, KNN, LSTM (24-h window) for CO, O3, PM10, PM2.5 -> R2/RMSE (paper Table 7) ->
leave-one-out sensitivity analysis of the LSTM for PM2.5 (paper Table 8) -> descriptive stats (Table 2), correlation matrices (Fig. 6), scatter plots (Fig. 9).

## Setup
```
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```
## Data (NOT included)
Download the raw data from the paper's Supplementary File: http://dx.doi.org/10.7717/peerj-cs.1306#supplemental-information
(original source: Department of Environment Malaysia). Save one CSV per station as
`data/raw/Banting.csv`, `Petaling.csv`, `Klang.csv`, `ShahAlam.csv`.
Columns (names are case/alias-insensitive, see `airq/config.py`): `datetime, PM2.5, PM10, O3, CO, SO2, NO2, WindSpeed, WindDirection, Humidity, Temperature`.
If the supplement uses a different layout (e.g. Excel, one sheet per station), convert it to this CSV format first.

## Run
```
python run_phase1.py                         # all stations, all models (faithful to paper)
python run_phase1.py --sensitivity           # + leave-one-out analysis (slow)
python run_phase1.py --no-target-input       # leakage-free variant (diagnostic, not the paper's setting)
python run_phase1.py --stations Banting --skip-lstm   # quick test without TensorFlow
python make_synthetic_data.py                # fake data, ONLY to test that the pipeline runs
```
Outputs go to `outputs/`: `table7_replica_*.csv`, `results_long_*.csv`, `*_descriptive_stats.csv`, `*_correlation.png`, `*_pm25_lstm_scatter.png`, `*_sensitivity_*.csv`.
Seed = 42 (`airq/config.py`).

## Deviations / assumptions (state these in the report)
| Item | Paper | Here |
|---|---|---|
| LSTM units/layers | not reported | 1 LSTM layer, 64 units + Dense(1) |
| Classical hyperparameters | not reported | sklearn defaults / light settings (config.py) |
| Classical model input | not reported | last time step (10 features); LSTM uses 24-h window |
| SVR training size | all | subsample to 20,000 rows (speed) |
| Sensitivity ranking | ranks by R of reduced model | reports dRMSE/dR2 vs baseline |
| Validation | none stated | 10% of train used for LSTM early stopping |
| Sample counts | Table 5 (e.g. Banting 52,287) | whatever remains after cleaning your CSV |

## Known issues in the base paper worth examining (inputs to Phase 2)
1. **Probable target leakage**: "input parameters include all the air pollutant markers" while the output is one of them, so the target (at time t) is also an input. This explains R2≈0.999 for RF. Use `--no-target-input` to see the honest performance.
2. **Random split on overlapping 24-h windows** leaks neighbouring samples between train and test; a chronological split (`split="chrono"` in `build_xy`) is more realistic.
3. Table 7/text inconsistencies (e.g. "best" model chosen by RMSE while RF has higher R2; RF dismissed as "overfit" without any train-vs-test evidence).
4. Sensitivity analysis: higher R after removal of a feature would imply the feature is *less* important; the paper's ranking logic and thresholds (R>0.55, RMSE>0.008) are not justified. Text says 5 vs 6 selected features inconsistently.
5. Reported timings (281 s vs 503 s) not reproducible without stated hardware.

---
## Using the paper's released file `RAW_DATA.csv` (what we actually have)
Download it from the PeerJ article page (Supplemental Information > Raw data: https://peerj.com/articles/cs-1306/) and save it as `data/raw/Combined.csv` (the dataset itself is not included in this package), then:
```
python audit_data.py                                              # data audit -> findings below
python run_phase1.py --stations Combined --window 1 --skip-lstm   # paper-style setting (target stays in inputs)
python run_phase1.py --stations Combined --window 1 --skip-lstm --no-target-input   # leakage-free (PM10/PM2.5 twin also removed)
# drop --skip-lstm to include the LSTM (needs TensorFlow; run in Google Colab, see Phase1_Colab_Notebook.ipynb)
python run_phase1.py --stations Combined --window 1 --sensitivity   # leave-one-out sensitivity analysis
```
**Audit findings (run `audit_data.py`)**
- 15,687 rows, 10 columns, no missing values, **no datetime and no station column** (paper: 4 stations, ~170k hourly samples, Table 5).
- Values are already min-max scaled to [-1, 1] (original units unavailable; Table 2 cannot be reproduced).
- **PM10 and PM2.5 are identical in 100% of rows** (r = 1.0) -> PM10/PM2.5 results in paper Table 7 are not two independent tasks.
- **Rows are not in time order** (lag-1/lag-24 autocorrelation ~ 0 for every variable) -> the paper's 24-h LSTM window has no temporal meaning on this file; `--window 1` is used.
- Consequence: a station-wise Table 7 replica is impossible; only a pooled replica is.


## Results provided
`outputs/` contains the results of our own Google Colab run (Python 3.13.16, scikit-learn 1.6.1, TensorFlow 2.21.0, GPU runtime, seed 42): `results_long_*.csv`, `table7_replica_*.csv`, `Combined_sensitivity_paper.csv`, `data_audit.txt`, and the figures.
