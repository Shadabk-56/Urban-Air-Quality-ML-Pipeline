# Phase 2 - Leakage-aware re-evaluation of Neo et al. (2023), PeerJ CS 9:e1306
Group 48, AI3002 Machine Learning, FAST-NUCES Islamabad. Paper: `Group48_Phase2_Conference_Paper.pdf`.

## Research question
(RQ1) How much of the base paper's near-perfect accuracy comes from the target (or an identical copy) being among the inputs?
(RQ2) Which models are reliably best with leakage-free inputs, judged over repeated splits with paired tests?
(RQ3) Are leave-one-out feature selection and the paper's 5-feature conclusion reliable when inputs contain duplicates?

## What is new (code in `phase2/`)
| File | Purpose |
|---|---|
| `leakage.py` | duplicate/target-twin column detector; leakage-free feature sets; input de-duplication |
| `run_phase2.py` | experiments: `main` (7 models x 3 input settings x 10 splits), `importance` (permutation + drop-column, subset selection on a validation split), `curve` (learning curves) |
| `analyze.py` | tables (CSV), Wilcoxon tests, rank stability, figures |
| `make_protocol_fig.py`, `build_paper.py` | protocol figure and the PDF paper (needs `reportlab`, `pillow`) |
Phase 1 code (`airq/`, `run_phase1.py`, `audit_data.py`) is the base-paper implementation (setting A) and is unchanged.

## Setup and data
```
pip install -r requirements.txt            # TensorFlow is NOT needed for Phase 2
```
Download `RAW_DATA.csv` from the base paper's Supplemental Information (https://peerj.com/articles/cs-1306/) and save it as `data/raw/Combined.csv`
(the dataset itself is not included).

## Reproduce (about half an hour in Colab; commands are split so each step finishes quickly)
```
python phase2/run_phase2.py --exp curve --seeds 5
python phase2/run_phase2.py --exp importance --seeds 10 --targets CO
python phase2/run_phase2.py --exp importance --seeds 10 --targets O3 PM2.5
python phase2/run_phase2.py --exp main --seeds 10 --targets CO O3
python phase2/run_phase2.py --exp main --seeds 10 --targets PM2.5
python phase2/analyze.py                   # tables + figures -> outputs_phase2/
python phase2/make_protocol_fig.py && python phase2/build_paper.py   # optional: rebuild the paper PDF
```
(`python phase2/run_phase2.py --exp all --seeds 10` runs everything in one go.) Random seeds: splits 0-9 (SVR 0-4), model seeds = split seed.

## Outputs (`outputs_phase2/`)
`leakage_audit.csv`, `main_*.csv` (per-seed results), `merged_main_results.csv`, `table_main_summary.csv`, `table_wilcoxon.csv`, `table_inflation.csv`,
`table_importance.csv`, `table_rank_stability.csv`, `table_subsets.csv`, `importance_*.csv`, `subsets_*.csv`, `learning_curve_*.csv`, `fig_*.png`.

## Notes and limitations
* Settings: A = all inputs incl. target (paper-style), C = target removed but its duplicate kept (PM2.5 only), B = leakage-free. PM10 is identical to PM2.5 in the released file, so PM10 is not run separately.
* The reported numbers come from our own Google Colab run (Python 3.13, scikit-learn 1.6.1, CPU); `outputs_phase2/` holds exactly those files. A separate run on another machine matched within 0.003 in R2 for model scores. Other library versions can change numbers slightly.
* The LSTM is not re-run in Phase 2 (see paper, Sec. V and VIII). Dataset limitations (pooled, scaled, unordered) are discussed in the paper.
* `make_synthetic_data.py` (Phase 1) generates fake data for testing the pipeline only; never report its results.
