<div align="center">

# 🌫️ Leakage-Aware Re-Evaluation of ML Air-Quality Prediction

### Duplicate inputs, inflated scores and unreliable feature selection

[![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.6.1-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Course](https://img.shields.io/badge/AI3002-Machine%20Learning-2c7fb8)](#)
[![University](https://img.shields.io/badge/FAST--NUCES-Islamabad-c0392b)](https://isb.nu.edu.pk/)
[![Paper](https://img.shields.io/badge/📄_Read_the-Paper-success)](Group48_Conference_Paper.pdf)
[![Reproducible](https://img.shields.io/badge/reproducible-fixed%20seeds-brightgreen)](#-reproduce-the-results)

**A reproducible re-examination of** *Neo et al. (2023), PeerJ Computer Science 9:e1306* ([doi:10.7717/peerj-cs.1306](https://doi.org/10.7717/peerj-cs.1306))

[**🔎 Findings**](#-key-findings) · [**🧪 Method**](#-method) · [**📊 Results**](#-results) · [**📁 Structure**](#-repository-structure) · [**🚀 Run it**](#-reproduce-the-results) · [**👥 Authors**](#-authors)

</div>

---

## 📑 Table of contents

<details>
<summary><b>Click to expand</b></summary>

1. [Key findings](#-key-findings)
2. [Research questions](#-research-questions)
3. [Method](#-method)
4. [Results](#-results)
5. [Repository structure](#-repository-structure)
6. [Setup](#-setup)
7. [Data](#-data)
8. [Reproduce the results](#-reproduce-the-results)
9. [Outputs](#-outputs)
10. [Authors](#-authors)
11. [Reference](#-reference)

</details>

---

## 🎯 Key findings

Neo et al. report R² up to **0.999** for predicting PM2.5, PM10, CO and O3. On their released dataset we found:

| # | Finding |
|:-:|---|
| 1️⃣ | **PM10 and PM2.5 are exact duplicates** (identical in 100% of rows), and the paper lists *every* pollutant, including the target, as an input. |
| 2️⃣ | With the target (or its twin) among the inputs, even a plain **Ridge regression reaches R² ≥ 0.999**. The score measures memorisation, not prediction. |
| 3️⃣ | Removing the target and its duplicates **lowers R² by 0.23 to 0.88**. Best leakage-free scores: **0.60 (CO), 0.76 (O3), 0.67 (PM2.5)**. |
| 4️⃣ | The paper's leave-one-out importance gives a feature **exactly zero importance** when its duplicate is present (ΔRMSE = 0.0000). After de-duplication, the same feature is the most important one (0.0099). |
| 5️⃣ | The paper's 5-feature subset reaches R² = 0.99 for PM2.5 **only because it contains the target and its twin**. Without them: **0.12**. A data-driven 3-feature subset gets **0.60**. |

## ❓ Research questions

| | Question |
|---|---|
| **RQ1** | How much of the reported accuracy comes from the target (or an identical copy) being among the inputs? |
| **RQ2** | Once inputs are leakage-free, which models are reliably best over repeated splits with paired statistics? |
| **RQ3** | Are leave-one-out feature selection and the five-feature conclusion reliable when inputs contain duplicates? |

## 🧪 Method

```mermaid
flowchart LR
    D[("RAW_DATA.csv<br/>15,687 × 10")] --> L{{"🔍 Leakage audit<br/>duplicate-column detector"}}
    L --> A["A: all inputs<br/>(paper-style)"]
    L --> C["C: target removed,<br/>twin kept"]
    L --> B["B: leakage-free<br/>(target + twins removed)"]
    L --> Bp["B': de-duplicated<br/>inputs"]
    A --> M["7 models × 10 splits<br/>paired Wilcoxon tests"]
    C --> M
    B --> M
    Bp --> I["Permutation + drop-column<br/>importance, subset selection"]
    M --> R1["Score inflation<br/>model ranking<br/>learning curves"]
    I --> R2["Paper's 5-feature claim<br/>vs data-driven subsets"]
```

<details>
<summary><b>🔬 Details of each step (click to expand)</b></summary>

<br>

1. **Leakage audit**: automatic duplicate-column detector (`|r| ≥ 0.999` or identical values).
2. **Three input settings**
   - **A** paper-style: all 10 variables including the target
   - **C** target removed, duplicate twin kept (PM2.5 only)
   - **B** leakage-free: target and all its twins removed
3. **Repeated evaluation**: 10 random 70/30 splits (seeds 0 to 9), 7 models, paired two-sided exact Wilcoxon signed-rank tests. SVR uses seeds 0 to 4 only because of its cost.
4. **Importance**: permutation importance and drop-column retraining (the paper's method), computed with and without de-duplication. Rank stability = mean pairwise Spearman correlation across splits.
5. **Subset selection without test leakage**: features are ranked on a validation split *inside* the training set, then top-k subsets are evaluated on the untouched test set and compared with the paper's five features.

**Models** (default hyperparameters, no tuning): Ridge · KNN (k=5) · AdaBoost (50) · SVR (RBF) · MLP (64-32) · Random Forest (100 trees) · HistGradientBoosting

</details>

## 📊 Results

**Best leakage-free model per target** (test R², mean over 10 splits):

| Target | 🏆 Best model (B) | R² (B) | R² (A) same model |
|---|---|:-:|:-:|
| CO | Random Forest | **0.597** | 0.999 |
| O3 | Gradient boosting | **0.756** | 0.999 |
| PM2.5 | Random Forest | **0.672** | 1.000 |

- 🌲 Tree ensembles lead. Random Forest and gradient boosting are statistically indistinguishable for O3 and PM2.5. All other models are significantly worse (paired Wilcoxon).
- 🧠 No evidence that an LSTM is superior on this file.
- 📐 Permutation rankings on de-duplicated inputs are stable across splits (Spearman 0.86 to 1.00).

<details>
<summary><b>📈 Score inflation: test R² by input setting</b></summary>

<br>

![Test R2 by input setting](outputs_phase2/fig_main_r2.png)

</details>

<details>
<summary><b>📉 Learning curves</b></summary>

<br>

![Learning curves](outputs_phase2/fig_learning_curve.png)

With the target in the inputs, a handful of samples already gives high R². Leakage-free curves plateau at 0.57 to 0.76, so the ceiling is set by the information in the inputs, not by sample size.

</details>

<details>
<summary><b>🔑 Feature importance (leakage-free)</b></summary>

<br>

![Permutation importance](outputs_phase2/fig_importance.png)

</details>

<details>
<summary><b>🧩 The paper's 5-feature subset vs data-driven subsets</b></summary>

<br>

![Feature subsets](outputs_phase2/fig_subsets.png)

</details>

## 📁 Repository structure

<details open>
<summary><b>Show / hide</b></summary>

```
.
├── airq/                      # Phase 1: re-implementation of the base paper's pipeline
│   ├── config.py              #   seeds, features, targets, model settings
│   ├── data.py                #   loading, interpolation, min-max scaling, windows, split
│   ├── models.py              #   AdaBoost, RF, MLP, SVR, KNN, LSTM
│   └── sensitivity.py         #   leave-one-out sensitivity analysis (paper Table 8)
├── phase2/                    # Phase 2: leakage-aware re-evaluation (this project)
│   ├── leakage.py             #   duplicate/target-twin detector, de-duplication
│   ├── run_phase2.py          #   experiments: main | importance | curve | all
│   ├── analyze.py             #   tables, Wilcoxon tests, rank stability, figures
│   ├── make_protocol_fig.py   #   protocol figure
│   └── build_paper.py         #   rebuilds the paper PDF (reportlab)
├── run_phase1.py              # Phase 1 driver
├── audit_data.py              # data audit (duplicates, scaling, ordering)
├── make_synthetic_data.py     # FAKE data for pipeline testing only
├── outputs_phase1/            # Phase 1 results
├── outputs_phase2/            # Phase 2 results: CSV tables and figures
├── data/raw/                  # put the dataset here (not included)
├── Group48_Conference_Paper.pdf
└── requirements.txt
```

</details>

## ⚙️ Setup

```bash
git clone https://github.com/Shadabk-56/Urban-Air-Quality-ML-Pipeline.git
cd Urban-Air-Quality-ML-Pipeline
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

> 💡 Tested with Python 3.13 and scikit-learn 1.6.1 on CPU. **TensorFlow is not needed for Phase 2**. It is only used by the Phase 1 LSTM. `reportlab` and `pillow` are only needed to rebuild the paper PDF.

## 🗂️ Data

The dataset is **not included** in this repository.

- [ ] Download `RAW_DATA.csv` from the base paper's [Supplemental Information](https://peerj.com/articles/cs-1306/) (original source: Department of Environment Malaysia)
- [ ] Save it as `data/raw/Combined.csv`
- [ ] Run `python audit_data.py` to check it

<details>
<summary><b>🔍 What the audit finds</b></summary>

<br>

| Check | Result |
|---|---|
| Size | 15,687 rows × 10 columns, no missing values or duplicate rows |
| Variables | O3, SO2, PM10, PM2.5, NO2, CO, wind speed, wind direction, humidity, temperature |
| Duplicate columns | ⚠️ **PM10 = PM2.5 in 100% of rows** (r = 1.000) |
| Scaling | already min-max scaled |
| Time / station info | none; rows are shuffled (lag-1 autocorrelation ≈ 0) |

</details>

## 🚀 Reproduce the results

About half an hour on CPU. Pick what you want to run:

<details open>
<summary><b>▶️ Phase 2: the leakage-aware study (main)</b></summary>

```bash
python phase2/run_phase2.py --exp curve --seeds 5
python phase2/run_phase2.py --exp importance --seeds 10 --targets CO
python phase2/run_phase2.py --exp importance --seeds 10 --targets O3 PM2.5
python phase2/run_phase2.py --exp main --seeds 10 --targets CO O3
python phase2/run_phase2.py --exp main --seeds 10 --targets PM2.5
python phase2/analyze.py                    # tables + figures -> outputs_phase2/
```

Or everything in one go:

```bash
python phase2/run_phase2.py --exp all --seeds 10
```

Seeds: splits 0 to 9 (SVR 0 to 4); model seeds equal the split seed.

</details>

<details>
<summary><b>📄 Rebuild the protocol figure and paper PDF (optional)</b></summary>

```bash
python phase2/make_protocol_fig.py && python phase2/build_paper.py
```

</details>

<details>
<summary><b>🔁 Phase 1: base-paper replication</b></summary>

```bash
python audit_data.py                                                               # data audit
python run_phase1.py --stations Combined --window 1 --skip-lstm                    # paper-style (target in inputs)
python run_phase1.py --stations Combined --window 1 --skip-lstm --no-target-input  # leakage-free variant
python run_phase1.py --stations Combined --window 1 --sensitivity                  # leave-one-out analysis (needs TensorFlow)
```

`--window 1` is used because the released rows have no time order. Without `--skip-lstm` the LSTM is also trained (needs TensorFlow; a GPU runtime such as Google Colab is recommended).

</details>

> ⚠️ `make_synthetic_data.py` generates fake data **only** to test that the pipeline runs. Never report results from it.

## 📦 Outputs

<details>
<summary><b>Everything written to <code>outputs_phase2/</code></b></summary>

<br>

| File | Content |
|---|---|
| `leakage_audit.csv` | detected duplicate columns |
| `main_*.csv`, `merged_main_results.csv` | per-seed scores for every model and setting |
| `table_main_summary.csv` | mean ± std R² / RMSE |
| `table_inflation.csv` | R²(A) − R²(B) per model and target |
| `table_wilcoxon.csv` | paired tests, best model vs the rest |
| `table_importance.csv`, `importance_*.csv` | permutation and drop-column importance |
| `table_rank_stability.csv` | Spearman rank stability across splits |
| `table_subsets.csv`, `subsets_*.csv` | feature-subset experiments |
| `learning_curve_*.csv` | R² vs training size |
| `fig_*.png` | figures used in the paper |

</details>

## 👥 Authors

**Group 48** · AI3002 Machine Learning

| Name | Roll no. | Email |
|---|---|---|
| Shadab Ahad | 24i-3053 | [i243053@isb.nu.edu.pk](mailto:i243053@isb.nu.edu.pk) |
| Muhammad Hamid | 24f-0030 | [f240030@isb.nu.edu.pk](mailto:f240030@isb.nu.edu.pk) |

## 📚 Reference

<details>
<summary><b>Base paper</b></summary>

<br>

E. X. Neo, K. Hasikin, K. W. Lai, M. I. Mokhtar, M. M. Azizan, H. F. Hizaddin, S. A. Razak and Yanto, "Artificial intelligence-assisted air quality monitoring for smart city management," *PeerJ Computer Science*, vol. 9, e1306, 2023. doi:[10.7717/peerj-cs.1306](https://doi.org/10.7717/peerj-cs.1306)

</details>

---

<div align="center">

Made with ❤️ at **FAST National University of Computer and Emerging Sciences (FAST-NUCES), Islamabad, Pakistan**

⬆️ [Back to top](#-leakage-aware-re-evaluation-of-ml-air-quality-prediction)

</div>
