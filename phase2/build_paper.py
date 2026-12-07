"""Builds the Phase 2 conference-style paper (PDF) from outputs_phase2/*. Usage: python phase2/build_paper.py"""
import pandas as pd, numpy as np
from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, KeepTogether
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors
from reportlab.lib.units import cm
from reportlab.lib.enums import TA_JUSTIFY, TA_CENTER
from PIL import Image as PI

O = "outputs_phase2"
ss = getSampleStyleSheet()
B = ParagraphStyle("B", parent=ss["BodyText"], fontName="Times-Roman", fontSize=10.3, leading=13.2, alignment=TA_JUSTIFY, spaceAfter=5)
H = ParagraphStyle("H", parent=B, fontName="Times-Bold", fontSize=11, spaceBefore=9, spaceAfter=4, alignment=0)
H2 = ParagraphStyle("H2", parent=B, fontName="Times-BoldItalic", fontSize=10.3, spaceBefore=5, spaceAfter=2, alignment=0)
TT = ParagraphStyle("TT", parent=B, fontName="Times-Bold", fontSize=17, leading=21, alignment=TA_CENTER, spaceAfter=6)
AU = ParagraphStyle("AU", parent=B, alignment=TA_CENTER, fontSize=10.5, leading=13.5, spaceAfter=2)
AB = ParagraphStyle("AB", parent=B, fontSize=9.6, leading=12.2, leftIndent=1.0*cm, rightIndent=1.0*cm)
CAP = ParagraphStyle("CAP", parent=B, fontName="Times-Roman", fontSize=9, leading=11, alignment=TA_CENTER, spaceAfter=7)
TC = ParagraphStyle("TC", parent=B, fontSize=8.2, leading=9.8, alignment=TA_CENTER, spaceAfter=0)
TL = ParagraphStyle("TL", parent=TC, alignment=0)
BL = ParagraphStyle("BL", parent=B, leftIndent=14, bulletIndent=2, spaceAfter=2)
REF = ParagraphStyle("REF", parent=B, fontSize=9, leading=11, leftIndent=18, firstLineIndent=-18, alignment=0, spaceAfter=2)
R2 = "R<super>2</super>"; PM25 = "PM<sub>2.5</sub>"; PM10 = "PM<sub>10</sub>"; O3 = "O<sub>3</sub>"; NO2 = "NO<sub>2</sub>"; SO2 = "SO<sub>2</sub>"

def p(t, st=B): return Paragraph(t, st)
def bl(items): return [Paragraph(i, BL, bulletText="\u2022") for i in items]
def fig(f, w, cap):
    a, b = PI.open(f).size; return KeepTogether([Image(f, width=w, height=w * b / a), Paragraph(cap, CAP)])
def table(rows, cw, cap, left_first=True, bold_cells=()):
    data = []
    for i, r in enumerate(rows):
        data.append([Paragraph(f"<b>{c}</b>" if (i == 0 or (i, j) in bold_cells) else str(c), TL if (j == 0 and left_first) else TC) for j, c in enumerate(r)])
    t = Table(data, colWidths=cw, repeatRows=1)
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#dbe4ff")), ("LINEABOVE", (0, 0), (-1, 0), 0.8, colors.black), ("LINEBELOW", (0, 0), (-1, 0), 0.5, colors.black),
        ("LINEBELOW", (0, -1), (-1, -1), 0.8, colors.black), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("TOPPADDING", (0, 0), (-1, -1), 1.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 1.5)]))
    return KeepTogether([Paragraph(f"<b>{cap}</b>", ParagraphStyle("tcap", parent=CAP, spaceAfter=3)), t, Spacer(1, 7)])

# ---------- data for tables
ms = pd.read_csv(f"{O}/table_main_summary.csv"); sub = pd.read_csv(f"{O}/table_subsets.csv"); imp = pd.read_csv(f"{O}/table_importance.csv"); wil = pd.read_csv(f"{O}/table_wilcoxon.csv")
MODELS = ["Ridge", "KNN", "AdaBoost", "SVR", "MLP", "GradBoost", "RandomForest"]
def cell(t, s, m):
    d = ms[(ms.target == t) & (ms.setting == s) & (ms.model == m)]
    return "-" if d.empty else f"{d.R2_mean.iloc[0]:.3f}&plusmn;{d.R2_std.iloc[0]:.3f}"
rows = [["Model", "CO<br/>A", "CO<br/>B", f"{O3}<br/>A", f"{O3}<br/>B", f"{PM25}<br/>A", f"{PM25}<br/>C", f"{PM25}<br/>B"]]
best = {}
for t in ["CO", "O3", "PM2.5"]:
    d = ms[(ms.target == t) & (ms.setting == "B_leakage_free")]; best[t] = d.loc[d.R2_mean.idxmax(), "model"]
bold = set()
for i, m in enumerate(MODELS, 1):
    rows.append([m] + [cell(t, s, m) for t, s in [("CO", "A_paper_style"), ("CO", "B_leakage_free"), ("O3", "A_paper_style"), ("O3", "B_leakage_free"), ("PM2.5", "A_paper_style"), ("PM2.5", "C_twin_only"), ("PM2.5", "B_leakage_free")]])
    for j, t in [(2, "CO"), (4, "O3"), (7, "PM2.5")]:
        if best[t] == m: bold.add((i, j))
T_MAIN = table(rows, [2.3*cm] + [2.1*cm] * 7, f"TABLE II. Test {R2} (mean &plusmn; std over 10 random 70/30 splits; SVR: 5 splits). A = paper-style inputs, C = target removed but duplicate twin kept, B = leakage-free. Bold = best model in setting B.", bold_cells=bold)

wrows = [["Target", "Best model (B)", "Significantly worse than best (p = 0.002)", "Not significantly different", "SVR (5 splits)"]]
for t in ["CO", "O3", "PM2.5"]:
    d = wil[wil.target == t]; b = d.best.iloc[0]
    sig = [o for o, pv, n in zip(d.other, d.wilcoxon_p, d.n_pairs) if n == 10 and pv < 0.05]
    ns = [f"{o} (p={pv:.2f})" for o, pv, n in zip(d.other, d.wilcoxon_p, d.n_pairs) if n == 10 and pv >= 0.05]
    sv = d[d.other == "SVR"]
    wrows.append([t, b, ", ".join(sig), ", ".join(ns) if ns else "none", f"p = {sv.wilcoxon_p.iloc[0]:.4f}, better in 5/5"])
T_WIL = table(wrows, [1.5*cm, 2.6*cm, 5.6*cm, 3.6*cm, 3.7*cm], "TABLE III. Paired two-sided Wilcoxon signed-rank tests, best model versus each other model, leakage-free setting B (same splits).")

def g(t, v, f, col):
    d = imp[(imp.target == t) & (imp.variant == v) & (imp.feature == f)]; return f"{d[col].iloc[0]:.4f}&plusmn;{d[col + '_sd'].iloc[0]:.4f}" if col + "_sd" in d else f"{d[col].iloc[0]:.4f}"
irows = [["Model / feature", "Drop-column change in RMSE, duplicate present", "Drop-column change in RMSE, after de-duplication", "Permutation importance (duplicate present)"],
         [f"CO model, {PM25}", g("CO", "naive", "PM2.5", "dRMSE"), g("CO", "dedup", "PM2.5", "dRMSE"), g("CO", "naive", "PM2.5", "perm")],
         [f"CO model, {PM10}", g("CO", "naive", "PM10", "dRMSE"), "(removed)", g("CO", "naive", "PM10", "perm")],
         [f"{O3} model, {PM25}", g("O3", "naive", "PM2.5", "dRMSE"), g("O3", "dedup", "PM2.5", "dRMSE"), g("O3", "naive", "PM2.5", "perm")],
         [f"{O3} model, {PM10}", g("O3", "naive", "PM10", "dRMSE"), "(removed)", g("O3", "naive", "PM10", "perm")]]
T_IMP = table(irows, [3.4*cm, 4.4*cm, 4.6*cm, 4.4*cm], "TABLE IV. Effect of an identical duplicate input on importance estimates (mean &plusmn; std over 10 splits; HistGB model).")

names = {"all_features": "all inputs (leakage-free)", "top5": "top-5 (data-driven)", "top4": "top-4 (data-driven)", "top3": "top-3 (data-driven)", "paper5_minus_PM": "paper's 5, target and twin removed", "paper5_literal": "paper's 5 (literal)"}
srows = [["Target", "Feature subset", "#", "Features used", f"{R2} (mean&plusmn;std)", "Fit time (s)"]]
for t in ["CO", "O3", "PM2.5"]:
    for s in ["all_features", "top5", "top3", "paper5_minus_PM", "paper5_literal"]:
        d = sub[(sub.target == t) & (sub.variant == "dedup") & (sub.subset == s)].iloc[0]
        srows.append([t if s == "all_features" else "", names[s], int(d.n_features), d.features.replace("|", ", ").replace("WindSpeed", "WS").replace("WindDirection", "WD").replace("Temperature", "Temp").replace("Humidity", "Hum"), f"{d.R2_mean:.3f}&plusmn;{d.R2_std:.3f}", f"{d.fit_s:.3f}"])
T_SUB = table(srows, [1.5*cm, 4.4*cm, 0.6*cm, 5.0*cm, 2.8*cm, 1.7*cm], "TABLE V. Feature subsets evaluated on held-out data (HistGB; top-k ranked by permutation importance on a validation split of the training set only). WS = wind speed, WD = wind direction.")

T_AUD = table([["Check", "Result"],
   ["Samples / variables", "15,687 / 10 (O3, SO2, PM10, PM2.5, NO2, CO, wind speed, wind direction, humidity, temperature)"],
   ["Exact duplicate columns", f"{PM10} and {PM25} (identical in 100% of rows, Pearson r = 1.000); no other pair with |r| &gt; 0.9"],
   ["Duplicate rows / missing values", "0 / 0"],
   ["Time or station information", "none (rows are shuffled: lag-1 autocorrelation about 0 for every variable)"],
   ["Value granularity", f"{NO2}: 110 distinct values; {O3}: 221; {PM25}: 13,632 (data are min-max scaled)"]],
   [4.3*cm, 12.7*cm], "TABLE I. Leakage and data audit of the released dataset (outputs_phase2/leakage_audit.csv and Phase 1 audit).")

S = []
S += [p("Leakage-Aware Re-Evaluation of Machine-Learning Air-Quality Prediction: Duplicate Inputs, Inflated Scores and Unreliable Feature Selection", TT),
      p("Shadab Ahad (24i-3053) &nbsp;&nbsp;&nbsp; Muhammad Hamid (24f-0030)", AU), p("Group 48 &mdash; AI3002 Machine Learning, FAST National University of Computer and Emerging Sciences (FAST-NUCES), Islamabad, Pakistan", AU), Spacer(1, 6)]
S.append(p(f"<b><i>Abstract</i></b>&mdash;Machine-learning studies of urban air quality often report near-perfect accuracy. A recent paper (Neo et al., 2023) reports {R2} up to 0.999 for predicting {PM25}, {PM10}, CO and {O3} in Selangor, Malaysia, and concludes from a leave-one-out sensitivity analysis that {PM25}, {PM10}, {NO2}, wind speed and humidity are the key predictors of {PM25}. We re-examine these claims on the authors' released dataset (15,687 samples, 10 variables). A leakage audit shows that {PM10} and {PM25} are exact duplicates, and that when the target pollutant is among the inputs even a linear Ridge regression reaches {R2} &ge; 0.999. Using 10 repeated random splits, seven models and paired Wilcoxon tests, we show that removing the target and its duplicates lowers {R2} by 0.23 to 0.88, and that the best models (Random Forest and gradient boosting) reach only 0.60 (CO), 0.76 ({O3}) and 0.67 ({PM25}). Leave-one-out retraining, the paper's importance method, gives a feature exactly zero importance when its duplicate is present (change in RMSE 0.0000), whereas after de-duplication the same feature is the most important one (0.0099). Permutation-based rankings are stable across splits (Spearman 0.86 to 1.00). The paper's five-feature subset reaches {R2} = 0.99 for {PM25} only because it contains the target and its duplicate; without them it drops to 0.12, while a data-driven three-feature subset attains 0.60. All code is released.", AB))
S.append(p("<b><i>Keywords</i></b>&mdash;air quality prediction, data leakage, duplicate features, feature importance, random forest, reproducibility", AB))

S.append(p("I. INTRODUCTION", H))
S.append(p("Air pollution is a major public-health risk in rapidly urbanising regions, and machine learning is widely proposed to estimate pollutant concentrations from other sensor readings and weather data, so that monitoring networks can be extended at lower cost [1]-[5]. Published results are frequently very strong: coefficients of determination close to 1.0 are common. Such numbers deserve scrutiny, because tabular environmental data contain strongly correlated and sometimes duplicated measurements, and an evaluation that feeds the target (or a copy of it) to the model measures memorisation rather than prediction [6], [7]."))
S.append(p(f"Our base paper, Neo et al. [1], compares AdaBoost, SVR, Random Forest, KNN, an MLP and an LSTM for four pollutants at four monitoring stations, reports {R2} of 0.998, 0.995, 0.918 and 0.993 for the LSTM on {PM25}, and uses leave-one-out retraining to conclude that {PM25}, {PM10}, {NO2}, wind speed and humidity are the \"most important elements to monitor\". In Phase 1 of this project we implemented that pipeline on the authors' released data and found three warning signs: {PM10} is identical to {PM25}; the rows carry no station or time information; and scores collapse when the target is removed from the inputs. This paper turns these observations into a controlled study."))
S.append(p("<b>Research questions.</b> RQ1: how much of the reported accuracy is due to the target or its duplicate being present among the inputs? RQ2: once inputs are leakage-free, which models are reliably best, judged over repeated splits with paired statistics? RQ3: are the base paper's feature-importance method and its five-feature conclusion reliable when inputs contain duplicates?"))
S.append(p("<b>Contributions.</b>"))
S += bl([f"A leakage audit and three-setting evaluation protocol (paper-style, twin-kept, leakage-free) with an automatic duplicate-column detector. Score inflation ranges from 0.23 to 0.88 in {R2}, and a plain Ridge regression reaches {R2} &ge; 0.999 in the paper-style setting.",
         "A statistically controlled comparison of seven models over 10 random splits with paired Wilcoxon tests: tree ensembles lead, Random Forest and gradient boosting are statistically indistinguishable for two of three targets, and all other models are significantly worse.",
         f"A demonstration that leave-one-out retraining is blind to duplicated inputs (zero importance for the most important feature), a de-duplicated permutation-importance alternative with stable rankings, and a test-leakage-free subset-selection experiment showing that the paper's five-feature set is not supported on this data."])
S.append(p("We do not claim that leakage or correlated-feature importance bias are new methodological ideas; our contribution is their quantified, reproducible demonstration on a published air-quality benchmark."))

S.append(p("II. RELATED WORK", H))
S.append(p("<b>ML for air quality.</b> Recent PM<sub>2.5</sub> studies use graph-based LSTMs [2], deep spatiotemporal networks combined with chemical-transport models [3], gradient-boosted trees [4] and early-alert systems [19]; the base paper [1] positions LSTM as best. Evidence for deep models is mixed: Saheer et al. [5] report that ARIMA was slightly better than an LSTM, and tabular-data benchmarks find that tree-based models often outperform deep networks [11]. Most of these works use all measured pollutants as inputs, which makes the choice of input set decisive; this is what we test."))
S.append(p("<b>Leakage and validation.</b> Kaufman et al. [6] formalise leakage as the use of information in training that would not be available at prediction time, and Kapoor and Narayanan [7] document its prevalence in ML-based science. Random cross-validation can also be optimistic when data have temporal, spatial or hierarchical structure [12]. We study the first problem directly (target or duplicate in the inputs); the second cannot be tested on the released file because it lacks time and station labels."))
S.append(p(f"<b>Feature importance under correlation.</b> Importance measures are known to be distorted by correlated predictors [8], and model-class-wide alternatives have been proposed [9]. The base paper selects features by input-variable pruning (leave-one-out) following Gazzaz et al. [10]. For an exact duplicate, removing one copy cannot change a model's accuracy, so leave-one-out assigns it zero importance; we quantify this effect and the remedy of collapsing duplicates before ranking."))
S.append(p("<b>Difference from prior work.</b> Instead of proposing a new predictor, we audit an existing air-quality benchmark with repeated splits, paired tests and a leakage-free selection protocol, which the base paper lacks (single split, no variance, no statistical tests)."))

S.append(p("III. RESEARCH GAP AND PROBLEM FORMULATION", H))
S.append(p(f"<b>Gap.</b> The base paper (i) lists all pollutant markers as inputs for every target, (ii) reports single-split scores with no variability, (iii) judges Random Forest \"over-fitted\" because its {R2} is near 1 without examining the inputs, and (iv) ranks features by leave-one-out retraining of an LSTM and keeps five. Our Phase 1 audit showed that (i) interacts badly with duplicated columns. <b>Problem.</b> Given a tabular dataset D with inputs X and a target pollutant y, and a set of duplicated columns, quantify (RQ1) the inflation of test {R2}, (RQ2) the ranking of models under leakage-free inputs, and (RQ3) the validity of leave-one-out feature selection. <b>Scope and assumptions.</b> We use the released pooled dataset only; random splits as in the base paper; targets CO, {O3} and {PM25} ({PM10} is identical to {PM25}, so results are the same)."))

S.append(p("IV. PROPOSED METHODOLOGY", H))
S.append(fig(f"{O}/fig_protocol.png", 17*cm, "Fig. 1. Evaluation protocol. New relative to the base paper: the duplicate-column detector, the three input settings, repeated splits with paired tests, de-duplication before importance, and validation-based subset selection."))
S.append(p(f"<b>1) Leakage audit and input settings.</b> For each target T we flag every column c with |r(c,T)| &ge; 0.999 or identical values as a <i>twin</i> of T. Setting <b>A</b> (paper-style) uses all 10 variables as inputs, including T. Setting <b>C</b> removes T but keeps its twin (available only for {PM25}). Setting <b>B</b> (leakage-free) removes T and all its twins. For importance analysis, redundant duplicate <i>inputs</i> are additionally collapsed (variant B'), keeping the first copy. Setting A corresponds to our Phase 1 re-implementation of the base paper."))
S.append(p(f"<b>2) Repeated evaluation.</b> For seeds s = 0..9 we draw a random 70/30 split, train each model and record test {R2} and RMSE (on min-max scaled data). Models are compared with the two-sided exact Wilcoxon signed-rank test on the paired per-seed {R2} values [16], [17]."))
S.append(p(f"<b>3) Importance.</b> For a fitted model f and held-out data (X, y), permutation importance of feature j is PI<sub>j</sub> = (1/K) &Sigma;<sub>k</sub> [ {R2}(f; X, y) &minus; {R2}(f; X<sup>&pi;<sub>k</sub>(j)</sup>, y) ], with K = 5 random permutations of column j. Drop-column importance (the base paper's method) is the change in test RMSE when the model is retrained without feature j. Reproducibility of a ranking is the mean pairwise Spearman correlation of importance vectors across the 10 splits."))
S.append(p(f"<b>4) Subset selection without test leakage.</b> Features are ranked by permutation importance on a 20% validation split taken <i>inside the training set</i>; the top-k features are used to retrain on the full training set and are evaluated on the untouched test set. We compare top-k subsets with the base paper's set ({PM25}, {PM10}, {NO2}, wind speed, humidity) in two forms: literal, and with the target and its duplicate removed (for PM<sub>2.5</sub> this removes both PM columns)."))

S.append(p("V. EXPERIMENTAL SETUP", H))
S += bl(["<b>Data.</b> RAW_DATA.csv from the base paper's supplementary material (15,687 &times; 10, already min-max scaled; see Table I). Targets: CO, O<sub>3</sub>, PM<sub>2.5</sub>.",
         "<b>Splits.</b> 10 random 70/30 splits (seeds 0-9) for every model; SVR uses seeds 0-4 only because of its cost. Learning curves use 5 seeds and training fractions from 1% to 100%.",
         "<b>Models (baselines).</b> Ridge (alpha = 1), KNN (k = 5), AdaBoost (50 estimators), SVR (RBF, defaults), MLP (64-32 hidden units, early stopping), Random Forest (100 trees), histogram gradient boosting (HistGB, defaults). The base paper's LSTM is not re-run here: with a window length of 1 (rows are unordered) it reduces to a gated feed-forward network; its Phase 1 leakage-free single-split scores were 0.531 (CO), 0.601 (O<sub>3</sub>) and 0.531 (PM<sub>2.5</sub>). No model is tuned, to keep comparisons fair.",
         "<b>Metrics.</b> Test R<super>2</super> and RMSE (scaled units), mean &plusmn; std over splits; fit time.",
         "<b>Importance.</b> HistGB for permutation and drop-column importance (fast enough for 10 splits &times; 2 variants &times; 3 targets); a 3-split Random Forest cross-check.",
         "<b>Environment.</b> Google Colab (Python 3.13, scikit-learn 1.6.1, run on CPU); total compute about half an hour. All results are produced by phase2/run_phase2.py and phase2/analyze.py (seeds fixed)."])
S.append(T_AUD)

S.append(p("VI. RESULTS AND EVALUATION", H))
S.append(p(f"<b>A. Score inflation (RQ1).</b> Table II and Fig. 2 show test {R2} in the three settings. In the paper-style setting A, Ridge, MLP and Random Forest all reach 0.999 to 1.000 for every target, so near-perfect scores require no deep or non-linear model: the answer is simply in the inputs. For {PM25}, setting C shows that keeping only the duplicate {PM10} is enough: Ridge, MLP and Random Forest still reach 1.000, gradient boosting 0.989, AdaBoost 0.978, KNN 0.907 and SVR 0.747. Under leakage-free inputs (B), {R2} falls to 0.597 &plusmn; 0.025 for CO (Random Forest), 0.756 &plusmn; 0.011 for {O3} (gradient boosting) and 0.672 &plusmn; 0.026 for {PM25} (Random Forest). Inflation ({R2} in A minus B) ranges from 0.229 (SVR, {O3}) to 0.879 (AdaBoost, {PM25}); for Random Forest it is 0.402 (CO), 0.246 ({O3}) and 0.328 ({PM25}); for Ridge 0.525, 0.437 and 0.529."))
S.append(T_MAIN)
S.append(fig(f"{O}/fig_main_r2.png", 17*cm, "Fig. 2. Test R<super>2</super> by input setting (mean &plusmn; std over 10 splits). Paper-style inputs give near-perfect scores for almost every model; leakage-free inputs give 0.1 to 0.76."))
S.append(p(f"<b>B. Model ranking under leakage-free inputs (RQ2).</b> Table III gives the paired tests. Random Forest is best for CO and {PM25} and gradient boosting for {O3}. For ten-split comparisons the smallest attainable two-sided p-value is 0.002, and it is reached against AdaBoost, KNN, MLP and Ridge for all three targets, i.e. the better model wins in all 10 paired splits. Gradient boosting versus Random Forest is not significant for {O3} (p = 0.065, mean difference 0.002) or {PM25} (p = 0.38, 0.003), but Random Forest is significantly better for CO (p = 0.002, 0.034). SVR was run on 5 splits, where p cannot go below 0.0625; the best model beat SVR in 5 of 5 splits for every target. AdaBoost with default depth-3 trees is also unstable on {PM25} ({R2} = 0.099 &plusmn; 0.100). Single-split results can mislead: the Phase 1 single split gave Random Forest 0.700 versus MLP 0.612 for {PM25} (margin 0.088), whereas over 10 splits the means are 0.672 &plusmn; 0.026 and 0.604 &plusmn; 0.024 (margin 0.068). Relative to the Phase 1 LSTM (single split), the MLP is equal for CO (0.528 &plusmn; 0.021 versus 0.531) and better for {O3} and {PM25}, so we find no evidence that the LSTM is superior on this file."))
S.append(T_WIL)
S.append(p(f"<b>C. Learning curves.</b> Fig. 3 shows HistGB {R2} versus training size. With the target in the inputs, only 109 training samples already give 0.92 for {O3}, and 2,745 samples give 0.96 for CO; the full training set (10,980) gives 0.973 (CO), 0.999 ({O3}) and 0.987 ({PM25}). Leakage-free curves start far lower (0.13, 0.54, 0.12 at 109 samples) and plateau at 0.567, 0.759 and 0.670; doubling data from 5,490 to 10,980 samples adds only 0.015 for CO. The leakage-free ceiling is therefore set by the information in the remaining inputs, not by sample size."))
S.append(fig(f"{O}/fig_learning_curve.png", 17*cm, "Fig. 3. Learning curves (HistGB, mean &plusmn; std over 5 splits). Paper-style inputs are learnable from a handful of samples; leakage-free inputs plateau at 0.57-0.76."))
S.append(p(f"<b>D. Importance and the duplicate problem (RQ3).</b> Fig. 4 shows leakage-free permutation importance. For CO the most important input is {PM25} (0.891 &plusmn; 0.047), followed by {O3} (0.167 &plusmn; 0.014). For {O3} the order is wind speed (0.270), temperature (0.234), humidity (0.168), {NO2} (0.105). For {PM25} (inputs without the PM columns) CO dominates (0.891 &plusmn; 0.067) followed by {O3} (0.167) and {SO2} (0.125); {NO2} and wind speed rank only 6th and 7th of 8. Table IV isolates the duplicate effect. In the CO model, leave-one-out retraining assigns {PM25} an importance of 0.0000 because its identical twin {PM10} is still available, although after collapsing the duplicate the same feature becomes the most important one (0.0099 &plusmn; 0.0012, about ten times any other feature). The permutation importance of the twin pair is also arbitrary: in our gradient-boosting model all credit went to {PM25} and none to {PM10}. Rankings obtained from de-duplicated inputs are reproducible: mean Spearman correlation across the ten splits is 0.856 (CO), 1.000 ({O3}) and 0.982 ({PM25}); on three splits, a Random Forest permutation ranking agrees with the HistGB ranking almost perfectly for {O3} and {PM25} (Spearman 0.98) and moderately for CO (0.71), and drop-column retraining agrees with permutation ranking at 0.64 (CO), 0.88 ({O3}) and 0.98 ({PM25})."))
S.append(fig(f"{O}/fig_importance.png", 17*cm, "Fig. 4. Permutation importance (decrease in R<super>2</super>, mean &plusmn; std over 10 splits) in the leakage-free setting."))
S.append(T_IMP)
S.append(p(f"<b>E. Feature subsets and the base paper's claim.</b> Table V and Fig. 5 compare subsets on held-out data. For {PM25}, the paper's literal five-feature set gives {R2} = 0.988 &plusmn; 0.004, but this set contains {PM25} itself and its twin {PM10}. Without the target and its twin the paper's set ({NO2}, wind speed, humidity) gives only 0.123 &plusmn; 0.019, whereas the three data-driven features (CO, {O3}, {SO2}) give 0.602 &plusmn; 0.025, four give 0.645 and all eight give 0.670 &plusmn; 0.023. For {O3}, the paper's set gives 0.652 versus 0.638 for data-driven top-3 (wind speed, temperature, humidity) and 0.756 for all eight inputs; for CO, 0.499 versus 0.505 (top-3) and 0.563. Reducing eight inputs to three costs 0.068 ({PM25}), 0.058 (CO) and 0.118 ({O3}) in {R2} while nearly halving HistGB fit time (e.g. 0.178 s versus 0.338 s for {PM25}); keeping five costs only 0.014, 0.024 and 0.034."))
S.append(fig(f"{O}/fig_subsets.png", 17*cm, "Fig. 5. Test R<super>2</super> of feature subsets (HistGB, 10 splits). Red: the paper's literal five-feature set, which for PM2.5 contains the target and its duplicate; gray: the same set with the target and its duplicate removed."))
S.append(T_SUB)

S.append(p("VII. DISCUSSION", H))
S.append(p(f"<b>What the numbers mean.</b> The near-perfect scores in the base paper's setting are explained by what the model is given, not by model quality: a linear model matches a neural network when the answer is among the inputs. This is consistent with the base paper's own observations that Random Forest reaches {R2} of about 0.999 for both PM targets with RMSE close to 0 (which the authors read as over-fitting) and that the {PM10} and {PM25} columns correlate at 1.0 (its Fig. 6). We cannot determine what the authors did internally: the CO and {O3} scores they report for classical models (for example CO {R2} between 0.095 and 0.668) resemble our leakage-free scores rather than our paper-style ones, which suggests that their CO and {O3} experiments may not have included the target as an input. This is a hypothesis, not a finding."))
S.append(p(f"<b>Model choice.</b> With honest inputs, tree ensembles are the most reliable models on this tabular data, and Random Forest and gradient boosting are close; this agrees with tabular benchmarks [11] and with the mixed evidence for LSTMs in air-quality work [5]. Simple models (Ridge, KNN) are clearly weaker once the shortcut is removed, which shows that non-linear structure exists (for example 0.756 versus 0.563 for {O3})."))
S.append(p("<b>Practical implications for sensor reduction.</b> The base paper motivates feature selection by cost savings from fewer sensors. Our results support that goal only in a qualified way: a data-driven subset can remove roughly half of the inputs for a modest accuracy loss, but the subset must be chosen on leakage-free, de-duplicated inputs with a validation protocol, and it differs by target (CO and PM<sub>2.5</sub> depend on other pollutants, whereas O<sub>3</sub> depends on meteorology). A single universal subset such as the paper's five features is not supported."))
S.append(p("<b>Recommended protocol.</b> (1) Run a duplicate/near-duplicate column check before modelling; (2) never include the target or its twin as an input; (3) report mean &plusmn; std over repeated splits with paired tests; (4) compute importance on de-duplicated inputs and verify rank stability; (5) select subsets on a validation split inside the training data."))

S.append(p("VIII. LIMITATIONS AND THREATS TO VALIDITY", H))
S += bl(["<b>Dataset.</b> The released file is pooled, pre-normalised, unordered and much smaller than the paper's described data (15,687 rows versus about 170,000 implied), with no station or time labels. We cannot test temporal or spatial generalisation [12], station-level results, or whether the original pipeline had the same duplicates; absolute scores here may differ from the paper's station models.",
         "<b>LSTM.</b> The LSTM was not re-run in Phase 2; the comparison with it relies on single-split Phase 1 numbers and a window length of 1. A fair LSTM test needs ordered data.",
         "<b>Models and tuning.</b> Default hyperparameters were used; tuned models could change absolute scores and possibly rankings between close models. SVR has only 5 splits, so its tests cannot reach p &lt; 0.05.",
         "<b>Importance method.</b> Importance and subset experiments use HistGB (Random Forest cross-checked on 3 splits); gradient boosting's tie-breaking among identical columns made the twin's credit arbitrary. Rankings are conditional on the model class [9].",
         "<b>Targets.</b> {PM10} was omitted because it equals {PM25}. Random splits on i.i.d. rows were used for comparability with the paper; they cannot expose autocorrelation leakage.".replace("{PM10}", "PM10").replace("{PM25}", "PM2.5"),
         "<b>Reporting.</b> Experiments were run once with fixed seeds in Google Colab; a re-run on a different machine and library version gave model and subset scores within 0.003 in R<super>2</super> and the same conclusions, but permutation-importance values changed by up to 0.011 and p-values of close comparisons can shift."])

S.append(p("IX. CONCLUSION AND FUTURE WORK", H))
S.append(p(f"On the released air-quality dataset of Neo et al. [1], near-perfect scores arise when the target or an identical copy is among the inputs; removing them lowers test {R2} by 0.23 to 0.88 and leaves Random Forest and gradient boosting as the best models (0.60 for CO, 0.76 for {O3}, 0.67 for {PM25}), without evidence that an LSTM is superior. The base paper's leave-one-out importance is blind to duplicated inputs, and its five-feature subset for {PM25} works only because it includes the target and its duplicate. We release a duplicate detector, a repeated-split protocol and a validation-based subset-selection procedure. Future work: repeat the study on station-level, time-ordered data with chronological and spatial splits; include tuned LSTM and gradient-boosting baselines; and evaluate conditional or grouped importance measures for correlated pollutants."))

S.append(p("REFERENCES", H))
refs = [
 "E. X. Neo, K. Hasikin, K. W. Lai, M. I. Mokhtar, M. M. Azizan, H. F. Hizaddin, S. A. Razak and Yanto, \"Artificial intelligence-assisted air quality monitoring for smart city management,\" <i>PeerJ Computer Science</i>, vol. 9, e1306, 2023. doi:10.7717/peerj-cs.1306.",
 "X. Gao and W. Li, \"A graph-based LSTM model for PM2.5 forecasting,\" <i>Atmospheric Pollution Research</i>, vol. 12, 101150, 2021.",
 "P.-Y. Kow, L.-C. Chang, C.-Y. Lin, C. C. K. Chou and F.-J. Chang, \"Deep neural networks for spatiotemporal PM2.5 forecasts based on atmospheric chemical transport model output and monitoring data,\" <i>Environmental Pollution</i>, vol. 306, 119348, 2022.",
 "J. Ma, Z. Yu, Y. Qu, J. Xu and Y. Cao, \"Application of the XGBoost machine learning method in PM2.5 prediction: a case study of Shanghai,\" <i>Aerosol and Air Quality Research</i>, vol. 20, pp. 128-138, 2020.",
 "L. Saheer, A. Bhasy, M. Maktabdar Oghaz and J. Zarrin, \"Data-driven framework for understanding and predicting air quality in urban areas,\" <i>Frontiers in Big Data</i>, vol. 5, 822573, 2022.",
 "S. Kaufman, S. Rosset, C. Perlich and O. Stitelman, \"Leakage in data mining: formulation, detection, and avoidance,\" <i>ACM Trans. Knowledge Discovery from Data</i>, vol. 6, no. 4, 2012.",
 "S. Kapoor and A. Narayanan, \"Leakage and the reproducibility crisis in machine-learning-based science,\" <i>Patterns</i>, vol. 4, no. 9, 100804, 2023.",
 "C. Strobl, A.-L. Boulesteix, A. Zeileis and T. Hothorn, \"Bias in random forest variable importance measures: illustrations, sources and a solution,\" <i>BMC Bioinformatics</i>, vol. 8, art. 25, 2007.",
 "A. Fisher, C. Rudin and F. Dominici, \"All models are wrong, but many are useful: learning a variable's importance by studying an entire class of prediction models simultaneously,\" <i>J. Machine Learning Research</i>, vol. 20, no. 177, 2019.",
 "N. M. Gazzaz, M. K. Yusoff, A. Z. Aris, H. Juahir and M. F. Ramli, \"Artificial neural network modeling of the water quality index for Kinta River (Malaysia) using water quality variables as predictors,\" <i>Marine Pollution Bulletin</i>, vol. 64, pp. 2409-2420, 2012.",
 "L. Grinsztajn, E. Oyallon and G. Varoquaux, \"Why do tree-based models still outperform deep learning on typical tabular data?\" in <i>Proc. NeurIPS Datasets and Benchmarks Track</i>, 2022.",
 "D. R. Roberts <i>et al.</i>, \"Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure,\" <i>Ecography</i>, vol. 40, no. 8, pp. 913-929, 2017.",
 "L. Breiman, \"Random forests,\" <i>Machine Learning</i>, vol. 45, no. 1, pp. 5-32, 2001.",
 "J. H. Friedman, \"Greedy function approximation: a gradient boosting machine,\" <i>Annals of Statistics</i>, vol. 29, no. 5, pp. 1189-1232, 2001.",
 "S. Hochreiter and J. Schmidhuber, \"Long short-term memory,\" <i>Neural Computation</i>, vol. 9, no. 8, pp. 1735-1780, 1997.",
 "J. Dem&scaron;ar, \"Statistical comparisons of classifiers over multiple data sets,\" <i>J. Machine Learning Research</i>, vol. 7, pp. 1-30, 2006.",
 "F. Wilcoxon, \"Individual comparisons by ranking methods,\" <i>Biometrics Bulletin</i>, vol. 1, no. 6, pp. 80-83, 1945.",
 "F. Pedregosa <i>et al.</i>, \"Scikit-learn: machine learning in Python,\" <i>J. Machine Learning Research</i>, vol. 12, pp. 2825-2830, 2011.",
 "N. Celis <i>et al.</i>, \"Design of an early alert system for PM2.5 through a stochastic method and machine learning models,\" <i>Environmental Science &amp; Policy</i>, vol. 127, pp. 241-252, 2022."]
for i, r in enumerate(refs, 1): S.append(Paragraph(f"[{i}] {r}", REF))

def foot(c, d):
    c.saveState(); c.setFont("Times-Roman", 8.5); c.setFillColor(colors.grey); c.drawCentredString(A4[0] / 2, 1.1 * cm, f"{d.page}"); c.restoreState()
doc = SimpleDocTemplate("Phase2_Conference_Paper.pdf", pagesize=A4, leftMargin=2*cm, rightMargin=2*cm, topMargin=1.8*cm, bottomMargin=1.8*cm,
                        title="Leakage-Aware Re-Evaluation of Machine-Learning Air-Quality Prediction", author="Shadab Ahad, Muhammad Hamid")
doc.build(S, onFirstPage=foot, onLaterPages=foot)
print("built")
