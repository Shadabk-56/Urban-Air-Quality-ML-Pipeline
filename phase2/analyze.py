"""Builds tables + figures from outputs_phase2/*.csv. Usage: python phase2/analyze.py [--out outputs_phase2]"""
import argparse, json, os, glob
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon

ap = argparse.ArgumentParser(); ap.add_argument("--out", default="outputs_phase2"); a = ap.parse_args(); O = a.out
res = {}
rd = lambda pat: pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{O}/{pat}"))], ignore_index=True)
m = rd("main_*.csv"); m.to_csv(f"{O}/merged_main_results.csv", index=False)
agg = m.groupby(["target", "setting", "model"]).agg(R2_mean=("R2", "mean"), R2_std=("R2", "std"), RMSE_mean=("RMSE", "mean"), RMSE_std=("RMSE", "std"), n=("seed", "count"), fit_s=("fit_s", "mean")).reset_index()
agg.to_csv(f"{O}/table_main_summary.csv", index=False)
# paired Wilcoxon: best model vs every other model, leakage-free, per target (same seeds)
rows = []
for t in m.target.unique():
    d = m[(m.target == t) & (m.setting == "B_leakage_free")]
    piv = d.pivot(index="seed", columns="model", values="R2")
    best = piv.mean().idxmax()
    for o in piv.columns:
        if o == best: continue
        pair = piv[[best, o]].dropna()
        diff = (pair[best] - pair[o])
        p = wilcoxon(diff).pvalue if len(pair) >= 5 and (diff != 0).any() else np.nan
        rows.append(dict(target=t, best=best, other=o, n_pairs=len(pair), mean_diff_R2=diff.mean(), wilcoxon_p=p))
pd.DataFrame(rows).to_csv(f"{O}/table_wilcoxon.csv", index=False)
# inflation = R2(A) - R2(B)
inf = agg.pivot_table(index=["target", "model"], columns="setting", values="R2_mean").reset_index()
inf["inflation"] = inf["A_paper_style"] - inf["B_leakage_free"]; inf.to_csv(f"{O}/table_inflation.csv", index=False)

# Fig 1: R2 by setting
models = ["Ridge", "KNN", "AdaBoost", "SVR", "MLP", "GradBoost", "RandomForest"]
fig, ax = plt.subplots(1, 3, figsize=(10.5, 3.1), sharey=True)
SET = [("A_paper_style", "#c0392b", "A: paper-style (target in inputs)"), ("C_twin_only", "#e67e22", "C: target removed, twin kept"), ("B_leakage_free", "#2c7fb8", "B: leakage-free")]
for i, t in enumerate(["CO", "O3", "PM2.5"]):
    present = [x for x in SET if not agg[(agg.target == t) & (agg.setting == x[0])].empty]
    w = 0.8 / len(present)
    for k, (s_, c, lab) in enumerate(present):
        d = agg[(agg.target == t) & (agg.setting == s_)].set_index("model").reindex(models)
        ax[i].bar(np.arange(len(models)) + (k - (len(present) - 1) / 2) * w, d.R2_mean, w, yerr=d.R2_std, color=c, label=lab, capsize=1.5)
    ax[i].set_title(t); ax[i].set_xticks(range(len(models))); ax[i].set_xticklabels(models, rotation=60, fontsize=7); ax[i].set_ylim(0, 1.05)
ax[0].set_ylabel("Test $R^2$ (mean $\\pm$ std)"); ax[2].legend(fontsize=6, loc="lower left"); plt.tight_layout(); plt.savefig(f"{O}/fig_main_r2.png", dpi=200); plt.close()

# importance
imp = rd("importance_*.csv")
ia = imp.groupby(["target", "variant", "feature"]).agg(perm=("perm_drop_R2", "mean"), perm_sd=("perm_drop_R2", "std"), dRMSE=("dropcol_dRMSE", "mean"), dRMSE_sd=("dropcol_dRMSE", "std")).reset_index()
ia.to_csv(f"{O}/table_importance.csv", index=False)
fig, ax = plt.subplots(1, 3, figsize=(10.5, 3.0))
for i, t in enumerate(["CO", "O3", "PM2.5"]):
    d = ia[(ia.target == t) & (ia.variant == "naive")].sort_values("perm")
    ax[i].barh(d.feature, d.perm, xerr=d.perm_sd, color="#2c7fb8", capsize=1.5); ax[i].set_title(f"{t} (leakage-free inputs)"); ax[i].tick_params(labelsize=7)
    ax[i].set_xlabel("Permutation importance ($\\Delta R^2$)", fontsize=8)
plt.tight_layout(); plt.savefig(f"{O}/fig_importance.png", dpi=200); plt.close()
# rank stability (Spearman between seeds)
stab = []
for t in imp.target.unique():
    for v in ["naive", "dedup"]:
        d = imp[(imp.target == t) & (imp.variant == v)].pivot(index="feature", columns="seed", values="perm_drop_R2")
        c = d.corr(method="spearman").values; stab.append(dict(target=t, variant=v, mean_spearman=float(c[np.triu_indices_from(c, 1)].mean())))
pd.DataFrame(stab).to_csv(f"{O}/table_rank_stability.csv", index=False)

# subsets
sub = rd("subsets_*.csv")
sa = sub.groupby(["target", "variant", "subset"]).agg(R2_mean=("R2", "mean"), R2_std=("R2", "std"), RMSE_mean=("RMSE", "mean"), n_features=("n_features", "first"), fit_s=("fit_s", "mean"), features=("features", "first")).reset_index()
sa.to_csv(f"{O}/table_subsets.csv", index=False)
order = ["all_features", "top5", "top4", "top3", "paper5_minus_PM", "paper5_literal"]
labels = ["all\ninputs", "top-5", "top-4", "top-3", "paper's 5\n(target &\ntwin out)", "paper's 5\n(literal)"]
fig, ax = plt.subplots(1, 3, figsize=(10.5, 3.0), sharey=True)
for i, t in enumerate(["CO", "O3", "PM2.5"]):
    d = sa[(sa.target == t) & (sa.variant == "dedup")].set_index("subset").reindex(order)
    cols = ["#2c7fb8"] * 4 + ["#7f8c8d", "#c0392b"]
    ax[i].bar(range(len(order)), d.R2_mean, 0.6, yerr=d.R2_std, color=cols, capsize=1.5)
    for k, v in enumerate(d.R2_mean): ax[i].text(k, v + 0.03, f"{v:.2f}", ha="center", fontsize=6.5)
    ax[i].set_title(t); ax[i].set_xticks(range(len(order))); ax[i].set_xticklabels(labels, fontsize=6.5); ax[i].set_ylim(0, 1.12); ax[i].set_xlabel("top-k = data-driven selection", fontsize=7)
ax[0].set_ylabel("Test $R^2$ (HistGB, mean $\\pm$ std)"); plt.tight_layout(); plt.savefig(f"{O}/fig_subsets.png", dpi=200); plt.close()

# learning curve
lc = rd("learning_curve_*.csv"); la = lc.groupby(["target", "setting", "n_train"]).R2.agg(["mean", "std"]).reset_index()
fig, ax = plt.subplots(1, 3, figsize=(10.5, 2.8), sharey=True)
for i, t in enumerate(["CO", "O3", "PM2.5"]):
    for s, c, lab in [("A_paper_style", "#c0392b", "A: paper-style"), ("B_leakage_free", "#2c7fb8", "B: leakage-free")]:
        d = la[(la.target == t) & (la.setting == s)]; ax[i].errorbar(d.n_train, d["mean"], d["std"], color=c, marker="o", ms=3, label=lab, capsize=1.5)
    ax[i].set_xscale("log"); ax[i].set_title(t); ax[i].set_xlabel("training samples")
ax[0].set_ylabel("Test $R^2$"); ax[0].legend(fontsize=7); plt.tight_layout(); plt.savefig(f"{O}/fig_learning_curve.png", dpi=200); plt.close()
print("analysis done")
