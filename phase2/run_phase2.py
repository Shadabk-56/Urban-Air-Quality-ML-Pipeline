"""Phase 2 experiments. Usage: python phase2/run_phase2.py --exp main|importance|curve|all [--seeds 10] [--out outputs_phase2]"""
import argparse, time, sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.ensemble import AdaBoostRegressor, RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.svm import SVR
from sklearn.inspection import permutation_importance
from sklearn.metrics import r2_score, mean_squared_error
from airq.data import load_station, preprocess
from airq import config as cfg
from phase2.leakage import leak_free_features, dedup_features

TARGETS = ["CO", "O3", "PM2.5"]            # PM10 is identical to PM2.5 in this file (verified by the leakage detector)
PAPER5 = ["PM2.5", "PM10", "NO2", "WindSpeed", "Humidity"]   # features selected by the base paper

def make_models(seed):
    return {"Ridge": Ridge(), "KNN": KNeighborsRegressor(5),
            "AdaBoost": AdaBoostRegressor(n_estimators=50, random_state=seed),
            "RandomForest": RandomForestRegressor(100, random_state=seed),
            "GradBoost": HistGradientBoostingRegressor(random_state=seed),
            "MLP": MLPRegressor(hidden_layer_sizes=(64, 32), early_stopping=True, max_iter=200, random_state=seed),
            "SVR": SVR()}

def score(y, p):
    return r2_score(y, p), float(np.sqrt(mean_squared_error(y, p)))

def settings(df, target):
    allf = cfg.FEATURES
    free, twins = leak_free_features(df, target, allf)
    s = {"A_paper_style": allf, "B_leakage_free": free}
    if twins: s["C_twin_only"] = [f for f in allf if f != target]       # target removed, duplicate twin kept
    return s, twins

def exp_main(df, seeds, out, targets=None, only=None):
    for target in (targets or TARGETS):
        sets, _ = settings(df, target)
        for sname, feats in sets.items():
            if only and sname not in only: continue
            rows = []
            X, y = df[feats].values, df[target].values
            for seed in range(seeds):
                Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=cfg.TEST_SIZE, random_state=seed)
                for mname, m in make_models(seed).items():
                    if mname == "SVR" and seed >= 5: continue            # SVR is slow: 5 seeds only
                    t = time.time(); m.fit(Xtr, ytr); ft = time.time() - t
                    r2, rmse = score(yte, m.predict(Xte))
                    rows.append(dict(target=target, setting=sname, model=mname, seed=seed, R2=r2, RMSE=rmse, fit_s=ft))
            pd.DataFrame(rows).to_csv(f"{out}/main_{target}_{sname}.csv", index=False); print("main", target, sname, flush=True)

def exp_importance(df, seeds, out, targets=None):
    for target in (targets or TARGETS):
        imp, sub = [], []
        free0, _ = leak_free_features(df, target, cfg.FEATURES)
        for variant, free in [("naive", free0), ("dedup", dedup_features(df, free0))]:
            X, y = df[free].values, df[target].values
            for seed in range(seeds):
                Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=cfg.TEST_SIZE, random_state=seed)
                # importance on the held-out test set: HistGB permutation (+ small RF cross-check) and HistGB drop-column retraining
                base = HistGradientBoostingRegressor(random_state=seed).fit(Xtr, ytr)
                pi = permutation_importance(base, Xte, yte, n_repeats=5, random_state=seed, scoring="r2").importances_mean
                if seed < 3:   # cross-check with a different model family (small RF, 3 seeds)
                    rf = RandomForestRegressor(50, random_state=seed).fit(Xtr, ytr)
                    pr = permutation_importance(rf, Xte, yte, n_repeats=3, random_state=seed, scoring="r2").importances_mean
                else:
                    pr = [np.nan] * len(free)
                b_r2, b_rmse = score(yte, base.predict(Xte))
                for j, f in enumerate(free):
                    keep = [k for k in range(len(free)) if k != j]
                    h = HistGradientBoostingRegressor(random_state=seed).fit(Xtr[:, keep], ytr)
                    r2, rm = score(yte, h.predict(Xte[:, keep]))
                    imp.append(dict(target=target, variant=variant, seed=seed, feature=f, perm_drop_R2=pi[j], rf_perm_drop_R2=pr[j], dropcol_dRMSE=rm - b_rmse, dropcol_dR2=b_r2 - r2))
                # subset selection without test leakage: rank on a validation split of the TRAINING set only
                Xa, Xv, ya, yv = train_test_split(Xtr, ytr, test_size=0.2, random_state=seed)
                rf2 = HistGradientBoostingRegressor(random_state=seed).fit(Xa, ya)
                pv = permutation_importance(rf2, Xv, yv, n_repeats=5, random_state=seed, scoring="r2").importances_mean
                rank = [free[i] for i in np.argsort(-pv)]
                subsets = {"all_features": free, "top3": rank[:3], "top4": rank[:4], "top5": rank[:5],
                           "paper5_minus_PM": [f for f in PAPER5 if f in free], "paper5_literal": list(PAPER5)}
                for sname, feats in subsets.items():
                    Xs = df[feats].values; a_, b_, c_, d_ = train_test_split(Xs, y, test_size=cfg.TEST_SIZE, random_state=seed)
                    t = time.time(); h = HistGradientBoostingRegressor(random_state=seed).fit(a_, c_); ft = time.time() - t
                    r2, rm = score(d_, h.predict(b_))
                    sub.append(dict(target=target, variant=variant, seed=seed, subset=sname, n_features=len(feats), features="|".join(feats), R2=r2, RMSE=rm, fit_s=ft))
        pd.DataFrame(imp).to_csv(f"{out}/importance_{target}.csv", index=False); pd.DataFrame(sub).to_csv(f"{out}/subsets_{target}.csv", index=False)
        print("importance", target, flush=True)

def exp_curve(df, seeds, out, targets=None):
    for target in (targets or TARGETS):
        rows = []
        sets, _ = settings(df, target)
        for sname in ["A_paper_style", "B_leakage_free"]:
            X, y = df[sets[sname]].values, df[target].values
            for seed in range(seeds):
                Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=cfg.TEST_SIZE, random_state=seed)
                rng = np.random.RandomState(seed)
                for frac in [0.01, 0.02, 0.05, 0.1, 0.25, 0.5, 1.0]:
                    idx = rng.choice(len(ytr), max(30, int(frac * len(ytr))), replace=False)
                    h = HistGradientBoostingRegressor(random_state=seed).fit(Xtr[idx], ytr[idx])
                    r2, rm = score(yte, h.predict(Xte)); rows.append(dict(target=target, setting=sname, frac=frac, n_train=len(idx), seed=seed, R2=r2, RMSE=rm))
        pd.DataFrame(rows).to_csv(f"{out}/learning_curve_{target}.csv", index=False); print("curve", target, flush=True)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--exp", default="all"); ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--targets", nargs="*", default=None); ap.add_argument("--settings", nargs="*", default=None); ap.add_argument("--data", default="Combined"); ap.add_argument("--raw-dir", default="data/raw"); ap.add_argument("--out", default="outputs_phase2")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    df, _ = preprocess(load_station(a.data, a.raw_dir))
    from phase2.leakage import find_duplicate_columns
    pd.DataFrame(find_duplicate_columns(df), columns=["col_a", "col_b", "abs_r", "exact_duplicate"]).to_csv(f"{a.out}/leakage_audit.csv", index=False)
    if a.exp in ("importance", "all"): exp_importance(df, a.seeds, a.out, a.targets)
    if a.exp in ("curve", "all"): exp_curve(df, min(a.seeds, 5), a.out, a.targets)
    if a.exp in ("main", "all"): exp_main(df, a.seeds, a.out, a.targets, a.settings)
