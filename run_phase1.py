"""Phase 1 driver: python run_phase1.py [--stations Banting ...] [--skip-lstm] [--sensitivity] [--raw-dir data/raw]"""
import argparse, json
from pathlib import Path
import pandas as pd, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns
from airq.config import *
import airq.config
from airq.data import load_station, preprocess, build_xy
from airq.models import run_classical, run_lstm

ap = argparse.ArgumentParser()
ap.add_argument("--stations", nargs="+", default=STATIONS)
ap.add_argument("--raw-dir", default="data/raw")
ap.add_argument("--out", default="outputs")
ap.add_argument("--window", type=int, default=24, help="LSTM window; use 1 for RAW_DATA.csv (rows are shuffled, no time order)")
ap.add_argument("--skip-lstm", action="store_true")
ap.add_argument("--sensitivity", action="store_true", help="leave-one-out PM2.5 analysis (slow: 11 LSTM fits/station)")
ap.add_argument("--no-target-input", action="store_true",
                help="leakage-free variant: remove the target pollutant from the inputs (NOT the paper's setting)")
a = ap.parse_args()
import airq.config as _c; _c.WINDOW = a.window
out = Path(a.out); out.mkdir(exist_ok=True, parents=True)
tag = "noleak" if a.no_target_input else "paper"

rows = []
for st in a.stations:
    print(f"=== {st} ===")
    raw = load_station(st, a.raw_dir)
    desc = raw.describe().T[["min", "max", "mean", "50%", "std"]]          # compare with paper Table 2
    desc.to_csv(out / f"{st}_descriptive_stats.csv")
    scaled, info = preprocess(raw); print(info)
    corr = scaled.corr(method="pearson")                                    # paper Fig. 6
    plt.figure(figsize=(8, 6.5)); sns.heatmap(corr, annot=True, fmt=".2f", cmap="Blues", vmin=-1, vmax=1)
    plt.title(f"Pearson correlation - {st}"); plt.tight_layout(); plt.savefig(out / f"{st}_correlation.png", dpi=150); plt.close()
    for tgt in TARGETS:
        d = build_xy(scaled, tgt, include_target=not a.no_target_input)
        res = run_classical(d)
        if not a.skip_lstm:
            res["LSTM"], pred = run_lstm(d)
            if tgt == "PM2.5":                                              # paper Fig. 9
                plt.figure(figsize=(5, 5)); plt.scatter(pred, d["y_te"], s=3, alpha=.4)
                plt.plot([0, 1], [0, 1], "r"); plt.xlabel("Predicted (scaled)"); plt.ylabel("Observed (scaled)")
                plt.title(f"PM2.5 LSTM - {st} (R2={res['LSTM']['R2']:.3f})"); plt.tight_layout()
                plt.savefig(out / f"{st}_pm25_lstm_scatter.png", dpi=150); plt.close()
        for m, r in res.items():
            rows.append(dict(station=st, target=tgt, model=m, **r)); print(f"{tgt:6s} {m:13s} R2={r['R2']:.3f} RMSE={r['RMSE']:.4f}")
    if a.sensitivity and not a.skip_lstm:
        from airq.sensitivity import leave_one_out
        leave_one_out(scaled, include_target=not a.no_target_input).to_csv(out / f"{st}_sensitivity_{tag}.csv", index=False)

df = pd.DataFrame(rows); df.to_csv(out / f"results_long_{tag}.csv", index=False)
# Table in the same layout as paper Table 7 (R2 and RMSE per model x station x target)
piv = df.pivot_table(index="model", columns=["station", "target"], values=["R2", "RMSE"]).round(3)
piv.to_csv(out / f"table7_replica_{tag}.csv")
json.dump(dict(seed=SEED, args=vars(a)), open(out / f"run_meta_{tag}.json", "w"), indent=2)
print("\nSaved to", out)
