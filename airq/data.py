import numpy as np, pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from . import config as cfg
from .config import ALIASES, SEED, TEST_SIZE, WINDOW

def _canon(col):
    c = col.strip(" []").lower()
    for k, al in ALIASES.items():
        if c == k.lower() or c in al:
            return k
    return col

def load_station(name, raw_dir="data/raw"):
    p = Path(raw_dir) / f"{name}.csv"
    if not p.exists():
        raise FileNotFoundError(f"{p} not found. Put the DoE Malaysia CSVs in data/raw/ (see README) "
                                f"or run `python make_synthetic_data.py` for a pipeline test.")
    df = pd.read_csv(p)
    df.columns = [_canon(c) for c in df.columns]
    missing = [f for f in cfg.FEATURES if f not in df.columns]
    if missing:
        raise ValueError(f"{p}: missing columns {missing}. Found {list(df.columns)}")
    if "datetime" in df.columns:
        df["datetime"] = pd.to_datetime(df["datetime"], errors="coerce")
        df = df.sort_values("datetime").set_index("datetime")
    return df[cfg.FEATURES].apply(pd.to_numeric, errors="coerce")

def preprocess(df):
    """Paper: filter -> interpolation imputation -> min-max normalisation (inputs and outputs)."""
    n_missing = int(df.isna().sum().sum())
    df = df.interpolate(method="linear", limit_direction="both").dropna()
    lo, hi = df.min(), df.max()
    scaled = (df - lo) / (hi - lo).replace(0, 1)
    return scaled, {"n_rows": len(df), "n_missing_filled": n_missing}

def make_windows(arr, window):
    """X[i] = arr[i-window+1 .. i], aligned with the target at time i."""
    idx = np.arange(window - 1, len(arr))
    return np.stack([arr[i - window + 1:i + 1] for i in idx]), idx

def build_xy(scaled, target, window=None, include_target=True, split="random", seed=SEED, features=None):
    """
    include_target=True  -> faithful to paper ("input parameters include ALL pollutant markers").
    include_target=False -> leakage-free variant (critical analysis).
    split='random'       -> paper's 70/30 random split; 'chrono' -> time-ordered split (diagnostic).
    Returns flat last-step features (classical models) and 24-step windows (LSTM).
    """
    window = window or cfg.WINDOW
    pool = features or cfg.FEATURES
    drop = {target}
    if target in ("PM2.5", "PM10"):          # PM10/PM2.5 are identical in the released RAW_DATA.csv (see audit_data.py)
        drop = {"PM2.5", "PM10"}
    feats = [f for f in pool if include_target or f not in drop]
    arr = scaled[feats].values.astype("float32")
    y_all = scaled[target].values.astype("float32")
    Xw, idx = make_windows(arr, window)
    y = y_all[idx]; Xf = Xw[:, -1, :]
    if split == "random":
        tr, te = train_test_split(np.arange(len(y)), test_size=TEST_SIZE, random_state=seed, shuffle=True)
    else:
        cut = int(len(y) * (1 - TEST_SIZE)); tr, te = np.arange(cut), np.arange(cut, len(y))
    return dict(feats=feats, Xw_tr=Xw[tr], Xw_te=Xw[te], Xf_tr=Xf[tr], Xf_te=Xf[te], y_tr=y[tr], y_te=y[te])
