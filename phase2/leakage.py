"""Automatic detection of duplicated / target-identical columns (leakage guard)."""
import numpy as np, pandas as pd

def find_duplicate_columns(df, r_thresh=0.999):
    cols, c, out = list(df.columns), df.corr().abs(), []
    for i, a in enumerate(cols):
        for b in cols[i + 1:]:
            exact = bool(np.allclose(df[a].values, df[b].values, atol=1e-12))
            if exact or c.loc[a, b] >= r_thresh:
                out.append((a, b, float(c.loc[a, b]), exact))
    return out

def leak_free_features(df, target, features, r_thresh=0.999):
    """Remove the target itself and every column that duplicates it."""
    drop = {target}
    for a, b, _, _ in find_duplicate_columns(df[features], r_thresh):
        if a == target: drop.add(b)
        if b == target: drop.add(a)
    return [f for f in features if f not in drop], sorted(drop - {target})

def dedup_features(df, features, r_thresh=0.999):
    """Collapse redundant duplicate input columns (keep the first of each duplicate pair)."""
    drop = {b for a, b, _, _ in find_duplicate_columns(df[features], r_thresh)}
    return [f for f in features if f not in drop]
