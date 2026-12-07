"""Leave-one-out sensitivity analysis (paper Fig. 8 / Table 8): PM2.5 target, LSTM.
Importance = degradation when a feature is removed (dRMSE, dR2 vs. the full-feature baseline)."""
import pandas as pd
from . import config as cfg
from .data import build_xy
from .models import run_lstm

def leave_one_out(scaled, target="PM2.5", include_target=True, units=cfg.LSTM_UNITS):
    base, _ = run_lstm(build_xy(scaled, target, include_target=include_target), units)
    rows = [dict(removed="(none - baseline)", R=base["R"], R2=base["R2"], RMSE=base["RMSE"], dRMSE=0.0, dR2=0.0)]
    for f in cfg.FEATURES:
        if not include_target and f in (target, "PM2.5", "PM10") and target in ("PM2.5","PM10") and f != "PM2.5" or (not include_target and f == target):
            continue
        keep = [c for c in cfg.FEATURES if c != f]
        d = build_xy(scaled, target, include_target=include_target, features=keep)
        m, _ = run_lstm(d, units)
        rows.append(dict(removed=f, R=m["R"], R2=m["R2"], RMSE=m["RMSE"],
                         dRMSE=m["RMSE"] - base["RMSE"], dR2=base["R2"] - m["R2"]))
    return pd.DataFrame(rows).sort_values("dRMSE", ascending=False)
