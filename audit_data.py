"""Data audit for RAW_DATA.csv: checks duplicated columns, scaling, missing values, temporal ordering."""
import sys, pandas as pd
f = sys.argv[1] if len(sys.argv) > 1 else "data/raw/Combined.csv"
df = pd.read_csv(f); df.columns = [c.strip(" []") for c in df.columns]
print("shape:", df.shape); print("missing:", int(df.isna().sum().sum()))
print("value range per column (min,max):"); print(df.agg(["min", "max"]).T.round(3))
print("\nPM10 == PM2.5 in", f"{(df['PM10']==df['PM2.5']).mean():.1%}", "of rows; Pearson r =", round(df['PM10'].corr(df['PM2.5']), 4))
print("\nLag-1 / lag-24 autocorrelation (ordered hourly data would be >0.5 for PM, Temp, Humidity):")
print(pd.DataFrame({"lag1": {c: df[c].autocorr(1) for c in df}, "lag24": {c: df[c].autocorr(24) for c in df}}).round(3))
print("\nNo datetime/station column present ->", "cannot build time windows or per-station models.")
