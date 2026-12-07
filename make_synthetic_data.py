"""PIPELINE-TEST ONLY. Generates fake hourly data with plausible ranges (loosely based on paper Table 2).
Results from this data MUST NOT be reported as reproduction of the paper."""
import numpy as np, pandas as pd
from pathlib import Path
rng = np.random.RandomState(0); Path("data/raw").mkdir(parents=True, exist_ok=True)
n = 24 * 365 * 2
t = pd.date_range("2014-01-01", periods=n, freq="h")
h = np.arange(n)
for st in ["Banting", "Petaling", "Klang", "ShahAlam"]:
    temp = 27 + 3*np.sin(2*np.pi*h/24 - 2) + rng.normal(0, .8, n)
    hum = np.clip(80 - 4*(temp-27) + rng.normal(0, 6, n), 20, 100)
    ws = np.abs(4 + rng.normal(0, 2, n)); wd = rng.uniform(0, 360, n)
    pm = np.zeros(n); pm[0] = 40
    for i in range(1, n): pm[i] = 0.9*pm[i-1] + 4 + rng.normal(0, 4) - 0.3*(ws[i]-4)
    pm25 = np.clip(pm, 8, None); pm10 = pm25*1.3 + rng.normal(0, 3, n)
    no2 = np.clip(0.02 + 0.0002*(pm25-40) + rng.normal(0, .004, n), 0, None)
    co = np.clip(0.8 + 0.01*(pm25-40) + rng.normal(0, .15, n), 0, None)
    o3 = np.clip(0.02 + 0.01*np.sin(2*np.pi*h/24 - 3) + 0.001*(temp-27) + rng.normal(0, .005, n), 0, None)
    so2 = np.clip(0.004 + rng.normal(0, .001, n), 0, None)
    df = pd.DataFrame(dict(datetime=t, **{"PM2.5": pm25, "PM10": pm10, "O3": o3, "CO": co, "SO2": so2, "NO2": no2,
        "WindSpeed": ws, "WindDirection": wd, "Humidity": hum, "Temperature": temp}))
    df.loc[rng.choice(n, 300, replace=False), "CO"] = np.nan          # exercise interpolation
    df.to_csv(f"data/raw/{st}.csv", index=False)
print("Synthetic data written to data/raw/ (TEST ONLY)")
