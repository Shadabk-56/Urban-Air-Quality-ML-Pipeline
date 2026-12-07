"""Central configuration. Values marked [PAPER] are taken from Neo et al. (2023, PeerJ CS 9:e1306)."""
SEED = 42                                   # fixed for reproducibility (paper gives none)
STATIONS = ["Banting", "Petaling", "Klang", "ShahAlam"]          # [PAPER]
FEATURES = ["PM2.5", "PM10", "O3", "CO", "SO2", "NO2",
            "WindSpeed", "WindDirection", "Humidity", "Temperature"]  # [PAPER] 10 inputs
TARGETS = ["CO", "O3", "PM10", "PM2.5"]                         # [PAPER] Table 7
TEST_SIZE = 0.30                                                # [PAPER] 70/30 random split
WINDOW = 24                                                     # [PAPER] Table 6
LSTM = dict(epochs=20, patience=5, batch_size=32, lr=1e-3)      # [PAPER] Table 6 (units/layers NOT given)
LSTM_UNITS = 64                                                 # ASSUMPTION: not stated in paper
# Classical models: paper does not report hyperparameters -> light settings (ASSUMPTION)
KNN_K = 5
RF_TREES = 100
ADA_ESTIMATORS = 50
MLP_HIDDEN = (64, 32)
SVR_MAX_TRAIN = 20000   # SVR is O(n^2); subsample training rows (documented deviation)

# Column-name aliases so different CSV exports can be mapped to FEATURES
ALIASES = {
    "PM2.5": ["pm2.5", "pm25", "pm2_5", "pm 2.5"], "PM10": ["pm10", "pm 10"],
    "O3": ["o3", "ozone"], "CO": ["co"], "SO2": ["so2", "so"], "NO2": ["no2"],
    "WindSpeed": ["windspeed", "wind speed", "ws", "wind_speed"],
    "WindDirection": ["winddirection", "wind direction", "wd", "wind_direction"],
    "Humidity": ["humidity", "hum", "rh"], "Temperature": ["temperature", "temp"],
    "datetime": ["datetime", "date", "timestamp", "time", "date_time"],
}
