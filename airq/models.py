import time, numpy as np
from sklearn.ensemble import AdaBoostRegressor, RandomForestRegressor
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_squared_error, r2_score
from .config import *
from . import config as cfg

def metrics(y, p):
    return dict(R2=float(r2_score(y, p)), RMSE=float(np.sqrt(mean_squared_error(y, p))),
                R=float(np.corrcoef(y, p)[0, 1]) if np.std(p) > 0 else float("nan"))

def classical_models():
    return {
        "AdaBoost": AdaBoostRegressor(n_estimators=ADA_ESTIMATORS, random_state=SEED),
        "RandomForest": RandomForestRegressor(n_estimators=RF_TREES, random_state=SEED, n_jobs=-1),
        "MLP": MLPRegressor(hidden_layer_sizes=MLP_HIDDEN, max_iter=200, early_stopping=True, random_state=SEED),
        "SVR": SVR(),
        "KNN": KNeighborsRegressor(n_neighbors=KNN_K),
    }

def run_classical(d):
    out = {}
    for name, m in classical_models().items():
        Xtr, ytr = d["Xf_tr"], d["y_tr"]
        if name == "SVR" and len(ytr) > SVR_MAX_TRAIN:
            sel = np.random.RandomState(SEED).choice(len(ytr), SVR_MAX_TRAIN, replace=False)
            Xtr, ytr = Xtr[sel], ytr[sel]
        t = time.time(); m.fit(Xtr, ytr); ft = time.time() - t
        t = time.time(); p = m.predict(d["Xf_te"]); pt = time.time() - t
        out[name] = {**metrics(d["y_te"], p), "train_s": ft, "test_s": pt}
    return out

def run_lstm(d, units=LSTM_UNITS, verbose=0):
    import os; os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    import tensorflow as tf
    tf.keras.utils.set_random_seed(SEED)
    n_feat = d["Xw_tr"].shape[2]
    model = tf.keras.Sequential([tf.keras.layers.Input((cfg.WINDOW, n_feat)),
                                 tf.keras.layers.LSTM(units), tf.keras.layers.Dense(1)])
    model.compile(optimizer=tf.keras.optimizers.Adam(LSTM["lr"]), loss="mse")   # [PAPER] MSE, lr 0.001
    es = tf.keras.callbacks.EarlyStopping(patience=LSTM["patience"], restore_best_weights=True)
    t = time.time()
    model.fit(d["Xw_tr"], d["y_tr"], epochs=LSTM["epochs"], batch_size=LSTM["batch_size"],
              validation_split=0.1, callbacks=[es], verbose=verbose)
    ft = time.time() - t
    t = time.time(); p = model.predict(d["Xw_te"], verbose=0).ravel(); pt = time.time() - t
    return {**metrics(d["y_te"], p), "train_s": ft, "test_s": pt}, p
