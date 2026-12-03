import numpy as np
import pandas as pd
import yfinance as yf
import torch
import joblib
import os

from sklearn.preprocessing import StandardScaler
from torch.utils.data import Dataset


# ─────────────────────────────────────────────
# FETCH DATA
# ─────────────────────────────────────────────

def fetch_data(symbol):
    df = yf.download(symbol + ".NS", period="10y", interval="1d")

    if df is None or len(df) == 0:
        raise ValueError(f"No data for {symbol}")

    return df.reset_index()


# ─────────────────────────────────────────────
# FEATURES
# ─────────────────────────────────────────────

def add_features(df):
    df.columns = [col[0] if isinstance(col, tuple) else col for col in df.columns]

    df["return"] = df["Close"].pct_change(fill_method=None)

    df["ma5"] = df["Close"].rolling(5).mean()
    df["ma10"] = df["Close"].rolling(10).mean()

    df["volatility"] = df["return"].rolling(10).std()

    # RSI
    delta = df["Close"].diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / (loss + 1e-6)
    df["rsi"] = 100 - (100 / (1 + rs))

    # EXTRA FEATURES
    df["momentum_3"] = df["Close"] - df["Close"].shift(3)
    df["momentum_7"] = df["Close"] - df["Close"].shift(7)

    df["vol_ma5"] = df["Volume"].rolling(5).mean()

    # 🔥 FIX (IMPORTANT)
    df["vol_spike"] = df["Volume"].astype(float) / (df["vol_ma5"].astype(float) + 1e-6)

    df["range"] = df["High"] - df["Low"]

    df["trend_strength"] = df["ma5"] - df["ma10"]

    return df


# ─────────────────────────────────────────────
# TARGETS
# ─────────────────────────────────────────────

def add_targets(df):

    horizons = [1, 5, 10, 30]

    for h in horizons:
        df[f"ret_{h}"] = (df["Close"].shift(-h) - df["Close"]) / df["Close"]

        df[f"trend_{h}"] = np.where(
            df[f"ret_{h}"] > 0.01, 2,
            np.where(df[f"ret_{h}"] < -0.01, 0, 1)
        )

    return df.dropna()


# ─────────────────────────────────────────────
# DATASET CLASS
# ─────────────────────────────────────────────

class StockSequenceDataset(Dataset):

    def __init__(self, X, S, y_price, y_trend):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.S = torch.tensor(S, dtype=torch.float32)
        self.y_price = torch.tensor(y_price, dtype=torch.float32)
        self.y_trend = torch.tensor(y_trend, dtype=torch.long)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.S[idx], self.y_price[idx], self.y_trend[idx]


# ─────────────────────────────────────────────
# BUILD DATASETS
# ─────────────────────────────────────────────

def build_datasets(company, sentiment_series=None):

    df = fetch_data(company)
    df = add_features(df)
    df = add_targets(df)

    features = [
        "Close",
        "ma5",
        "ma10",
        "volatility",
        "rsi",
        "momentum_3",
        "momentum_7",
        "vol_spike",
        "range",
        "trend_strength"
    ]

    X = df[features].values

    horizons = [1, 5, 10, 30]

    y_price = np.stack([df[f"ret_{h}"].values for h in horizons], axis=1)
    y_trend = np.stack([df[f"trend_{h}"].values for h in horizons], axis=1)

    # SCALING
    scaler_X = StandardScaler()
    X = scaler_X.fit_transform(X)

    scaler_y = StandardScaler()
    y_price = scaler_y.fit_transform(y_price)

    # 🔥 SAVE CORRECT NAMES (IMPORTANT FIX)
    os.makedirs("models", exist_ok=True)
    joblib.dump(scaler_X, f"models/{company}_scaler_X.pkl")
    joblib.dump(scaler_y, f"models/{company}_scaler.pkl")  # ← IMPORTANT NAME

    # SENTIMENT FIX
    if sentiment_series is None or len(sentiment_series) != len(X):
        S = np.zeros((len(X), 6))
    else:
        S = sentiment_series

    if len(S.shape) == 1:
        S = S.reshape(-1, 1)

    if S.shape[1] != 6:
        S = np.repeat(S, 6, axis=1)

    # SEQUENCE
    SEQ = 90

    Xs, Ss, yp, yt = [], [], [], []

    for i in range(SEQ, len(X)):
        Xs.append(X[i-SEQ:i])
        Ss.append(S[i])
        yp.append(y_price[i])
        yt.append(y_trend[i])

    Xs = np.array(Xs)
    Ss = np.array(Ss)
    yp = np.array(yp)
    yt = np.array(yt)

    # SPLIT
    n = len(Xs)
    t1 = int(n * 0.7)
    t2 = int(n * 0.85)

    ds_train = StockSequenceDataset(Xs[:t1], Ss[:t1], yp[:t1], yt[:t1])
    ds_val   = StockSequenceDataset(Xs[t1:t2], Ss[t1:t2], yp[t1:t2], yt[t1:t2])
    ds_test  = StockSequenceDataset(Xs[t2:], Ss[t2:], yp[t2:], yt[t2:])

    return ds_train, ds_val, ds_test, scaler_X, scaler_y


# ─────────────────────────────────────────────
# REALTIME PRICE
# ─────────────────────────────────────────────

def get_realtime_price(ticker):

    try:
        stock = yf.Ticker(ticker + ".NS")
        data = stock.history(period="1d", interval="1m")

        if data.empty:
            return {"price": None, "change": None, "pct_change": None}

        latest = data["Close"].iloc[-1]
        first = data["Close"].iloc[0]

        change = latest - first
        pct = (change / first) * 100 if first != 0 else 0

        return {
            "price": float(latest),
            "change": float(change),
            "pct_change": float(pct)
        }

    except Exception as e:
        return {"price": None, "error": str(e)}