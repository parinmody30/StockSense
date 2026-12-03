import os
import numpy as np
import pandas as pd
import yfinance as yf
import torch
import joblib

from sklearn.preprocessing import StandardScaler
from torch.utils.data import Dataset


FEATURES = [
    "Close",
    "ma5",
    "ma10",
    "volatility",
    "rsi",
    "momentum_3",
    "momentum_7",
    "vol_spike",
    "range",
    "trend_strength",
]

HORIZONS = [1, 5, 10, 30]
SEQ = 90
MAX_HORIZON = max(HORIZONS)
MODEL_DIR = "models"


# ============================================================
# DATA FETCHING
# ============================================================

def fetch_data(symbol):
    symbol = symbol.upper().strip()

    ticker = f"{symbol}.NS"

    df = yf.download(
        ticker,
        period="10y",
        interval="1d",
        auto_adjust=False,
        progress=False,
        threads=False,
    )

    if df is None or df.empty:
        raise ValueError(
            f"No market data returned for {symbol} ({ticker})."
        )

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [
            col[0] if isinstance(col, tuple) else col
            for col in df.columns
        ]

    df = df.reset_index()

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [
            col[0] if isinstance(col, tuple) else col
            for col in df.columns
        ]

    required_columns = [
        "Date",
        "Open",
        "High",
        "Low",
        "Close",
        "Volume",
    ]

    missing = [
        col
        for col in required_columns
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns for {symbol}: {missing}"
        )

    df["Date"] = pd.to_datetime(
        df["Date"],
        errors="coerce",
    )

    df = df.dropna(
        subset=["Date"],
    )

    df = df.sort_values(
        "Date",
    )

    df = df.drop_duplicates(
        subset=["Date"],
        keep="last",
    )

    numeric_columns = [
        "Open",
        "High",
        "Low",
        "Close",
        "Volume",
    ]

    for col in numeric_columns:
        df[col] = pd.to_numeric(
            df[col],
            errors="coerce",
        )

    df = df.dropna(
        subset=["Close", "High", "Low", "Volume"],
    )

    df = df.reset_index(
        drop=True,
    )

    if len(df) < SEQ + MAX_HORIZON + 100:
        raise ValueError(
            f"Insufficient market data for {symbol}. "
            f"Rows available: {len(df)}"
        )

    return df


# ============================================================
# FEATURE ENGINEERING
# ============================================================

def add_features(df):
    df = df.copy()

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [
            col[0] if isinstance(col, tuple) else col
            for col in df.columns
        ]

    # Preserve original row alignment for sentiment mapping.
    df["_row_id"] = np.arange(
        len(df),
        dtype=np.int64,
    )

    close = df["Close"].astype(
        np.float64,
    )

    volume = df["Volume"].astype(
        np.float64,
    )

    # --------------------------------------------------------
    # RETURNS
    # --------------------------------------------------------

    df["return"] = close.pct_change(
        fill_method=None,
    )

    # --------------------------------------------------------
    # MOVING AVERAGES
    # --------------------------------------------------------

    df["ma5"] = close.rolling(
        window=5,
        min_periods=5,
    ).mean()

    df["ma10"] = close.rolling(
        window=10,
        min_periods=10,
    ).mean()

    # --------------------------------------------------------
    # VOLATILITY
    # --------------------------------------------------------

    df["volatility"] = df["return"].rolling(
        window=10,
        min_periods=10,
    ).std()

    # --------------------------------------------------------
    # RSI
    # --------------------------------------------------------

    delta = close.diff()

    gain = delta.clip(
        lower=0,
    )

    loss = -delta.clip(
        upper=0,
    )

    avg_gain = gain.rolling(
        window=14,
        min_periods=14,
    ).mean()

    avg_loss = loss.rolling(
        window=14,
        min_periods=14,
    ).mean()

    rs = avg_gain / avg_loss.replace(
        0,
        np.nan,
    )

    rsi = 100 - (
        100 / (1 + rs)
    )

    # Explicitly handle one-sided price movement.
    rsi = rsi.where(
        avg_loss != 0,
        100.0,
    )

    rsi = rsi.where(
        avg_gain != 0,
        0.0,
    )

    df["rsi"] = rsi

    # --------------------------------------------------------
    # MOMENTUM
    # --------------------------------------------------------

    df["momentum_3"] = (
        close.pct_change(
            periods=3,
            fill_method=None,
        )
    )

    df["momentum_7"] = (
        close.pct_change(
            periods=7,
            fill_method=None,
        )
    )

    # --------------------------------------------------------
    # VOLUME
    # --------------------------------------------------------

    volume_ma5 = volume.rolling(
        window=5,
        min_periods=5,
    ).mean()

    df["vol_spike"] = (
        volume
        / volume_ma5.replace(
            0,
            np.nan,
        )
    )

    # --------------------------------------------------------
    # PRICE RANGE
    # --------------------------------------------------------

    df["range"] = (
        df["High"]
        - df["Low"]
    )

    # --------------------------------------------------------
    # TREND STRENGTH
    # --------------------------------------------------------

    df["trend_strength"] = (
        df["ma5"]
        - df["ma10"]
    )

    # --------------------------------------------------------
    # CLEAN FEATURE VALUES
    # --------------------------------------------------------

    df[FEATURES] = (
        df[FEATURES]
        .replace(
            [np.inf, -np.inf],
            np.nan,
        )
    )

    return df


# ============================================================
# TARGET GENERATION
# ============================================================

def add_targets(df):
    df = df.copy()

    threshold = 0.003

    for horizon in HORIZONS:

        future_close = df["Close"].shift(
            -horizon,
        )

        future_return = (
            future_close
            - df["Close"]
        ) / df["Close"]

        df[f"ret_{horizon}"] = future_return

        df[f"trend_{horizon}"] = np.where(
            future_return > threshold,
            2,
            np.where(
                future_return < -threshold,
                0,
                1,
            ),
        )

    target_columns = [
        f"ret_{h}"
        for h in HORIZONS
    ] + [
        f"trend_{h}"
        for h in HORIZONS
    ]

    # Preserve original row IDs before removing invalid targets.
    df = df.dropna(
        subset=FEATURES + target_columns,
    )

    df = df.replace(
        [np.inf, -np.inf],
        np.nan,
    )

    df = df.dropna(
        subset=FEATURES + target_columns,
    )

    return df.reset_index(
        drop=True,
    )


# ============================================================
# SENTIMENT ALIGNMENT
# ============================================================

def _prepare_sentiment(
    sentiment_series,
    n_rows,
    row_ids=None,
):
    """
    Supports sentiment arrays aligned to:

    1. Original raw market rows
    2. Feature-valid rows
    3. Target-valid rows

    Returns six sentiment features per row.
    """

    if sentiment_series is None:

        return np.zeros(
            (n_rows, 6),
            dtype=np.float32,
        )

    S = np.asarray(
        sentiment_series,
        dtype=np.float32,
    )

    if S.ndim == 1:

        S = S.reshape(
            -1,
            1,
        )

    if S.ndim != 2:

        print(
            "Invalid sentiment dimensions. "
            "Using neutral sentiment."
        )

        return np.zeros(
            (n_rows, 6),
            dtype=np.float32,
        )

    # If sentiment is aligned with original raw rows,
    # map through the preserved row IDs.
    if (
        row_ids is not None
        and len(S) > np.max(row_ids, initial=-1)
    ):

        S = S[row_ids]

    elif len(S) != n_rows:

        print(
            "Sentiment alignment mismatch. "
            "Using neutral sentiment."
        )

        return np.zeros(
            (n_rows, 6),
            dtype=np.float32,
        )

    # Ensure six-dimensional sentiment input.
    if S.shape[1] < 6:

        S = np.pad(
            S,
            (
                (0, 0),
                (0, 6 - S.shape[1]),
            ),
            mode="constant",
        )

    S = S[:, :6]

    S = np.nan_to_num(
        S,
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )

    return S.astype(
        np.float32,
    )


# ============================================================
# DATASET
# ============================================================

class StockSequenceDataset(Dataset):

    def __init__(
        self,
        X,
        S,
        y_price,
        y_trend,
    ):

        self.X = torch.tensor(
            np.asarray(
                X,
                dtype=np.float32,
            ),
            dtype=torch.float32,
        )

        self.S = torch.tensor(
            np.asarray(
                S,
                dtype=np.float32,
            ),
            dtype=torch.float32,
        )

        self.y_price = torch.tensor(
            np.asarray(
                y_price,
                dtype=np.float32,
            ),
            dtype=torch.float32,
        )

        self.y_trend = torch.tensor(
            np.asarray(
                y_trend,
                dtype=np.int64,
            ),
            dtype=torch.long,
        )

    def __len__(self):
        return len(
            self.X,
        )

    def __getitem__(
        self,
        idx,
    ):

        return (
            self.X[idx],
            self.S[idx],
            self.y_price[idx],
            self.y_trend[idx],
        )


# ============================================================
# DATASET BUILDING
# ============================================================

def build_datasets(
    company,
    sentiment_series=None,
    scaler_X=None,
    scaler_y=None,
    return_latest=False,
):

    company = company.upper().strip()

    # --------------------------------------------------------
    # FETCH AND FEATURE ENGINEERING
    # --------------------------------------------------------

    raw_df = fetch_data(
        company,
    )

    feature_df = add_features(
        raw_df,
    )

    # --------------------------------------------------------
    # FEATURE-VALID ROWS
    # --------------------------------------------------------

    feature_only = feature_df.dropna(
        subset=FEATURES,
    ).copy()

    feature_only = feature_only.replace(
        [np.inf, -np.inf],
        np.nan,
    )

    feature_only = feature_only.dropna(
        subset=FEATURES,
    )

    feature_only = feature_only.reset_index(
        drop=True,
    )

    X_feature_raw = feature_only[
        FEATURES
    ].values.astype(
        np.float64,
    )

    feature_row_ids = feature_only[
        "_row_id"
    ].values.astype(
        np.int64,
    )

    S_feature = _prepare_sentiment(
        sentiment_series,
        len(feature_only),
        row_ids=feature_row_ids,
    )

    # --------------------------------------------------------
    # TARGET-VALID ROWS
    # --------------------------------------------------------

    target_df = add_targets(
        feature_df,
    )

    X_raw = target_df[
        FEATURES
    ].values.astype(
        np.float64,
    )

    target_row_ids = target_df[
        "_row_id"
    ].values.astype(
        np.int64,
    )

    y_price_raw = np.stack(
        [
            target_df[
                f"ret_{h}"
            ].values
            for h in HORIZONS
        ],
        axis=1,
    ).astype(
        np.float64,
    )

    y_trend = np.stack(
        [
            target_df[
                f"trend_{h}"
            ].values
            for h in HORIZONS
        ],
        axis=1,
    ).astype(
        np.int64,
    )

    S = _prepare_sentiment(
        sentiment_series,
        len(target_df),
        row_ids=target_row_ids,
    )

    # --------------------------------------------------------
    # CHRONOLOGICAL SPLITS
    # --------------------------------------------------------

    n_rows = len(
        X_raw,
    )

    train_end = int(
        n_rows * 0.70,
    )

    val_end = int(
        n_rows * 0.85,
    )

    train_indices = np.arange(
        SEQ - 1,
        train_end - MAX_HORIZON,
    )

    val_indices = np.arange(
        train_end + MAX_HORIZON,
        val_end - MAX_HORIZON,
    )

    test_indices = np.arange(
        val_end + MAX_HORIZON,
        n_rows,
    )

    if (
        len(train_indices) == 0
        or len(val_indices) == 0
        or len(test_indices) == 0
    ):

        raise ValueError(
            f"Insufficient samples for {company}. "
            f"Total rows={n_rows}, "
            f"Train={len(train_indices)}, "
            f"Validation={len(val_indices)}, "
            f"Test={len(test_indices)}."
        )

    # --------------------------------------------------------
    # FEATURE SCALER
    # --------------------------------------------------------

    if scaler_X is None:

        scaler_X = StandardScaler()

        # Fit only on chronological training features.
        scaler_X.fit(
            X_raw[
                :train_end
            ],
        )

    X = scaler_X.transform(
        X_raw,
    ).astype(
        np.float32,
    )

    # --------------------------------------------------------
    # TARGET SCALER
    # --------------------------------------------------------

    if scaler_y is None:

        scaler_y = StandardScaler()

        scaler_y.fit(
            y_price_raw[
                train_indices
            ],
        )

    y_price = scaler_y.transform(
        y_price_raw,
    ).astype(
        np.float32,
    )

    # --------------------------------------------------------
    # SAVE SCALERS
    # --------------------------------------------------------

    os.makedirs(
        MODEL_DIR,
        exist_ok=True,
    )

    joblib.dump(
        scaler_X,
        os.path.join(
            MODEL_DIR,
            f"{company}_scaler_X.pkl",
        ),
    )

    joblib.dump(
        scaler_y,
        os.path.join(
            MODEL_DIR,
            f"{company}_scaler.pkl",
        ),
    )

    # --------------------------------------------------------
    # SEQUENCE GENERATION
    # --------------------------------------------------------

    def create_dataset(
        indices,
    ):

        Xs = []
        Ss = []
        yp = []
        yt = []

        for i in indices:

            start = (
                i
                - SEQ
                + 1
            )

            end = (
                i
                + 1
            )

            Xs.append(
                X[
                    start:end
                ],
            )

            Ss.append(
                S[i],
            )

            yp.append(
                y_price[i],
            )

            yt.append(
                y_trend[i],
            )

        return StockSequenceDataset(
            Xs,
            Ss,
            yp,
            yt,
        )

    ds_train = create_dataset(
        train_indices,
    )

    ds_val = create_dataset(
        val_indices,
    )

    ds_test = create_dataset(
        test_indices,
    )

    # --------------------------------------------------------
    # LATEST FORECAST INPUT
    # --------------------------------------------------------

    latest_X = scaler_X.transform(
        X_feature_raw,
    ).astype(
        np.float32,
    )

    if len(latest_X) < SEQ:

        raise ValueError(
            f"Not enough feature rows for {company}. "
            f"Required={SEQ}, available={len(latest_X)}."
        )

    latest_sequence = torch.tensor(
        latest_X[-SEQ:],
        dtype=torch.float32,
    ).unsqueeze(
        0,
    )

    latest_sentiment = torch.tensor(
        S_feature[-1],
        dtype=torch.float32,
    ).unsqueeze(
        0,
    )

    latest_close = float(
        feature_only[
            "Close"
        ].iloc[-1],
    )

    latest_date = (
        feature_only[
            "Date"
        ].iloc[-1]
        if "Date" in feature_only.columns
        else None
    )

    # --------------------------------------------------------
    # DIAGNOSTICS
    # --------------------------------------------------------

    print(
        f"\nDataset split for {company}"
    )

    print(
        f"Train: {len(ds_train)} | "
        f"Validation: {len(ds_val)} | "
        f"Test: {len(ds_test)}"
    )

    print(
        f"Sequence length: {SEQ}"
    )

    print(
        f"Features: {len(FEATURES)}"
    )

    print(
        f"Horizons: {HORIZONS}"
    )

    print(
        f"Latest forecast base close: "
        f"{latest_close:.2f}"
    )

    print(
        f"Latest forecast date: {latest_date}"
    )

    # --------------------------------------------------------
    # RETURN
    # --------------------------------------------------------

    result = (
        ds_train,
        ds_val,
        ds_test,
        scaler_X,
        scaler_y,
    )

    if return_latest:

        return result + (
            latest_sequence,
            latest_sentiment,
            latest_close,
            latest_date,
        )

    return result