"""
gb_stacker.py — Gradient Boosting Meta-Learner  (NiftyOracle v3)

This module implements the stacking layer that sits on top of the
deep learning ensemble.  The DL models learn temporal patterns;
XGBoost corrects systematic errors using:

  • DL ensemble predictions (prices + trend probabilities)
  • Last-timestep raw technical features (momentum snapshot)
  • FinBERT sentiment vector
  • Macro features (VIX proxy, FII/DII, yield)
  • Calendar features (day-of-week, month, quarter-end flag)

Why this improves accuracy:
  • Tree ensembles excel at non-linear tabular feature interactions
    that LSTMs don't naturally capture (e.g. high-RSI AND high-volume
    AND negative sentiment → strong Down signal)
  • XGBoost corrects the DL model's systematic bias on specific
    market regimes (trending vs mean-reverting)
  • Calibrated DL probabilities + raw features = richer input space
"""

import os
import numpy as np
import pickle

from config import (
    MODEL_DIR,
    GB_N_ESTIMATORS, GB_MAX_DEPTH,
    GB_LEARNING_RATE, GB_SUBSAMPLE, GB_COLSAMPLE,
    USE_GB_STACKING,
)

HORIZONS  = [1, 5, 10, 30]
N_CLASSES = 3


# ─────────────────────────────────────────────────────────────────────────────
# Feature assembly
# ─────────────────────────────────────────────────────────────────────────────

def build_stacking_features(
    dl_price_preds: np.ndarray,    # (N, H) — DL price predictions
    dl_trend_probs: np.ndarray,    # (N, H, 3) — DL softmax probabilities
    last_timestep:  np.ndarray,    # (N, F) — last day raw features
    sentiment_vec:  np.ndarray,    # (N, 6) — FinBERT vector
    macro_vec:      np.ndarray = None,  # (N, 8) optional
    calendar_vec:   np.ndarray = None,  # (N, 4) optional
) -> np.ndarray:
    """
    Concatenate all feature sources into a single matrix for XGBoost.
    """
    N = dl_price_preds.shape[0]
    parts = [
        dl_price_preds,                        # H cols
        dl_trend_probs.reshape(N, -1),         # H*3 cols
        last_timestep,                         # F cols (45+)
        sentiment_vec,                         # 6 cols
    ]
    if macro_vec is not None:
        parts.append(macro_vec)                # 8 cols
    if calendar_vec is not None:
        parts.append(calendar_vec)             # 4 cols  (dow, month, qtr, earnings)

    return np.concatenate(parts, axis=1)


def make_calendar_features(dates) -> np.ndarray:
    """
    Encode calendar signals known to affect NIFTY behaviour:
      col 0: day_of_week / 4    (normalised Mon=0 … Fri=1)
      col 1: month / 11         (normalised Jan=0 … Dec=1)
      col 2: quarter_end        (1 if last 5 trading days of Mar/Jun/Sep/Dec)
      col 3: monthly_expiry     (1 if last Thursday of month — F&O expiry)
    """
    import pandas as pd
    df = pd.DataFrame({"date": pd.to_datetime(dates)})
    dow   = df["date"].dt.dayofweek.values / 4.0
    month = (df["date"].dt.month - 1).values / 11.0

    # Quarter-end: last 5 days of March, June, Sep, Dec
    is_qtr = df["date"].dt.month.isin([3, 6, 9, 12])
    days_in_month = df["date"].dt.days_in_month
    days_left = days_in_month - df["date"].dt.day
    qtr_end = (is_qtr & (days_left <= 5)).astype(float).values

    # Monthly expiry: last Thursday of month (approximate)
    # Mark last 2 days before last Thursday as expiry zone
    last_thu = df["date"].apply(lambda d: _last_thursday(d))
    expiry   = ((last_thu - df["date"]).dt.days.between(0, 1)).astype(float).values

    return np.stack([dow, month, qtr_end, expiry], axis=1)


def _last_thursday(date):
    import pandas as pd
    import calendar
    last_day = date.replace(day=calendar.monthrange(date.year, date.month)[1])
    offset   = (last_day.weekday() - 3) % 7   # 3 = Thursday
    return last_day - pd.Timedelta(days=offset)


# ─────────────────────────────────────────────────────────────────────────────
# Train GB stacker
# ─────────────────────────────────────────────────────────────────────────────

def train_gb_stacker(X: np.ndarray, y_price: np.ndarray, y_trend: np.ndarray):
    """
    Train one XGBRegressor per price horizon,
          one XGBClassifier per trend horizon.
    Returns (gb_price_list, gb_trend_list).
    """
    try:
        import xgboost as xgb
    except ImportError:
        print("[GB] pip install xgboost  to enable stacking layer")
        return None, None

    gb_params_base = dict(
        n_estimators     = GB_N_ESTIMATORS,
        max_depth        = GB_MAX_DEPTH,
        learning_rate    = GB_LEARNING_RATE,
        subsample        = GB_SUBSAMPLE,
        colsample_bytree = GB_COLSAMPLE,
        tree_method      = "hist",
        eval_metric      = "rmse",
        random_state     = 42,
        early_stopping_rounds = 20,
    )

    H = y_price.shape[1]

    # Split for internal GB validation (last 15%)
    split = int(len(X) * 0.85)
    X_tr, X_val = X[:split], X[split:]
    yp_tr, yp_val = y_price[:split], y_price[split:]
    yt_tr, yt_val = y_trend[:split], y_trend[split:]

    gb_price, gb_trend = [], []

    for h in range(H):
        print(f"  [GB] Training price regressor horizon {HORIZONS[h]}d …")
        reg = xgb.XGBRegressor(**gb_params_base)
        reg.fit(X_tr, yp_tr[:, h],
                eval_set=[(X_val, yp_val[:, h])],
                verbose=False)
        gb_price.append(reg)

    clf_params = {**gb_params_base,
                  "objective": "multi:softmax",
                  "num_class":  N_CLASSES,
                  "eval_metric": "mlogloss"}
    for h in range(H):
        print(f"  [GB] Training trend classifier horizon {HORIZONS[h]}d …")
        clf = xgb.XGBClassifier(**clf_params)
        clf.fit(X_tr, yt_tr[:, h],
                eval_set=[(X_val, yt_val[:, h])],
                verbose=False)
        gb_trend.append(clf)

    return gb_price, gb_trend


# ─────────────────────────────────────────────────────────────────────────────
# Inference
# ─────────────────────────────────────────────────────────────────────────────

def predict_gb(
    gb_price, gb_trend,
    X: np.ndarray,
) -> dict:
    """
    Run GB meta-learner on stacking features.
    Returns {"prices": (N,H), "trend_classes": (N,H), "trend_probs": (N,H,3)}
    """
    if gb_price is None:
        return None

    H = len(gb_price)
    prices = np.stack([gb_price[h].predict(X) for h in range(H)], axis=1)

    trend_classes = np.stack([gb_trend[h].predict(X) for h in range(H)], axis=1)
    trend_probs   = np.stack([gb_trend[h].predict_proba(X) for h in range(H)], axis=1)

    return {"prices": prices, "trend_classes": trend_classes, "trend_probs": trend_probs}


def save_gb(gb_price, gb_trend, company: str):
    path = os.path.join(MODEL_DIR, f"{company}_gb_stacker.pkl")
    with open(path, "wb") as fh:
        pickle.dump({"gb_price": gb_price, "gb_trend": gb_trend}, fh)
    print(f"[GB] Stacker saved → {path}")
    return path


def load_gb(company: str):
    path = os.path.join(MODEL_DIR, f"{company}_gb_stacker.pkl")
    if not os.path.exists(path):
        return None, None
    with open(path, "rb") as fh:
        d = pickle.load(fh)
    return d["gb_price"], d["gb_trend"]
