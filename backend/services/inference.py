import os

import joblib
import numpy as np
import torch

from ml.data_pipeline import build_datasets, FEATURES, HORIZONS
from ml.trainer import load_ensemble
from ml.calibration import calibrate, load_calibration, ensemble_raw_returns
from config import MODEL_DIR
from services.data_service import get_realtime_price


TREND_LABELS = ["down", "neutral", "up"]
TREND_TEXT = {"down": "DOWN ↓", "neutral": "NEUTRAL →", "up": "UP ↑"}
VOL_INDEX = FEATURES.index("volatility")


def _load_scalers(company):
    scaler_X_path = os.path.join(MODEL_DIR, f"{company}_scaler_X.pkl")
    scaler_y_path = os.path.join(MODEL_DIR, f"{company}_scaler.pkl")

    if not os.path.isfile(scaler_X_path) or not os.path.isfile(scaler_y_path):
        raise RuntimeError(
            f"{company}: no trained model. Run: python train.py {company}"
        )

    return joblib.load(scaler_X_path), joblib.load(scaler_y_path)


def _get_live_price(company):
    realtime = get_realtime_price(company)
    price = float(realtime.get("price", float("nan")))

    if not np.isfinite(price) or price <= 0:
        raise RuntimeError(f"{company}: realtime price unavailable.")

    return price


def get_predictions(company: str):
    company = str(company or "").upper().strip()

    if not company:
        raise ValueError("Company symbol cannot be empty.")

    scaler_X, scaler_y = _load_scalers(company)
    calibration = load_calibration(company)

    *_, latest_x, latest_s, _, _ = build_datasets(
        company,
        sentiment_series=None,
        scaler_X=scaler_X,
        scaler_y=scaler_y,
        return_latest=True,
    )

    if not torch.isfinite(latest_x).all() or not torch.isfinite(latest_s).all():
        raise RuntimeError(f"{company}: latest input contains invalid values.")

    models, _, _ = load_ensemble(company, len(FEATURES))
    if not models:
        raise RuntimeError(f"{company}: ensemble is empty.")

    raw_returns = ensemble_raw_returns(models, latest_x, latest_s, scaler_y)[0]
    if not np.all(np.isfinite(raw_returns)):
        raise RuntimeError(f"{company}: model returned invalid values.")

    daily_vol = float(
        scaler_X.inverse_transform(latest_x[0, -1:].numpy())[0, VOL_INDEX]
    )

    live_price = _get_live_price(company)

    predictions = {}

    for horizon, c in zip(HORIZONS, calibrate(raw_returns, daily_vol, calibration)):
        probs = c["probs"]
        trend_key = TREND_LABELS[int(np.argmax(probs))]

        predictions[str(horizon)] = {
            "horizon_days": horizon,
            "current_price": round(live_price, 2),
            "predicted_price": round(live_price * (1.0 + c["return"]), 2),
            "predicted_return_pct": round(c["return"] * 100.0, 2),
            # Likely range (about 68% of outcomes, i.e. +/-1 standard
            # deviation of this stock's volatility over the horizon).
            "range_low": round(live_price * (1.0 + c["low"]), 2),
            "range_high": round(live_price * (1.0 + c["high"]), 2),
            "trend_key": trend_key,
            "trend": TREND_TEXT[trend_key],
            "confidence": {
                "down": round(float(probs[0]) * 100.0, 1),
                "neutral": round(float(probs[1]) * 100.0, 1),
                "up": round(float(probs[2]) * 100.0, 1),
            },
            "model_weight": round(c["model_weight"], 2),
            "daily_volatility_pct": round(daily_vol * 100.0, 2),
        }

    return predictions
