"""
Forecast calibration.

The neural network's raw return forecasts are noisy: daily stock moves are
mostly unpredictable, so a model can easily output a confident "+7% in a
month" that has no real skill behind it. This module turns raw forecasts
into realistic ones:

1. Shrinkage. After training, each horizon's raw forecasts are compared
   with what actually happened on the held-out validation period. The
   least-squares slope of actual-vs-predicted (clipped to [0, 0.5]) is the
   weight given to the model; the rest goes to the stock's long-run drift.
   The model only gets weight when its correlation with actual outcomes is
   statistically meaningful (above 2 / sqrt(n)); a horizon where it has no
   real skill falls back to the drift.

2. Volatility cap. A forecast can never exceed MAX_SIGMA_MOVE standard
   deviations of the stock's own recent volatility over that horizon.

3. Expected range and probabilities. The forecast is treated as the centre
   of a normal distribution whose width is the stock's volatility over the
   horizon. That gives a price range and up / neutral / down probabilities
   that are consistent with the forecast itself.
"""

import json
import math
import os

import numpy as np

from config import (
    MODEL_DIR,
    TREND_BAND_K,
    MAX_SIGMA_MOVE,
    RANGE_SIGMA,
)

HORIZONS = [1, 5, 10, 30]

# Long-run drift is capped at +/-0.04% per day (about +/-10% a year, close
# to the index's long-run average) so a strong bull or bear run in the
# training data is not extrapolated forever.
MAX_DAILY_DRIFT = 0.0004

# Even when validation shows real skill, the model never gets more than half
# the weight: one validation window is too short to trust it fully.
MAX_MODEL_WEIGHT = 0.5

# Volatility floor, so a very quiet period never produces a zero-width range.
MIN_DAILY_VOL = 0.003


def _path(company):
    return os.path.join(MODEL_DIR, f"{company}_calibration.json")


def _ols_slope(pred, actual):
    pred = np.asarray(pred, dtype=float)
    actual = np.asarray(actual, dtype=float)
    ok = np.isfinite(pred) & np.isfinite(actual)
    pred, actual = pred[ok], actual[ok]
    if len(pred) < 20:
        return 0.0, 0.0
    var = float(np.var(pred))
    if var <= 1e-12:
        return 0.0, 0.0
    slope = float(np.mean((pred - pred.mean()) * (actual - actual.mean())) / var)
    corr = float(np.corrcoef(pred, actual)[0, 1])
    return slope, corr


def ensemble_raw_returns(models, X, S, scaler_y):
    """Average the ensemble's scaled outputs and undo the target scaling."""
    import torch

    with torch.no_grad():
        outs = []
        for model in models:
            model = model.to("cpu").eval()
            pred, _ = model(X.cpu(), S.cpu())
            outs.append(pred.numpy())
    return scaler_y.inverse_transform(np.mean(outs, axis=0))


def dataset_returns(ds, scaler_y):
    """Actual future returns of a dataset, in real (unscaled) units."""
    return scaler_y.inverse_transform(ds.y_price.cpu().numpy())


def fit_calibration(company, val_pred_returns, val_actual_returns, train_daily_returns):
    """
    val_pred_returns / val_actual_returns: arrays of shape (n, len(HORIZONS)).
    train_daily_returns: 1-day returns from the training period, for the drift.
    """
    daily = np.asarray(train_daily_returns, dtype=float)
    daily = daily[np.isfinite(daily) & (daily > -1)]
    drift = float(np.clip(np.mean(np.log1p(daily)), -MAX_DAILY_DRIFT, MAX_DAILY_DRIFT))

    n = len(val_pred_returns)
    min_corr = 2.0 / math.sqrt(max(n, 1))

    weights, corrs = {}, {}
    for i, h in enumerate(HORIZONS):
        slope, corr = _ols_slope(val_pred_returns[:, i], val_actual_returns[:, i])
        weights[str(h)] = float(np.clip(slope, 0.0, MAX_MODEL_WEIGHT)) if corr > min_corr else 0.0
        corrs[str(h)] = corr

    calibration = {
        "company": company,
        "daily_drift": drift,
        "weights": weights,
        "validation_correlation": corrs,
        "validation_samples": int(n),
        "min_correlation": min_corr,
    }

    os.makedirs(MODEL_DIR, exist_ok=True)
    with open(_path(company), "w") as f:
        json.dump(calibration, f, indent=2)

    return calibration


def load_calibration(company):
    path = _path(company)
    if not os.path.exists(path):
        raise RuntimeError(
            f"{company}: calibration file is missing. "
            f"Retrain with: python train.py {company}"
        )
    with open(path) as f:
        return json.load(f)


def _norm_cdf(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def calibrate(raw_returns, daily_vol, calibration):
    """
    raw_returns: model return forecasts, one per horizon.
    daily_vol:   the stock's recent daily volatility (std of log returns).

    Returns one dict per horizon with the calibrated return, the expected
    range (as returns) and up / neutral / down probabilities.
    """
    vol = max(float(daily_vol), MIN_DAILY_VOL) if np.isfinite(daily_vol) else 0.015
    drift = float(calibration.get("daily_drift", 0.0))
    weights = calibration.get("weights", {})

    out = []
    for i, h in enumerate(HORIZONS):
        w = float(weights.get(str(h), 0.0))
        base = math.expm1(drift * h)
        r = w * float(raw_returns[i]) + (1.0 - w) * base

        sd = vol * math.sqrt(h)
        cap = MAX_SIGMA_MOVE * sd
        r = float(np.clip(r, -cap, cap))

        band = TREND_BAND_K * sd
        p_up = 1.0 - _norm_cdf((band - r) / sd)
        p_down = _norm_cdf((-band - r) / sd)
        p_neutral = max(0.0, 1.0 - p_up - p_down)

        out.append({
            "return": r,
            "low": r - RANGE_SIGMA * sd,
            "high": r + RANGE_SIGMA * sd,
            "probs": np.array([p_down, p_neutral, p_up]),  # label order 0,1,2
            "model_weight": w,
        })
    return out
