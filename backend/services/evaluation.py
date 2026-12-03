import os

import joblib
import numpy as np

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    confusion_matrix,
)

from ml.data_pipeline import build_datasets, FEATURES, HORIZONS
from ml.trainer import load_ensemble
from ml.calibration import (
    calibrate,
    load_calibration,
    ensemble_raw_returns,
    dataset_returns,
)
from config import MODEL_DIR


CACHE = {}
VOL_INDEX = FEATURES.index("volatility")


def _mape(pred_returns, actual_returns):
    """Price MAPE expressed through returns: |(1+p) - (1+a)| / (1+a)."""
    actual_price = 1.0 + actual_returns
    valid = np.isfinite(pred_returns) & np.isfinite(actual_price) & (actual_price > 0)
    if not np.any(valid):
        return None
    return float(
        np.mean(np.abs(pred_returns[valid] - actual_returns[valid]) / actual_price[valid]) * 100.0
    )


def evaluate_company(company):
    """
    Score the calibrated forecasts on the held-out test period (the most
    recent 15% of history, never used for training or calibration), next
    to simple baselines so the numbers can be judged:

    - naive_mape_pct: error of always predicting "no change".
    - baseline_accuracy: accuracy of always predicting the most common
      up/neutral/down class from the training period.
    """
    company = company.upper().strip()

    if company in CACHE:
        return CACHE[company]

    scaler_X_path = os.path.join(MODEL_DIR, f"{company}_scaler_X.pkl")
    scaler_y_path = os.path.join(MODEL_DIR, f"{company}_scaler.pkl")

    if not os.path.exists(scaler_X_path) or not os.path.exists(scaler_y_path):
        raise RuntimeError(
            f"{company}: no trained model. Run: python train.py {company}"
        )

    scaler_X = joblib.load(scaler_X_path)
    scaler_y = joblib.load(scaler_y_path)
    calibration = load_calibration(company)

    ds_train, _, ds_test, _, _ = build_datasets(
        company,
        sentiment_series=None,
        scaler_X=scaler_X,
        scaler_y=scaler_y,
        return_latest=False,
    )

    models, _, _ = load_ensemble(company, len(FEATURES))
    if not models:
        raise RuntimeError(f"{company}: ensemble is empty.")

    raw = ensemble_raw_returns(models, ds_test.X, ds_test.S, scaler_y)
    actual = dataset_returns(ds_test, scaler_y)

    # Volatility known on each forecast day (last step of each input window).
    last_step = ds_test.X[:, -1, :].cpu().numpy()
    vols = scaler_X.inverse_transform(last_step)[:, VOL_INDEX]

    n = len(raw)
    pred = np.zeros_like(raw)
    low = np.zeros_like(raw)
    high = np.zeros_like(raw)
    pred_class = np.zeros(raw.shape, dtype=int)

    for j in range(n):
        for i, c in enumerate(calibrate(raw[j], vols[j], calibration)):
            pred[j, i] = c["return"]
            low[j, i] = c["low"]
            high[j, i] = c["high"]
            pred_class[j, i] = int(np.argmax(c["probs"]))

    y_test = ds_test.y_trend.cpu().numpy()
    y_train = ds_train.y_trend.cpu().numpy()

    results = {}

    for i, horizon in enumerate(HORIZONS):
        actual_class = y_test[:, i]
        majority = int(np.bincount(y_train[:, i], minlength=3).argmax())

        moved = actual[:, i] != 0
        direction_hits = np.sign(pred[moved, i]) == np.sign(actual[moved, i])

        inside = (actual[:, i] >= low[:, i]) & (actual[:, i] <= high[:, i])

        results[f"{horizon}d"] = {
            "classification": {
                "accuracy": float(accuracy_score(actual_class, pred_class[:, i])),
                "baseline_accuracy": float(np.mean(actual_class == majority)),
                "f1_weighted": float(
                    f1_score(actual_class, pred_class[:, i], average="weighted", zero_division=0)
                ),
                "sample_count": int(n),
                "confusion_matrix": confusion_matrix(
                    actual_class, pred_class[:, i], labels=[0, 1, 2]
                ).tolist(),
                "labels": ["DOWN", "NEUTRAL", "UP"],
            },
            "regression": {
                "mape_pct": _mape(pred[:, i], actual[:, i]),
                "naive_mape_pct": _mape(np.zeros(n), actual[:, i]),
                "direction_accuracy": float(np.mean(direction_hits)) if direction_hits.size else None,
                "range_coverage": float(np.mean(inside)),
                "model_weight": float(calibration["weights"].get(str(horizon), 0.0)),
            },
        }

    CACHE[company] = results
    return results
