
import os
import joblib
import numpy as np
import torch

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    confusion_matrix,
)

from ml.data_pipeline import (
    fetch_data,
    add_features,
    add_targets,
    build_datasets,
    FEATURES,
    HORIZONS,
    SEQ,
    MAX_HORIZON,
)
from ml.trainer import load_ensemble
from config import MODEL_DIR


DEVICE = torch.device("cpu")
CACHE = {}


def evaluate_company(company):
    company = company.upper().strip()

    # Return cached results for this process.
    if company in CACHE:
        return CACHE[company]

    scaler_X_path = os.path.join(
        MODEL_DIR, f"{company}_scaler_X.pkl"
    )
    scaler_y_path = os.path.join(
        MODEL_DIR, f"{company}_scaler.pkl"
    )

    if not os.path.exists(scaler_X_path) or not os.path.exists(scaler_y_path):
        raise RuntimeError(
            f"{company}: trained scaler files are missing."
        )

    scaler_X = joblib.load(scaler_X_path)
    scaler_y = joblib.load(scaler_y_path)

    # Build the same chronological datasets as training.
    datasets = build_datasets(
        company,
        sentiment_series=None,
        scaler_X=scaler_X,
        scaler_y=scaler_y,
        return_latest=False,
    )

    ds_train, ds_val, ds_test, _, _ = datasets

    # Recreate target-aligned rows to recover actual prices.
    raw = fetch_data(company)
    featured = add_features(raw)
    target_df = add_targets(featured)

    n_rows = len(target_df)

    train_end = int(n_rows * 0.70)
    val_end = int(n_rows * 0.85)

    test_indices = np.arange(
        val_end + MAX_HORIZON,
        n_rows,
    )

    if len(test_indices) != len(ds_test):
        raise RuntimeError(
            f"{company}: test dataset alignment mismatch."
        )

    # Recover test sample base closes and actual future prices.
    base_close = target_df["Close"].values[test_indices]
    actual_returns = np.stack(
        [
            target_df[f"ret_{h}"].values[test_indices]
            for h in HORIZONS
        ],
        axis=1,
    )

    actual_prices = (
        base_close[:, None] * (1.0 + actual_returns)
    )

    # Load ensemble models.
    input_size = len(FEATURES)
    models, _, _ = load_ensemble(company, input_size)

    if not models:
        raise RuntimeError(f"{company}: ensemble is empty.")

    X_test = ds_test.X.to(DEVICE)
    S_test = ds_test.S.to(DEVICE)
    y_trend = ds_test.y_trend.cpu().numpy()

    fold_returns = []
    fold_probs = []

    with torch.no_grad():
        for model in models:
            model = model.to(DEVICE)
            model.eval()

            pred_scaled, trend_logits = model(
                X_test,
                S_test,
            )

            fold_returns.append(
                pred_scaled.cpu().numpy()
            )

            fold_probs.append(
                torch.softmax(
                    trend_logits,
                    dim=-1,
            ).cpu().numpy()
            )

    # Average ensemble predictions.
    scaled_predictions = np.mean(
        fold_returns,
        axis=0,
    )

    probabilities = np.mean(
        fold_probs,
        axis=0,
    )

    # Undo target scaling.
    predicted_returns = scaler_y.inverse_transform(
        scaled_predictions
    )

    predicted_prices = (
        base_close[:, None]
        * (1.0 + predicted_returns)
    )

    predicted_classes = np.argmax(
        probabilities,
        axis=-1,
    )

    results = {}

    for i, horizon in enumerate(HORIZONS):
        actual_class = y_trend[:, i]
        predicted_class = predicted_classes[:, i]

        accuracy = accuracy_score(
            actual_class,
            predicted_class,
        )

        weighted_f1 = f1_score(
            actual_class,
            predicted_class,
            average="weighted",
            zero_division=0,
        )

        actual_price = actual_prices[:, i]
        forecast_price = predicted_prices[:, i]

        valid = (
            np.isfinite(actual_price)
            & np.isfinite(forecast_price)
            & (actual_price != 0)
        )

        mape = (
            np.mean(
                np.abs(
                    (actual_price[valid] - forecast_price[valid])
                    / actual_price[valid]
                )
            ) * 100.0
            if np.any(valid)
            else None
        )

        matrix = confusion_matrix(
            actual_class,
            predicted_class,
            labels=[0, 1, 2],
        ).tolist()

        results[f"{horizon}d"] = {
            "classification": {
                "accuracy": float(accuracy),
                "f1_weighted": float(weighted_f1),
                "sample_count": int(len(actual_class)),
                "confusion_matrix": matrix,
                "labels": ["DOWN", "NEUTRAL", "UP"],
            },
            "regression": {
                "mape_pct": (
                    float(mape) if mape is not None else None
                ),
            },
        }

    CACHE[company] = results
    return results
