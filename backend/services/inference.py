
import os
import joblib
import torch
import numpy as np

from ml.data_pipeline import build_datasets
from ml.trainer import load_ensemble
from config import MODEL_DIR
from services.data_service import get_realtime_price


HORIZONS = [1, 5, 10, 30]
TREND_LABELS = ["down", "neutral", "up"]
TREND_THRESHOLD = 0.003
INFERENCE_DEVICE = torch.device("cpu")


# ============================================================
# VALIDATION HELPERS
# ============================================================

def _validate_scalers(scaler_X, scaler_y, company):
    if (
        not hasattr(scaler_X, "transform")
        or not hasattr(scaler_X, "scale_")
    ):
        raise RuntimeError(
            f"{company}: feature scaler is invalid or not fitted."
        )

    if (
        not hasattr(scaler_y, "inverse_transform")
        or not hasattr(scaler_y, "scale_")
    ):
        raise RuntimeError(
            f"{company}: target scaler is invalid or not fitted."
        )


def _validate_prediction_outputs(
    pred_returns,
    probs,
    company,
):
    pred_returns = np.asarray(
        pred_returns,
        dtype=float,
    )

    probs = np.asarray(
        probs,
        dtype=float,
    )

    if pred_returns.shape != (len(HORIZONS),):
        raise RuntimeError(
            f"{company}: expected {len(HORIZONS)} "
            f"return predictions; received shape "
            f"{pred_returns.shape}."
        )

    if probs.shape != (
        len(HORIZONS),
        len(TREND_LABELS),
    ):
        raise RuntimeError(
            f"{company}: expected trend probabilities "
            f"with shape "
            f"({len(HORIZONS)}, {len(TREND_LABELS)}); "
            f"received {probs.shape}."
        )

    if not np.all(np.isfinite(pred_returns)):
        raise RuntimeError(
            f"{company}: model generated non-finite "
            "return predictions."
        )

    if not np.all(np.isfinite(probs)):
        raise RuntimeError(
            f"{company}: model generated non-finite "
            "trend probabilities."
        )

    # Guard against small numerical issues.
    probs = np.clip(
        probs,
        0.0,
        1.0,
    )

    row_sums = probs.sum(
        axis=1,
        keepdims=True,
    )

    if np.any(row_sums <= 0):
        raise RuntimeError(
            f"{company}: invalid trend probability "
            "distribution."
        )

    # Normalize probabilities for every horizon.
    probs = probs / row_sums

    return pred_returns, probs


# ============================================================
# SCALER LOADING
# ============================================================

def _load_scalers(company):

    scaler_X_path = os.path.join(
        MODEL_DIR,
        f"{company}_scaler_X.pkl",
    )

    scaler_y_path = os.path.join(
        MODEL_DIR,
        f"{company}_scaler.pkl",
    )

    if (
        not os.path.isfile(scaler_X_path)
        or not os.path.isfile(scaler_y_path)
    ):
        raise RuntimeError(
            f"{company}: trained scaler artifacts "
            "are missing. Train the model first."
        )

    try:
        scaler_X = joblib.load(
            scaler_X_path,
        )

        scaler_y = joblib.load(
            scaler_y_path,
        )

    except Exception as exc:
        raise RuntimeError(
            f"{company}: scaler loading failed: {exc}"
        ) from exc

    _validate_scalers(
        scaler_X,
        scaler_y,
        company,
    )

    return scaler_X, scaler_y


# ============================================================
# REALTIME PRICE
# ============================================================

def _get_live_price(company):

    try:
        realtime = get_realtime_price(
            company,
        )

    except Exception as exc:
        raise RuntimeError(
            f"{company}: realtime price retrieval "
            f"failed: {exc}"
        ) from exc

    if not isinstance(
        realtime,
        dict,
    ):
        raise RuntimeError(
            f"{company}: invalid realtime price response."
        )

    try:
        price = float(
            realtime.get("price"),
        )

    except (
        TypeError,
        ValueError,
    ) as exc:
        raise RuntimeError(
            f"{company}: realtime price is invalid."
        ) from exc

    if (
        not np.isfinite(price)
        or price <= 0
    ):
        raise RuntimeError(
            f"{company}: realtime price unavailable."
        )

    return price, realtime


# ============================================================
# PREDICTION SERVICE
# ============================================================

@torch.no_grad()
def get_predictions(company: str):

    company = str(
        company or ""
    ).upper().strip()

    if not company:
        raise ValueError(
            "Company symbol cannot be empty."
        )

    # --------------------------------------------------------
    # LOAD SCALERS
    # --------------------------------------------------------

    scaler_X, scaler_y = _load_scalers(
        company,
    )

    # --------------------------------------------------------
    # BUILD LATEST INPUT SEQUENCE
    # --------------------------------------------------------

    try:
        (
            _,
            _,
            _,
            _,
            _,
            latest_x,
            latest_s,
            daily_close,
            latest_date,
        ) = build_datasets(
            company,
            sentiment_series=None,
            scaler_X=scaler_X,
            scaler_y=scaler_y,
            return_latest=True,
        )

    except Exception as exc:
        raise RuntimeError(
            f"{company}: failed to prepare "
            f"inference data: {exc}"
        ) from exc

    # Validate feature sequence.
    if (
        not isinstance(latest_x, torch.Tensor)
        or latest_x.ndim != 3
    ):
        raise RuntimeError(
            f"{company}: invalid latest feature sequence."
        )

    if latest_x.shape[0] != 1:
        raise RuntimeError(
            f"{company}: inference must contain "
            "exactly one sample."
        )

    # Validate sentiment input.
    if (
        not isinstance(latest_s, torch.Tensor)
        or latest_s.ndim != 2
    ):
        raise RuntimeError(
            f"{company}: invalid sentiment input shape."
        )

    if not torch.isfinite(
        latest_x
    ).all():
        raise RuntimeError(
            f"{company}: feature input contains "
            "non-finite values."
        )

    if not torch.isfinite(
        latest_s
    ).all():
        raise RuntimeError(
            f"{company}: sentiment input contains "
            "non-finite values."
        )

    # --------------------------------------------------------
    # REALTIME PRICE
    # --------------------------------------------------------

    live_price, realtime = _get_live_price(
        company,
    )

    # --------------------------------------------------------
    # LOAD ENSEMBLE
    # --------------------------------------------------------

    input_size = int(
        latest_x.shape[-1]
    )

    try:
        models, _, _ = load_ensemble(
            company,
            input_size,
        )

    except Exception as exc:
        raise RuntimeError(
            f"{company}: trained ensemble failed "
            "to load. Saved artifacts may be "
            "incompatible; retrain if needed. "
            f"Original error: {exc}"
        ) from exc

    if not models:
        raise RuntimeError(
            f"{company}: ensemble is empty."
        )

    # --------------------------------------------------------
    # PREPARE INFERENCE INPUT
    # --------------------------------------------------------

    latest_x = latest_x.to(
        INFERENCE_DEVICE,
    )

    latest_s = latest_s.to(
        INFERENCE_DEVICE,
    )

    fold_returns = []
    fold_probabilities = []

    # --------------------------------------------------------
    # MODEL INFERENCE
    # --------------------------------------------------------

    for fold_index, model in enumerate(
        models,
    ):

        model = model.to(
            INFERENCE_DEVICE,
        )

        model.eval()

        try:
            pred_price, pred_trend = model(
                latest_x,
                latest_s,
            )

        except Exception as exc:
            raise RuntimeError(
                f"{company}: inference failed for "
                f"ensemble model {fold_index + 1}: {exc}"
            ) from exc

        # Validate regression output.
        if pred_price.shape != (
            1,
            len(HORIZONS),
        ):
            raise RuntimeError(
                f"{company}: unexpected return output "
                f"shape from fold {fold_index + 1}: "
                f"{tuple(pred_price.shape)}."
            )

        # Validate classification output.
        if pred_trend.shape != (
            1,
            len(HORIZONS),
            len(TREND_LABELS),
        ):
            raise RuntimeError(
                f"{company}: unexpected trend output "
                f"shape from fold {fold_index + 1}: "
                f"{tuple(pred_trend.shape)}."
            )

        # Reject invalid model outputs.
        if (
            not torch.isfinite(pred_price).all()
            or not torch.isfinite(pred_trend).all()
        ):
            raise RuntimeError(
                f"{company}: model fold "
                f"{fold_index + 1} returned "
                "non-finite values."
            )

        fold_returns.append(
            pred_price,
        )

        fold_probabilities.append(
            torch.softmax(
                pred_trend,
                dim=-1,
            ),
        )

    # --------------------------------------------------------
    # ENSEMBLE AGGREGATION
    # --------------------------------------------------------

    # Equal-weight averaging across ensemble folds.
    pred_scaled = torch.stack(
        fold_returns,
        dim=0,
    ).mean(
        dim=0,
    )

    trend_probs = torch.stack(
        fold_probabilities,
        dim=0,
    ).mean(
        dim=0,
    )

    # --------------------------------------------------------
    # INVERSE SCALING
    # --------------------------------------------------------

    try:
        pred_returns = scaler_y.inverse_transform(
            pred_scaled.detach().cpu().numpy(),
        )[0]

    except Exception as exc:
        raise RuntimeError(
            f"{company}: target inverse scaling "
            f"failed: {exc}"
        ) from exc

    probs = trend_probs[
        0
    ].detach().cpu().numpy()

    # Validate final model outputs.
    pred_returns, probs = _validate_prediction_outputs(
        pred_returns,
        probs,
        company,
    )

    # --------------------------------------------------------
    # BUILD PREDICTION RESPONSE
    # --------------------------------------------------------

    predictions = {}

    for i, horizon in enumerate(
        HORIZONS,
    ):

        predicted_return = float(
            pred_returns[i],
        )

        # Apply model return to the latest live price.
        predicted_price = (
            live_price
            * (
                1.0
                + predicted_return
            )
        )

        # ----------------------------------------------------
        # TREND FROM PRICE FORECAST
        # ----------------------------------------------------

        if predicted_return > TREND_THRESHOLD:
            trend_key = "up"

        elif predicted_return < -TREND_THRESHOLD:
            trend_key = "down"

        else:
            trend_key = "neutral"

        # ----------------------------------------------------
        # ORIGINAL CLASSIFIER SIGNAL
        # ----------------------------------------------------

        classifier_trend_index = int(
            np.argmax(
                probs[i],
            ),
        )

        classifier_trend_key = TREND_LABELS[
            classifier_trend_index
        ]

        # Whether the independent classifier disagrees
        # with the price-based trend.
        model_disagreement = (
            trend_key != classifier_trend_key
        )

        predictions[
            str(horizon)
        ] = {

            "horizon_days": horizon,

            "predicted_price": round(
                float(predicted_price),
                2,
            ),

            "current_price": round(
                float(live_price),
                2,
            ),

            "predicted_return_pct": round(
                predicted_return * 100.0,
                3,
            ),

            # Display trend derived from predicted return.
            "trend_key": trend_key,

            "trend": {
                "down": "DOWN ↓",
                "neutral": "NEUTRAL →",
                "up": "UP ↑",
            }[trend_key],

            # Original independent classifier result.
            "classifier_trend_key": classifier_trend_key,

            "classifier_trend": {
                "down": "DOWN ↓",
                "neutral": "NEUTRAL →",
                "up": "UP ↑",
            }[classifier_trend_key],

            "model_disagreement": model_disagreement,

            # Original classifier probabilities retained.
            "confidence": {

                "down": round(
                    float(probs[i, 0] * 100.0),
                    2,
                ),

                "neutral": round(
                    float(probs[i, 1] * 100.0),
                    2,
                ),

                "up": round(
                    float(probs[i, 2] * 100.0),
                    2,
                ),

            },

        }

    return predictions
