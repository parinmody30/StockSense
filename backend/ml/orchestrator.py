import os
import json
import tempfile
import joblib
import torch
import numpy as np

from torch.utils.data import Subset

from ml.data_pipeline import build_datasets
from ml.trainer import train_ensemble, save_ensemble, load_ensemble
from ml.evaluator import evaluate
from config import MODEL_DIR


HORIZONS = [1, 5, 10, 30]
MAX_HORIZON = max(HORIZONS)
ENSEMBLE_SIZE = 5


def _build_chronological_folds(
    dataset,
    n_splits=ENSEMBLE_SIZE,
    purge_gap=MAX_HORIZON,
):
    """
    Create expanding-window chronological folds.

    Each fold has:
    - A progressively larger training window
    - A chronological validation window
    - A purge gap between train and validation
    - No random shuffling

    The folds are used to train independent ensemble members.
    """

    dataset_size = len(dataset)

    min_train_size = max(
        500,
        int(dataset_size * 0.40),
    )

    remaining = dataset_size - min_train_size - purge_gap

    if remaining <= 0:
        raise ValueError(
            "Dataset is too small to create chronological folds. "
            f"Dataset size={dataset_size}, "
            f"minimum training size={min_train_size}, "
            f"purge gap={purge_gap}"
        )

    val_size = remaining // n_splits

    if val_size <= 0:
        raise ValueError(
            f"Unable to create {n_splits} folds "
            f"from dataset size {dataset_size}"
        )

    folds = []

    for fold_idx in range(n_splits):

        val_start = (
            min_train_size
            + purge_gap
            + fold_idx * val_size
        )

        if fold_idx == n_splits - 1:
            val_end = dataset_size
        else:
            val_end = val_start + val_size

        train_end = val_start - purge_gap

        train_indices = range(0, train_end)
        val_indices = range(val_start, val_end)

        train_subset = Subset(
            dataset,
            train_indices,
        )

        val_subset = Subset(
            dataset,
            val_indices,
        )

        folds.append({
            "train": train_subset,
            "val": val_subset,
            "train_size": len(train_subset),
            "val_size": len(val_subset),
            "fold": fold_idx + 1,
        })

    return folds


def _save_json_atomic(path, data):
    """
    Write JSON safely using a temporary file
    before replacing the destination.
    """

    directory = os.path.dirname(path)

    os.makedirs(directory, exist_ok=True)

    fd, temp_path = tempfile.mkstemp(
        dir=directory,
        suffix=".tmp",
    )

    try:
        with os.fdopen(
            fd,
            "w",
            encoding="utf-8",
        ) as f:
            json.dump(
                data,
                f,
                indent=2,
                ensure_ascii=False,
            )

        os.replace(
            temp_path,
            path,
        )

    except Exception:
        if os.path.exists(temp_path):
            os.remove(temp_path)

        raise


def _safe_float(value):
    """
    Convert a value to a finite Python float.
    """

    value = float(value)

    if not np.isfinite(value):
        return 0.0

    return value


def run_pipeline(
    company,
    mode="auto",
):
    """
    Stock prediction pipeline.

    Modes:
        auto:
            Load an existing compatible model.
            Train if no usable model exists.

        train:
            Force fresh model training.

        evaluate:
            Load an existing model and evaluate it.

        predict:
            Load an existing model and generate predictions.
    """

    company = company.upper().strip()
    mode = mode.lower().strip()

    valid_modes = {
        "auto",
        "train",
        "evaluate",
        "predict",
    }

    if mode not in valid_modes:
        raise ValueError(
            f"Invalid mode '{mode}'. "
            f"Valid modes: {valid_modes}"
        )

    if not company:
        raise ValueError(
            "Company symbol cannot be empty."
        )

    os.makedirs(
        MODEL_DIR,
        exist_ok=True,
    )

    model_path = os.path.join(
        MODEL_DIR,
        f"{company}_ensemble.pkl",
    )

    scaler_X_path = os.path.join(
        MODEL_DIR,
        f"{company}_scaler_X.pkl",
    )

    scaler_y_path = os.path.join(
        MODEL_DIR,
        f"{company}_scaler.pkl",
    )

    model_exists = os.path.exists(
        model_path,
    )

    scalers_exist = (
        os.path.exists(scaler_X_path)
        and os.path.exists(scaler_y_path)
    )

    # --------------------------------------------------
    # LOAD EXISTING SCALERS
    # --------------------------------------------------

    scaler_X = None
    scaler_y = None

    if model_exists and scalers_exist:

        try:
            scaler_X = joblib.load(
                scaler_X_path,
            )

            scaler_y = joblib.load(
                scaler_y_path,
            )

        except Exception as e:

            print(
                f"Scaler loading failed: {e}"
            )

            scaler_X = None
            scaler_y = None

    # --------------------------------------------------
    # BUILD DATASETS
    # --------------------------------------------------

    (
        ds_train,
        ds_val,
        ds_test,
        scaler_X,
        scaler_y,
        latest_x,
        latest_s,
        latest_close,
        latest_date,
    ) = build_datasets(
        company,
        sentiment_series=None,
        scaler_X=scaler_X,
        scaler_y=scaler_y,
        return_latest=True,
    )

    input_size = latest_x.shape[-1]

    print(
        f"\nPipeline initialized for {company}"
    )

    print(
        f"Latest data date: {latest_date}"
    )

    print(
        f"Latest close: ₹{latest_close:.2f}"
    )

    print(
        f"Input features: {input_size}"
    )

    # --------------------------------------------------
    # LOAD MODEL
    # --------------------------------------------------

    models = None

    should_train = (
        mode == "train"
        or not model_exists
        or not scalers_exist
    )

    if mode in {
        "evaluate",
        "predict",
    }:

        if not model_exists or not scalers_exist:

            raise FileNotFoundError(
                f"Existing model or scaler files "
                f"are missing for {company}."
            )

    if not should_train:

        try:

            print(
                f"\nLoading existing ensemble for {company}..."
            )

            models, _, _ = load_ensemble(
                company,
                input_size,
            )

            if not models:

                models = None

                print(
                    "Loaded ensemble is empty."
                )

        except Exception as e:

            print(
                f"Model loading failed: {e}"
            )

            models = None

            if mode in {
                "evaluate",
                "predict",
            }:

                raise RuntimeError(
                    "Unable to load the existing model."
                ) from e

    # --------------------------------------------------
    # TRAIN MODEL
    # --------------------------------------------------

    if models is None:

        if mode in {
            "evaluate",
            "predict",
        }:

            raise RuntimeError(
                "Model is unavailable. "
                "Training must be completed first."
            )

        print(
            f"\n{'=' * 60}"
        )

        print(
            f"TRAINING ENSEMBLE: {company}"
        )

        print(
            f"{'=' * 60}"
        )

        # Build genuine chronological folds
        folds = _build_chronological_folds(
            ds_train,
            n_splits=ENSEMBLE_SIZE,
            purge_gap=MAX_HORIZON,
        )

        print(
            "\nChronological fold configuration:"
        )

        for fold in folds:

            print(
                f"Fold {fold['fold']}: "
                f"Train={fold['train_size']} | "
                f"Validation={fold['val_size']}"
            )

        datasets = {
            "train": [
                fold["train"]
                for fold in folds
            ],

            "val": [
                fold["val"]
                for fold in folds
            ],

            "test": ds_test,
        }

        trained_models, training_results = train_ensemble(
            datasets,
            company,
            input_size,
        )

        if not trained_models:

            raise RuntimeError(
                f"Training failed for {company}. "
                "No models were returned."
            )

        # Save trained ensemble
        save_ensemble(
            trained_models,
            None,
            None,
            company,
        )

        models = trained_models

        # Save scalers used by the trained model
        joblib.dump(
            scaler_X,
            scaler_X_path,
        )

        joblib.dump(
            scaler_y,
            scaler_y_path,
        )

        print(
            f"\nModel successfully trained and saved: "
            f"{company}"
        )

        if training_results:

            print(
                "\nTraining results:"
            )

            print(
                json.dumps(
                    training_results,
                    indent=2,
                    default=str,
                )
            )

    # --------------------------------------------------
    # MOVE MODELS TO CPU FOR EVALUATION/INFERENCE
    # --------------------------------------------------

    for model in models:

        model.to(
            torch.device("cpu"),
        )

        model.eval()

    # --------------------------------------------------
    # EVALUATION
    # --------------------------------------------------

    report = None

    if mode != "predict":

        print(
            f"\nEvaluating {company}..."
        )

        report = evaluate(
            models,
            ds_test,
            scaler_y,
            scaler_X,
        )

        if not report:

            raise RuntimeError(
                "Evaluation returned an empty report."
            )

    # --------------------------------------------------
    # LATEST PREDICTIONS
    # --------------------------------------------------

    predictions_raw = []
    trends_raw = []

    latest_x = latest_x.to(
        torch.device("cpu"),
    )

    latest_s = latest_s.to(
        torch.device("cpu"),
    )

    with torch.no_grad():

        for model in models:

            model.eval()

            price_prediction, trend_prediction = model(
                latest_x,
                latest_s,
            )

            predictions_raw.append(
                price_prediction,
            )

            trends_raw.append(
                torch.softmax(
                    trend_prediction,
                    dim=-1,
                ),
            )

    # Average ensemble predictions
    prediction_scaled = torch.stack(
        predictions_raw,
        dim=0,
    ).mean(
        dim=0,
    )

    trend_probs = torch.stack(
        trends_raw,
        dim=0,
    ).mean(
        dim=0,
    )

    prediction_scaled = (
        prediction_scaled
        .detach()
        .cpu()
        .numpy()
    )

    predicted_returns = scaler_y.inverse_transform(
        prediction_scaled,
    )[0]

    trend_probs = (
        trend_probs[0]
        .detach()
        .cpu()
        .numpy()
    )

    # --------------------------------------------------
    # FORMAT PREDICTIONS
    # --------------------------------------------------

    cache_predictions = {}

    trend_labels = [
        "down",
        "neutral",
        "up",
    ]

    for i, horizon in enumerate(HORIZONS):

        predicted_return = _safe_float(
            predicted_returns[i],
        )

        predicted_price = (
            latest_close
            * (
                1.0
                + predicted_return
            )
        )

        probabilities = trend_probs[i]

        # Normalize probabilities defensively
        probability_sum = probabilities.sum()

        if probability_sum > 0:

            probabilities = (
                probabilities
                / probability_sum
            )

        predicted_trend = trend_labels[
            int(
                np.argmax(
                    probabilities,
                )
            )
        ]

        cache_predictions[
            str(horizon)
        ] = {
            "horizon_days": horizon,

            "predicted_return_pct": round(
                predicted_return * 100,
                3,
            ),

            "predicted_price": round(
                _safe_float(
                    predicted_price,
                ),
                2,
            ),

            "trend_key": predicted_trend,

            "confidence": {
                "down": round(
                    _safe_float(
                        probabilities[0] * 100,
                    ),
                    2,
                ),

                "neutral": round(
                    _safe_float(
                        probabilities[1] * 100,
                    ),
                    2,
                ),

                "up": round(
                    _safe_float(
                        probabilities[2] * 100,
                    ),
                    2,
                ),
            },
        }

    # --------------------------------------------------
    # BUILD OUTPUT
    # --------------------------------------------------

    metrics = {}

    if report is not None:

        overall = report.get(
            "overall",
            {},
        )

        metrics = {
            "trend_accuracy": overall.get(
                "trend_accuracy",
            ),

            "price_mape": overall.get(
                "price_mape",
            ),

            "price_mae": overall.get(
                "price_mae",
            ),

            "return_mae": overall.get(
                "return_mae",
            ),

            "per_horizon": report,
        }

    output = {
        "company": company,

        "latest_data_date": str(
            latest_date,
        ),

        "latest_close": round(
            _safe_float(
                latest_close,
            ),
            2,
        ),

        "predictions": cache_predictions,

        "metrics": metrics,
    }

    # --------------------------------------------------
    # SAVE CACHE
    # --------------------------------------------------

    cache_dir = "cache"

    os.makedirs(
        cache_dir,
        exist_ok=True,
    )

    cache_path = os.path.join(
        cache_dir,
        f"{company}.json",
    )

    _save_json_atomic(
        cache_path,
        output,
    )

    # --------------------------------------------------
    # PRINT RESULTS
    # --------------------------------------------------

    if report is not None:

        print(
            "\nEvaluation:"
        )

        print(
            json.dumps(
                report,
                indent=2,
                default=str,
            )
        )

    print(
        "\nLatest predictions:"
    )

    print(
        json.dumps(
            cache_predictions,
            indent=2,
        )
    )

    print(
        f"\nCache saved: {cache_path}"
    )

    return output