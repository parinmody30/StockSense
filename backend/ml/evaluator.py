import numpy as np
import torch

from torch.utils.data import DataLoader


HORIZONS = [1, 5, 10, 30]
TREND_LABELS = [0, 1, 2]  # down, neutral, up


# ============================================================
# METRIC UTILITIES
# ============================================================

def _safe_divide(a, b):
    return float(a / b) if b != 0 else 0.0


def _classification_metrics(y_true, y_pred):
    """
    Calculate classification metrics for fixed classes:
    0 = down
    1 = neutral
    2 = up
    """

    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)

    confusion = np.zeros(
        (3, 3),
        dtype=np.int64,
    )

    for true_label, predicted_label in zip(
        y_true,
        y_pred,
    ):

        if (
            true_label in TREND_LABELS
            and predicted_label in TREND_LABELS
        ):

            confusion[
                true_label,
                predicted_label,
            ] += 1

    class_precision = []
    class_recall = []
    class_f1 = []

    for class_id in TREND_LABELS:

        tp = confusion[
            class_id,
            class_id,
        ]

        fp = confusion[
            :,
            class_id,
        ].sum() - tp

        fn = confusion[
            class_id,
            :,
        ].sum() - tp

        precision = _safe_divide(
            tp,
            tp + fp,
        )

        recall = _safe_divide(
            tp,
            tp + fn,
        )

        f1 = _safe_divide(
            2 * precision * recall,
            precision + recall,
        )

        class_precision.append(
            precision,
        )

        class_recall.append(
            recall,
        )

        class_f1.append(
            f1,
        )

    support = confusion.sum(
        axis=1,
    )

    total = confusion.sum()

    accuracy = (
        float(
            np.trace(confusion) / total
        )
        if total > 0
        else 0.0
    )

    balanced_accuracy = (
        float(
            np.mean(
                [
                    class_recall[i]
                    for i in range(3)
                    if support[i] > 0
                ]
            )
        )
        if np.any(support > 0)
        else 0.0
    )

    macro_f1 = float(
        np.mean(
            class_f1,
        )
    )

    weighted_f1 = (
        float(
            np.average(
                class_f1,
                weights=support,
            )
        )
        if total > 0
        else 0.0
    )

    return {
        "accuracy": accuracy,
        "balanced_accuracy": balanced_accuracy,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "precision_down": class_precision[0],
        "precision_neutral": class_precision[1],
        "precision_up": class_precision[2],
        "recall_down": class_recall[0],
        "recall_neutral": class_recall[1],
        "recall_up": class_recall[2],
        "f1_down": class_f1[0],
        "f1_neutral": class_f1[1],
        "f1_up": class_f1[2],
        "support_down": int(support[0]),
        "support_neutral": int(support[1]),
        "support_up": int(support[2]),
        "confusion_matrix": confusion.tolist(),
    }


# ============================================================
# INFERENCE
# ============================================================

@torch.no_grad()
def run_inference(
    models,
    dataset,
    scaler_y,
    scaler_X,
    batch_size=256,
):
    """
    Ensemble inference over a dataset.

    Returns predictions in original return units,
    trend probabilities, true targets and base prices.
    """

    if not models:
        raise ValueError(
            "Cannot run inference: model ensemble is empty."
        )

    if len(dataset) == 0:
        raise ValueError(
            "Cannot run inference on an empty dataset."
        )

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )

    all_pred_returns = []
    all_true_returns = []
    all_pred_trends = []
    all_true_trends = []
    all_base_prices = []

    device = next(
        models[0].parameters()
    ).device

    # Ensure every ensemble member is in evaluation mode.
    for model in models:
        model.eval()

    for (
        x,
        s,
        y_price,
        y_trend,
    ) in loader:

        x = x.to(
            device,
            non_blocking=True,
        )

        s = s.to(
            device,
            non_blocking=True,
        )

        model_predictions = []
        model_trends = []

        for model in models:

            pred_price, pred_trend = model(
                x,
                s,
            )

            model_predictions.append(
                pred_price,
            )

            model_trends.append(
                torch.softmax(
                    pred_trend,
                    dim=-1,
                ),
            )

        # Average regression predictions.
        pred_scaled = torch.stack(
            model_predictions,
            dim=0,
        ).mean(
            dim=0,
        )

        # Average probabilities rather than logits.
        trend_probs = torch.stack(
            model_trends,
            dim=0,
        ).mean(
            dim=0,
        )

        pred_returns = scaler_y.inverse_transform(
            pred_scaled.detach().cpu().numpy(),
        )

        true_returns = scaler_y.inverse_transform(
            y_price.detach().cpu().numpy(),
        )

        # Recover the original Close price.
        last_scaled_close = (
            x[:, -1, 0]
            .detach()
            .cpu()
            .numpy()
        )

        base_prices = (
            last_scaled_close
            * scaler_X.scale_[0]
            + scaler_X.mean_[0]
        )

        all_pred_returns.append(
            pred_returns,
        )

        all_true_returns.append(
            true_returns,
        )

        all_pred_trends.append(
            trend_probs.detach().cpu().numpy(),
        )

        all_true_trends.append(
            y_trend.detach().cpu().numpy(),
        )

        all_base_prices.append(
            base_prices,
        )

    return {
        "pred_returns": np.concatenate(
            all_pred_returns,
            axis=0,
        ),

        "true_returns": np.concatenate(
            all_true_returns,
            axis=0,
        ),

        "trend_probs": np.concatenate(
            all_pred_trends,
            axis=0,
        ),

        "true_trends": np.concatenate(
            all_true_trends,
            axis=0,
        ),

        "base_prices": np.concatenate(
            all_base_prices,
            axis=0,
        ),
    }


# ============================================================
# EVALUATION
# ============================================================

def evaluate(
    models,
    dataset,
    scaler_y,
    scaler_X,
):
    """
    Evaluate ensemble performance for each horizon.

    Includes:
    - Trend accuracy
    - Balanced accuracy
    - Macro F1
    - Weighted F1
    - Class precision/recall/F1
    - Confusion matrix
    - Price MAE
    - Price MAPE
    - Return MAE
    - Zero-return baseline
    - Majority-class baseline
    """

    result = run_inference(
        models,
        dataset,
        scaler_y,
        scaler_X,
    )

    pred_returns = result[
        "pred_returns"
    ]

    true_returns = result[
        "true_returns"
    ]

    trend_probs = result[
        "trend_probs"
    ]

    true_trends = result[
        "true_trends"
    ]

    base_prices = result[
        "base_prices"
    ]

    # --------------------------------------------------------
    # PRICE RECONSTRUCTION
    # --------------------------------------------------------

    pred_prices = (
        base_prices[:, None]
        * (
            1
            + pred_returns
        )
    )

    true_prices = (
        base_prices[:, None]
        * (
            1
            + true_returns
        )
    )

    report = {}

    # --------------------------------------------------------
    # PER-HORIZON METRICS
    # --------------------------------------------------------

    for i, horizon in enumerate(
        HORIZONS,
    ):

        predicted_trends = np.argmax(
            trend_probs[:, i, :],
            axis=1,
        )

        actual_trends = true_trends[
            :,
            i,
        ]

        classification = _classification_metrics(
            actual_trends,
            predicted_trends,
        )

        # ----------------------------------------------------
        # PRICE METRICS
        # ----------------------------------------------------

        price_error = (
            pred_prices[:, i]
            - true_prices[:, i]
        )

        price_mae = float(
            np.mean(
                np.abs(
                    price_error,
                )
            )
        )

        price_rmse = float(
            np.sqrt(
                np.mean(
                    price_error ** 2,
                )
            )
        )

        price_mape = float(
            np.mean(
                np.abs(
                    price_error
                    / np.maximum(
                        np.abs(
                            true_prices[:, i],
                        ),
                        1e-8,
                    )
                )
            )
            * 100
        )

        # ----------------------------------------------------
        # RETURN METRICS
        # ----------------------------------------------------

        return_error = (
            pred_returns[:, i]
            - true_returns[:, i]
        )

        return_mae = float(
            np.mean(
                np.abs(
                    return_error,
                )
            )
        )

        return_rmse = float(
            np.sqrt(
                np.mean(
                    return_error ** 2,
                )
            )
        )

        # ----------------------------------------------------
        # ZERO-RETURN BASELINE
        # ----------------------------------------------------

        zero_return_mae = float(
            np.mean(
                np.abs(
                    true_returns[:, i],
                )
            )
        )

        zero_return_price_mae = float(
            np.mean(
                np.abs(
                    base_prices
                    - true_prices[:, i],
                )
            )
        )

        # ----------------------------------------------------
        # MAJORITY-CLASS BASELINE
        # ----------------------------------------------------

        class_counts = np.bincount(
            actual_trends,
            minlength=3,
        )

        majority_class = int(
            np.argmax(
                class_counts,
            )
        )

        majority_accuracy = float(
            np.mean(
                actual_trends
                == majority_class
            )
        )

        # ----------------------------------------------------
        # REPORT
        # ----------------------------------------------------

        report[
            f"{horizon}d"
        ] = {

            # Existing metric names preserved
            "trend_accuracy": classification[
                "accuracy"
            ],

            "price_mape": price_mape,

            "price_mae": price_mae,

            "return_mae": return_mae,

            # New metrics
            "trend_balanced_accuracy": classification[
                "balanced_accuracy"
            ],

            "trend_macro_f1": classification[
                "macro_f1"
            ],

            "trend_weighted_f1": classification[
                "weighted_f1"
            ],

            "trend_precision": {
                "down": classification[
                    "precision_down"
                ],

                "neutral": classification[
                    "precision_neutral"
                ],

                "up": classification[
                    "precision_up"
                ],
            },

            "trend_recall": {
                "down": classification[
                    "recall_down"
                ],

                "neutral": classification[
                    "recall_neutral"
                ],

                "up": classification[
                    "recall_up"
                ],
            },

            "trend_f1": {
                "down": classification[
                    "f1_down"
                ],

                "neutral": classification[
                    "f1_neutral"
                ],

                "up": classification[
                    "f1_up"
                ],
            },

            "class_distribution": {
                "down": classification[
                    "support_down"
                ],

                "neutral": classification[
                    "support_neutral"
                ],

                "up": classification[
                    "support_up"
                ],
            },

            "confusion_matrix": classification[
                "confusion_matrix"
            ],

            "price_rmse": price_rmse,

            "return_rmse": return_rmse,

            "baseline": {
                "zero_return_mae": zero_return_mae,

                "zero_return_price_mae": (
                    zero_return_price_mae
                ),

                "majority_class": majority_class,

                "majority_class_accuracy": (
                    majority_accuracy
                ),
            },
        }

    # --------------------------------------------------------
    # OVERALL METRICS
    # --------------------------------------------------------

    report["overall"] = {

        "trend_accuracy": float(
            np.mean(
                [
                    report[
                        f"{h}d"
                    ][
                        "trend_accuracy"
                    ]
                    for h in HORIZONS
                ]
            )
        ),

        "trend_balanced_accuracy": float(
            np.mean(
                [
                    report[
                        f"{h}d"
                    ][
                        "trend_balanced_accuracy"
                    ]
                    for h in HORIZONS
                ]
            )
        ),

        "trend_macro_f1": float(
            np.mean(
                [
                    report[
                        f"{h}d"
                    ][
                        "trend_macro_f1"
                    ]
                    for h in HORIZONS
                ]
            )
        ),

        "trend_weighted_f1": float(
            np.mean(
                [
                    report[
                        f"{h}d"
                    ][
                        "trend_weighted_f1"
                    ]
                    for h in HORIZONS
                ]
            )
        ),

        "price_mape": float(
            np.mean(
                [
                    report[
                        f"{h}d"
                    ][
                        "price_mape"
                    ]
                    for h in HORIZONS
                ]
            )
        ),

        "price_mae": float(
            np.mean(
                [
                    report[
                        f"{h}d"
                    ][
                        "price_mae"
                    ]
                    for h in HORIZONS
                ]
            )
        ),

        "price_rmse": float(
            np.mean(
                [
                    report[
                        f"{h}d"
                    ][
                        "price_rmse"
                    ]
                    for h in HORIZONS
                ]
            )
        ),

        "return_mae": float(
            np.mean(
                [
                    report[
                        f"{h}d"
                    ][
                        "return_mae"
                    ]
                    for h in HORIZONS
                ]
            )
        ),

        "return_rmse": float(
            np.mean(
                [
                    report[
                        f"{h}d"
                    ][
                        "return_rmse"
                    ]
                    for h in HORIZONS
                ]
            )
        ),
    }

    return report