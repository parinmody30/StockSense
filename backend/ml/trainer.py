# trainer.py — optimized, reliable ensemble training

import os
import copy
import pickle
import random
import tempfile

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from config import (
    DEVICE,
    EPOCHS,
    BATCH_SIZE,
    LEARNING_RATE,
    WEIGHT_DECAY,
    GRAD_CLIP,
    PATIENCE,
    TREND_LOSS_WEIGHT,
    PRICE_LOSS_WEIGHT,
    ENSEMBLE_FOLDS,
    MODEL_DIR,
    LOG_DIR,
)

from .model import HybridStockModel, HybridLoss


# ============================================================
# REPRODUCIBILITY
# ============================================================

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ============================================================
# UTILITIES
# ============================================================

def _atomic_torch_save(data, path):
    """
    Save checkpoint atomically to avoid corrupted files
    if saving is interrupted.
    """

    directory = os.path.dirname(path)
    os.makedirs(directory, exist_ok=True)

    fd, temp_path = tempfile.mkstemp(
        dir=directory,
        suffix=".tmp",
    )

    os.close(fd)

    try:
        torch.save(data, temp_path)
        os.replace(temp_path, path)

    except Exception:
        if os.path.exists(temp_path):
            os.remove(temp_path)

        raise


def _cpu_state_dict(model):
    """
    Convert model parameters to CPU tensors before saving.
    This makes saved artifacts device-independent.
    """

    return {
        key: value.detach().cpu().clone()
        for key, value in model.state_dict().items()
    }


def _calculate_epoch_loss(
    total_loss,
    total_price_loss,
    total_trend_loss,
    total_samples,
):
    """
    Calculate sample-weighted average losses.

    This prevents a smaller final batch from having
    the same weight as a full batch.
    """

    if total_samples == 0:
        return 0.0, 0.0, 0.0

    return (
        total_loss / total_samples,
        total_price_loss / total_samples,
        total_trend_loss / total_samples,
    )


# ============================================================
# SINGLE MODEL TRAINING
# ============================================================

def train_one_fold(
    model,
    ds_train,
    ds_val,
    fold_id,
    company,
):

    if len(ds_train) == 0:
        raise ValueError(
            f"Fold {fold_id}: training dataset is empty."
        )

    if len(ds_val) == 0:
        raise ValueError(
            f"Fold {fold_id}: validation dataset is empty."
        )

    model = model.to(DEVICE)

    criterion = HybridLoss(
        PRICE_LOSS_WEIGHT,
        TREND_LOSS_WEIGHT,
    )

    train_loader = DataLoader(
        ds_train,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=(
            torch.cuda.is_available()
            and str(DEVICE).startswith("cuda")
        ),
        drop_last=False,
    )

    val_loader = DataLoader(
        ds_val,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=(
            torch.cuda.is_available()
            and str(DEVICE).startswith("cuda")
        ),
        drop_last=False,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=5,
        min_lr=1e-6,
    )

    best_val_loss = float("inf")
    best_state = None
    no_improve = 0

    history = []

    os.makedirs(
        MODEL_DIR,
        exist_ok=True,
    )

    os.makedirs(
        LOG_DIR,
        exist_ok=True,
    )

    checkpoint_path = os.path.join(
        MODEL_DIR,
        f"{company}_fold{fold_id}.pt",
    )

    # ========================================================
    # TRAINING LOOP
    # ========================================================

    for epoch in range(1, EPOCHS + 1):

        # ----------------------------------------------------
        # TRAIN
        # ----------------------------------------------------

        model.train()

        train_loss_total = 0.0
        train_price_total = 0.0
        train_trend_total = 0.0

        train_samples = 0

        for xb, sb, yp, yt in train_loader:

            xb = xb.to(
                DEVICE,
                non_blocking=True,
            )

            sb = sb.to(
                DEVICE,
                non_blocking=True,
            )

            yp = yp.to(
                DEVICE,
                non_blocking=True,
            )

            yt = yt.to(
                DEVICE,
                non_blocking=True,
            )

            batch_size = xb.size(0)

            optimizer.zero_grad(
                set_to_none=True,
            )

            pred_price, pred_trend = model(
                xb,
                sb,
            )

            loss, price_loss, trend_loss = criterion(
                pred_price,
                pred_trend,
                yp,
                yt,
            )

            if not torch.isfinite(loss):

                raise RuntimeError(
                    f"Non-finite training loss detected "
                    f"in fold {fold_id}, epoch {epoch}."
                )

            loss.backward()

            nn.utils.clip_grad_norm_(
                model.parameters(),
                GRAD_CLIP,
            )

            optimizer.step()

            train_loss_total += (
                loss.item()
                * batch_size
            )

            train_price_total += (
                price_loss.item()
                * batch_size
            )

            train_trend_total += (
                trend_loss.item()
                * batch_size
            )

            train_samples += batch_size

        (
            train_loss,
            train_price_loss,
            train_trend_loss,
        ) = _calculate_epoch_loss(
            train_loss_total,
            train_price_total,
            train_trend_total,
            train_samples,
        )

        # ----------------------------------------------------
        # VALIDATION
        # ----------------------------------------------------

        model.eval()

        val_loss_total = 0.0
        val_price_total = 0.0
        val_trend_total = 0.0

        val_samples = 0

        with torch.no_grad():

            for xb, sb, yp, yt in val_loader:

                xb = xb.to(
                    DEVICE,
                    non_blocking=True,
                )

                sb = sb.to(
                    DEVICE,
                    non_blocking=True,
                )

                yp = yp.to(
                    DEVICE,
                    non_blocking=True,
                )

                yt = yt.to(
                    DEVICE,
                    non_blocking=True,
                )

                batch_size = xb.size(0)

                pred_price, pred_trend = model(
                    xb,
                    sb,
                )

                loss, price_loss, trend_loss = criterion(
                    pred_price,
                    pred_trend,
                    yp,
                    yt,
                )

                if not torch.isfinite(loss):

                    raise RuntimeError(
                        f"Non-finite validation loss detected "
                        f"in fold {fold_id}, epoch {epoch}."
                    )

                val_loss_total += (
                    loss.item()
                    * batch_size
                )

                val_price_total += (
                    price_loss.item()
                    * batch_size
                )

                val_trend_total += (
                    trend_loss.item()
                    * batch_size
                )

                val_samples += batch_size

        (
            val_loss,
            val_price_loss,
            val_trend_loss,
        ) = _calculate_epoch_loss(
            val_loss_total,
            val_price_total,
            val_trend_total,
            val_samples,
        )

        scheduler.step(
            val_loss,
        )

        current_lr = optimizer.param_groups[0]["lr"]

        history.append({
            "epoch": epoch,

            "train_loss": train_loss,
            "train_price_loss": train_price_loss,
            "train_trend_loss": train_trend_loss,

            "val_loss": val_loss,
            "val_price_loss": val_price_loss,
            "val_trend_loss": val_trend_loss,

            "lr": current_lr,
        })

        # ----------------------------------------------------
        # BEST MODEL CHECKPOINT
        # ----------------------------------------------------

        if val_loss < best_val_loss:

            best_val_loss = val_loss

            best_state = _cpu_state_dict(
                model,
            )

            _atomic_torch_save(
                best_state,
                checkpoint_path,
            )

            no_improve = 0

        else:

            no_improve += 1

        # ----------------------------------------------------
        # LOGGING
        # ----------------------------------------------------

        if (
            epoch == 1
            or epoch % 10 == 0
        ):

            print(
                f"[Fold {fold_id}] "
                f"Epoch {epoch}/{EPOCHS} | "
                f"Train Loss: {train_loss:.5f} | "
                f"Val Loss: {val_loss:.5f} | "
                f"Price: {val_price_loss:.5f} | "
                f"Trend: {val_trend_loss:.5f} | "
                f"LR: {current_lr:.2e}"
            )

        # ----------------------------------------------------
        # EARLY STOPPING
        # ----------------------------------------------------

        if no_improve >= PATIENCE:

            print(
                f"[Fold {fold_id}] "
                f"Early stopping at epoch {epoch}."
            )

            break

    # ========================================================
    # RESTORE BEST MODEL
    # ========================================================

    if best_state is not None:

        model.load_state_dict(
            best_state,
        )

    model.eval()

    # ========================================================
    # SAVE TRAINING HISTORY
    # ========================================================

    history_path = os.path.join(
        LOG_DIR,
        f"{company}_fold{fold_id}_history.csv",
    )

    pd.DataFrame(
        history,
    ).to_csv(
        history_path,
        index=False,
    )

    print(
        f"[Fold {fold_id}] "
        f"Best validation loss: {best_val_loss:.6f}"
    )

    return {
        "fold": fold_id,
        "best_val_loss": best_val_loss,
        "history": history,
        "checkpoint": checkpoint_path,
        "history_path": history_path,
        "epochs_trained": len(history),
    }


# ============================================================
# ENSEMBLE TRAINING
# ============================================================

def train_ensemble(
    datasets,
    company,
    input_size,
):

    models = []
    results = []

    if len(datasets["train"]) != ENSEMBLE_FOLDS:

        raise ValueError(
            f"Expected {ENSEMBLE_FOLDS} training folds, "
            f"received {len(datasets['train'])}."
        )

    if len(datasets["val"]) != ENSEMBLE_FOLDS:

        raise ValueError(
            f"Expected {ENSEMBLE_FOLDS} validation folds, "
            f"received {len(datasets['val'])}."
        )

    for fold_id in range(ENSEMBLE_FOLDS):

        print(
            f"\n{'=' * 60}\n"
            f"TRAINING ENSEMBLE MEMBER "
            f"{fold_id + 1}/{ENSEMBLE_FOLDS}\n"
            f"{'=' * 60}"
        )

        set_seed(
            42 + fold_id,
        )

        model = HybridStockModel(
            input_size=input_size,
        ).to(
            DEVICE,
        )

        result = train_one_fold(
            model=model,

            ds_train=datasets["train"][fold_id],

            ds_val=datasets["val"][fold_id],

            fold_id=fold_id + 1,

            company=company,
        )

        models.append(
            model,
        )

        results.append(
            result,
        )

        print(
            f"Ensemble member {fold_id + 1} "
            f"best validation loss: "
            f"{result['best_val_loss']:.6f}"
        )

    print(
        f"\nSuccessfully trained "
        f"{len(models)} ensemble members."
    )

    return models, results


# ============================================================
# SAVE ENSEMBLE
# ============================================================

def save_ensemble(
    fold_models,
    gb_price,
    gb_trend,
    company,
):

    os.makedirs(
        MODEL_DIR,
        exist_ok=True,
    )

    path = os.path.join(
        MODEL_DIR,
        f"{company}_ensemble.pkl",
    )

    payload = {
        "company": company,

        "model_states": [
            _cpu_state_dict(model)
            for model in fold_models
        ],

        "gb_price": None,
        "gb_trend": None,

        "version": "corrected_v4",

        "stacking_enabled": False,
        "swa_enabled": False,

        "ensemble_size": len(fold_models),

        "metadata": {
            "device_independent": True,
            "model_class": "HybridStockModel",
        },
    }

    fd, temp_path = tempfile.mkstemp(
        dir=MODEL_DIR,
        suffix=".tmp",
    )

    os.close(fd)

    try:

        with open(
            temp_path,
            "wb",
        ) as f:

            pickle.dump(
                payload,
                f,
                protocol=pickle.HIGHEST_PROTOCOL,
            )

        os.replace(
            temp_path,
            path,
        )

    except Exception:

        if os.path.exists(temp_path):
            os.remove(temp_path)

        raise

    print(
        f"Ensemble saved successfully: {path}"
    )

    return path


# ============================================================
# LOAD ENSEMBLE
# ============================================================

def load_ensemble(
    company,
    input_size,
):

    path = os.path.join(
        MODEL_DIR,
        f"{company}_ensemble.pkl",
    )

    if not os.path.exists(path):

        raise FileNotFoundError(
            f"Ensemble file not found: {path}"
        )

    with open(
        path,
        "rb",
    ) as f:

        payload = pickle.load(
            f,
        )

    if "model_states" not in payload:

        raise ValueError(
            "Invalid ensemble file: "
            "'model_states' missing."
        )

    model_states = payload[
        "model_states"
    ]

    if not model_states:

        raise ValueError(
            "Ensemble contains no model states."
        )

    models = []

    for index, state in enumerate(
        model_states,
        start=1,
    ):

        model = HybridStockModel(
            input_size=input_size,
        )

        model.load_state_dict(
            state,
            strict=True,
        )

        model = model.to(
            DEVICE,
        )

        model.eval()

        models.append(
            model,
        )

    print(
        f"Loaded {len(models)} ensemble members "
        f"for {company}."
    )

    return (
        models,
        payload.get("gb_price"),
        payload.get("gb_trend"),
    )