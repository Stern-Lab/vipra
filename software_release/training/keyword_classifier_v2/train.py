# train.py

from __future__ import annotations

import logging
import json
from pathlib import Path

import numpy as np
import pandas as pd
import joblib

from .models import build_model
from .metrics import compute_global_metrics, compute_per_label_metrics


# ============================================================
# Helpers
# ============================================================
def _predict_proba_multilabel(model, X):
    """
    sklearn OneVsRest returns:
      - list of arrays OR
      - 2D array depending on model
    Normalize to (N, L)
    """
    Y_prob = model.predict_proba(X)

    if isinstance(Y_prob, list):
        Y_prob = np.stack([p[:, 1] for p in Y_prob], axis=1)

    return np.asarray(Y_prob, dtype=np.float32)


def _run_diagnostics(df, X, Y, config):
    return {
        "n_samples": int(len(df)),
        "n_labels": int(Y.shape[1]),
        "embedding_dim": int(X.shape[1]),
        "common_cluster_ids": config.common_cluster_ids,
        "embedding_info": df.attrs.get("embedding_info", {}),
    }


def _best_f1_thresholds(Y_true, Y_prob, grid_size: int):
    thresholds = np.linspace(0.0, 1.0, grid_size, dtype=np.float32)
    best_thresholds = np.full(Y_true.shape[1], 0.5, dtype=np.float32)
    best_f1 = np.zeros(Y_true.shape[1], dtype=np.float32)

    for j in range(Y_true.shape[1]):
        yt = Y_true[:, j].astype(bool)
        positives = int(yt.sum())
        if positives == 0:
            continue

        scores = Y_prob[:, j]
        for threshold in thresholds:
            pred = scores >= threshold
            tp = int(np.sum(pred & yt))
            fp = int(np.sum(pred & ~yt))
            fn = positives - tp
            denom = (2 * tp) + fp + fn
            f1 = (2 * tp / denom) if denom else 0.0
            if f1 > best_f1[j]:
                best_f1[j] = f1
                best_thresholds[j] = threshold

    return best_thresholds, best_f1


def _save_thresholds(path: Path, label_names, thresholds, train_f1):
    df = pd.DataFrame({
        "label": label_names,
        "threshold": thresholds.astype(float),
        "train_f1_at_threshold": train_f1.astype(float),
    })
    df.to_csv(path, index=False)


def run_full_training(df, X, Y, mlb, config):
    """Train a single model on the full dataset and save it for later inference."""

    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    label_names = list(mlb.classes_)

    logging.info("🚀 Starting full-data training")
    logging.info(f"Dataset: N={len(df):,}, D={X.shape[1]}, L={Y.shape[1]}")

    model = build_model(config)
    logging.info(f"🧠 Training model on full dataset: {config.model_type}")
    model.fit(X, Y)

    Y_prob = _predict_proba_multilabel(model, X)

    if config.tune_thresholds:
        thresholds, train_f1 = _best_f1_thresholds(Y, Y_prob, config.threshold_grid_size)
    else:
        thresholds = np.full(Y.shape[1], 0.5, dtype=np.float32)
        train_f1 = np.full(Y.shape[1], np.nan, dtype=np.float32)

    global_metrics = compute_global_metrics(Y, Y_prob, threshold=thresholds)
    logging.info(
        f"Macro F1 (train): {global_metrics['macro_f1']:.4f} | "
        f"Micro F1 (train): {global_metrics['micro_f1']:.4f} | "
        f"Macro AP (train): {global_metrics['macro_ap']:.4f}"
    )

    per_label_df, _ = compute_per_label_metrics(
        Y,
        Y_prob,
        label_names=label_names,
        threshold=thresholds,
        compute_pr_curve=False,
    )

    joblib.dump(model, output_dir / "model.joblib")
    np.save(output_dir / "y_true.npy", Y.astype(np.int8))
    np.save(output_dir / "y_prob.npy", Y_prob.astype(np.float32))
    np.save(output_dir / "thresholds.npy", thresholds.astype(np.float32))
    _save_thresholds(output_dir / "thresholds.csv", label_names, thresholds, train_f1)
    per_label_df.to_csv(output_dir / "per_label_metrics_full.csv", index=False)

    results_df = pd.DataFrame([
        {
            "n_train": int(X.shape[0]),
            **global_metrics,
        }
    ])
    results_df.to_csv(output_dir / "metrics_full_training.csv", index=False)

    summary = {
        "metrics": global_metrics,
        **_run_diagnostics(df, X, Y, config),
    }
    with open(output_dir / "metrics_full_training_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    logging.info("✅ Full-data training complete")
    return results_df


# ============================================================
# Training loop
# ============================================================
def run_training(df, X, Y, mlb, config):
    """
    Main CV training loop

    Returns:
        results_df (per-fold metrics)
    """

    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    label_names = list(mlb.classes_)

    all_fold_metrics = []
    all_per_label = []

    logging.info("🚀 Starting training")
    logging.info(f"Dataset: N={len(df):,}, D={X.shape[1]}, L={Y.shape[1]}")
    logging.info(
        "Thresholds: %s",
        (
            f"per-label train-fold F1 tuning over {config.threshold_grid_size} grid points"
            if config.tune_thresholds else
            "fixed 0.5"
        ),
    )

    folds = sorted(df[config.fold_col].unique())
    if config.only_fold is not None:
        if config.only_fold not in folds:
            raise ValueError(
                f"--only-fold={config.only_fold} is not present in {config.fold_col}; "
                f"available folds are {folds}"
            )
        folds = [config.only_fold]

    for fold in folds:
        logging.info("=" * 60)
        logging.info(f"📊 Fold {fold}")

        fold_dir = output_dir / f"fold_{fold}"
        fold_dir.mkdir(parents=True, exist_ok=True)

        # ----------------------------------------------------
        # Split
        # ----------------------------------------------------
        train_mask = df[config.fold_col] != fold
        test_mask = ~train_mask

        X_train, X_test = X[train_mask], X[test_mask]
        Y_train, Y_test = Y[train_mask], Y[test_mask]

        logging.info(
            f"Train: {X_train.shape[0]:,} | Test: {X_test.shape[0]:,}"
        )

        # ----------------------------------------------------
        # Model
        # ----------------------------------------------------
        model = build_model(config)

        logging.info(f"🧠 Training model: {config.model_type}")
        model.fit(X_train, Y_train)

        # ----------------------------------------------------
        # Predict
        # ----------------------------------------------------
        if config.tune_thresholds:
            Y_train_prob = _predict_proba_multilabel(model, X_train)
            thresholds, train_f1 = _best_f1_thresholds(
                Y_train,
                Y_train_prob,
                config.threshold_grid_size,
            )
        else:
            thresholds = np.full(Y.shape[1], 0.5, dtype=np.float32)
            train_f1 = np.full(Y.shape[1], np.nan, dtype=np.float32)

        Y_prob = _predict_proba_multilabel(model, X_test)

        # ----------------------------------------------------
        # Global metrics
        # ----------------------------------------------------
        global_metrics = compute_global_metrics(Y_test, Y_prob, threshold=thresholds)

        logging.info(
            f"Macro F1: {global_metrics['macro_f1']:.4f} | "
            f"Micro F1: {global_metrics['micro_f1']:.4f} | "
            f"Macro AP: {global_metrics['macro_ap']:.4f}"
        )

        # ----------------------------------------------------
        # Per-label metrics
        # ----------------------------------------------------
        per_label_df, _ = compute_per_label_metrics(
            Y_test,
            Y_prob,
            label_names=label_names,
            threshold=thresholds,
            compute_pr_curve=False,
        )

        per_label_df["fold"] = fold
        all_per_label.append(per_label_df)

        # ----------------------------------------------------
        # Save fold outputs
        # ----------------------------------------------------
        if config.save_fold_models:
            joblib.dump(model, fold_dir / "model.joblib")

        np.save(fold_dir / "y_true.npy", Y_test.astype(np.int8))
        np.save(fold_dir / "y_prob.npy", Y_prob.astype(np.float32))
        np.save(fold_dir / "thresholds.npy", thresholds.astype(np.float32))
        _save_thresholds(fold_dir / "thresholds.csv", label_names, thresholds, train_f1)

        test_index = df.loc[test_mask, [config.cluster_id_col]]
        test_index.to_csv(fold_dir / "test_index.csv", index=False)

        per_label_df.to_csv(fold_dir / "per_label_metrics.csv", index=False)

        # ----------------------------------------------------
        # Store fold metrics
        # ----------------------------------------------------
        fold_metrics = {
            "fold": int(fold),
            "n_train": int(X_train.shape[0]),
            "n_test": int(X_test.shape[0]),
            **global_metrics,
        }

        all_fold_metrics.append(fold_metrics)

    # ============================================================
    # Aggregate results
    # ============================================================
    results_df = pd.DataFrame(all_fold_metrics)
    per_label_all = pd.concat(all_per_label, ignore_index=True)

    # ------------------------------------------------------------
    # Save global results
    # ------------------------------------------------------------
    results_df.to_csv(output_dir / "metrics_per_fold.csv", index=False)
    per_label_all.to_csv(output_dir / "per_label_metrics_all.csv", index=False)

    # summary
    summary = {
        "mean": results_df.mean(numeric_only=True).to_dict(),
        "std": results_df.std(numeric_only=True).to_dict(),
        "n_folds": len(results_df),
        **_run_diagnostics(df, X, Y, config),
    }

    with open(output_dir / "metrics_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    logging.info("=" * 60)
    logging.info("✅ Training complete")

    logging.info("📈 Mean metrics:")
    for k, v in summary["mean"].items():
        if isinstance(v, float):
            logging.info(f"{k}: {v:.4f}")

    return results_df
