import numpy as np
import pandas as pd

from sklearn.metrics import (
    f1_score,
    precision_score,
    recall_score,
    average_precision_score,
    roc_auc_score,
    precision_recall_curve,
)


# ============================================================
# Global metrics
# ============================================================
def compute_global_metrics(Y_true, Y_prob, threshold=0.5):
    Y_pred = (Y_prob >= threshold).astype(int)

    return {
        "macro_f1": f1_score(Y_true, Y_pred, average="macro", zero_division=0),
        "micro_f1": f1_score(Y_true, Y_pred, average="micro", zero_division=0),
        "weighted_f1": f1_score(Y_true, Y_pred, average="weighted", zero_division=0),
        "samples_f1": f1_score(Y_true, Y_pred, average="samples", zero_division=0),

        "macro_ap": average_precision_score(Y_true, Y_prob, average="macro"),
        "micro_ap": average_precision_score(Y_true, Y_prob, average="micro"),
    }


# ============================================================
# Per-label metrics (🔥 main function)
# ============================================================
def compute_per_label_metrics(
    Y_true,
    Y_prob,
    label_names,
    threshold=0.5,
    compute_pr_curve=False,
):
    """
    Returns:
        DataFrame with full per-label metrics
        optionally PR curves dict
    """

    threshold_arr = np.asarray(threshold)
    Y_pred = (Y_prob >= threshold_arr).astype(int)

    rows = []
    pr_curves = {}

    n_samples = Y_true.shape[0]

    for j, label in enumerate(label_names):
        yt = Y_true[:, j]
        yp = Y_prob[:, j]
        yhat = Y_pred[:, j]
        label_threshold = (
            float(threshold_arr[j]) if threshold_arr.ndim > 0 else float(threshold_arr)
        )

        support = int(yt.sum())
        prevalence = support / n_samples
        pred_pos = int(yhat.sum())

        precision = precision_score(yt, yhat, zero_division=0)
        recall = recall_score(yt, yhat, zero_division=0)
        f1 = f1_score(yt, yhat, zero_division=0)

        # ranking metrics
        try:
            ap = average_precision_score(yt, yp)
        except:
            ap = np.nan

        if len(np.unique(yt)) > 1:
            try:
                auroc = roc_auc_score(yt, yp)
            except:
                auroc = np.nan
        else:
            auroc = np.nan

        row = {
            "label": label,
            "support": support,
            "prevalence": prevalence,
            "predicted_positive": pred_pos,
            "threshold": label_threshold,

            "precision": precision,
            "recall": recall,
            "f1": f1,

            "average_precision": ap,
            "auroc": auroc,
        }

        rows.append(row)

        # optional PR curve
        if compute_pr_curve:
            precision_curve, recall_curve, thresholds = precision_recall_curve(yt, yp)
            pr_curves[label] = {
                "precision": precision_curve,
                "recall": recall_curve,
                "thresholds": thresholds,
            }

    df = pd.DataFrame(rows)

    return df, pr_curves
