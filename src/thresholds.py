"""Choosing and reporting a decision threshold without touching the test split.

- Any structural heart disease is roughly balanced (about 43% positive), so a fixed 0.5 is a natural cut.
- Reduced EF, valvular disease and LVH are rare (about 15-20%). A model trained on a rare class
  outputs probabilities near its base rate, so 0.5 would call almost everyone negative. For these
  the threshold is tuned on the *validation* split (Youden's J = sensitivity + specificity - 1) and
  then applied unchanged to the test split.
"""

import numpy as np
from sklearn.metrics import (accuracy_score, confusion_matrix, precision_score, recall_score, roc_auc_score,
                             roc_curve)


def youden_threshold(y_true, y_prob):
    """Threshold that maximises sensitivity + specificity - 1 (NaN labels skipped)."""
    v = ~np.isnan(y_true)
    fpr, tpr, thr = roc_curve(y_true[v], y_prob[v])
    return float(thr[np.argmax(tpr - fpr)])


def evaluate_label(y_true, y_prob, threshold):
    """AUROC, accuracy, recall, precision and the confusion matrix at one threshold."""
    v = ~np.isnan(y_true)
    y, p = y_true[v].astype(int), y_prob[v]
    pred = (p >= threshold).astype(int)
    return {"threshold": round(float(threshold), 3), "AUROC": roc_auc_score(y, p), "Accuracy": accuracy_score(y, pred),
            "Recall": recall_score(y, pred, zero_division=0), "Precision": precision_score(y, pred, zero_division=0),
            "confusion_matrix": confusion_matrix(y, pred, labels=[0, 1])}


def evaluate_all(val_probs, val_y, test_probs, test_y, names, fixed_label=0, fixed_threshold=0.5):
    """Label ``fixed_label`` (any SHD) at a fixed threshold; every other label at its validation-tuned one."""
    rows = {}
    for k, name in enumerate(names):
        th = fixed_threshold if k == fixed_label else youden_threshold(val_y[:, k], val_probs[:, k])
        rows[name] = evaluate_label(test_y[:, k], test_probs[:, k], th)
    return rows
