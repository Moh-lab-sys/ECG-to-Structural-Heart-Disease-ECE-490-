"""Confident learning: flag likely label errors from out-of-fold probabilities (cleanlab)."""

import numpy as np


def label_issues(y, oof, k):
    """Row indices where label ``k`` looks wrong, given out-of-fold probabilities ``oof`` (NaN labels skipped)."""
    from cleanlab.filter import find_label_issues
    valid = ~np.isnan(y[:, k])
    labels = y[valid, k].astype(int)
    probs = np.stack([1 - oof[valid, k], oof[valid, k]], axis=1)
    mask = find_label_issues(labels, probs, return_indices_ranked_by=None)
    return np.where(valid)[0][mask]


def drop_flagged_labels(y, issues_by_label):
    """Copy of ``y`` with each label's flagged rows set to NaN, so the masked loss ignores them
    instead of trusting them. ``issues_by_label``: list of index arrays, one per label."""
    out = y.copy()
    for k, idx in enumerate(issues_by_label):
        out[idx, k] = np.nan
    return out


def soft_labels(y, oof):
    """Hard 0/1 where the label is known, the out-of-fold probability where it is missing. Always in [0, 1]."""
    return np.where(np.isnan(y), oof, y).astype(np.float32)
