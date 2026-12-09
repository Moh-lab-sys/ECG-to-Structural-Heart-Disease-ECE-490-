"""Screening metrics for the multi-label ECG models.

The models are judged as a screening step, not a diagnosis. For each label:

1. Pick the decision threshold on the validation split so that the model
   catches a target share of true cases (sensitivity, 90% by default).
2. Apply that fixed threshold to the test split and report what a clinic
   would see: sensitivity, specificity, PPV (share of flagged patients who
   really have the condition), NPV, and referral volume (share of patients
   flagged for an echocardiogram).

AUROC, AUPRC and the Brier score (calibration) are reported alongside.
AUPRC should be read against the prevalence, which is its chance level.

The functions take predicted probabilities and labels only, so the
waveform model and the measurement model are scored the same way.
Missing (NaN) labels are skipped.

Also here:
- bootstrap confidence intervals for a metric, and a paired bootstrap that
  tests whether one model beats another on the same test patients;
- calibration: Platt scaling fitted on the validation split, plus the
  expected calibration error (ECE). The waveform model is trained with a
  weighted loss, which pushes its scores up, so its raw scores are not
  probabilities until they are calibrated.
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score, roc_curve


def threshold_for_sensitivity(y_true, y_prob, target=0.90):
    """Highest threshold whose sensitivity on (y_true, y_prob) is at least target.

    Use validation data here; the threshold is then fixed for the test set.
    """
    _, tpr, thresholds = roc_curve(y_true, y_prob)
    # roc_curve lists thresholds from high to low, so sensitivity (tpr) only
    # rises; the first one that reaches the target is the strictest that works.
    idx = int(np.argmax(tpr >= target))
    return float(thresholds[idx])


def screening_stats(y_true, y_prob, threshold):
    """Confusion-matrix figures for a fixed threshold (flag when y_prob >= threshold)."""
    y_true = np.asarray(y_true).astype(int)
    flagged = np.asarray(y_prob) >= threshold
    tp = int(np.sum(flagged & (y_true == 1)))
    fp = int(np.sum(flagged & (y_true == 0)))
    fn = int(np.sum(~flagged & (y_true == 1)))
    tn = int(np.sum(~flagged & (y_true == 0)))
    n = len(y_true)

    def ratio(a, b):
        return a / b if b else float("nan")

    return {
        "sensitivity": ratio(tp, tp + fn),
        "specificity": ratio(tn, tn + fp),
        "ppv": ratio(tp, tp + fp),
        "npv": ratio(tn, tn + fn),
        "referral_volume": ratio(tp + fp, n),
        # The same result per 1,000 patients screened, for the report text.
        "referred_per_1000": 1000 * ratio(tp + fp, n),
        "found_per_1000": 1000 * ratio(tp, n),
        "missed_per_1000": 1000 * ratio(fn, n),
    }


def ppv_at_prevalence(sensitivity, specificity, prevalence):
    """PPV the same model would reach in a population with another prevalence.

    EchoNext comes from a hospital, where disease is more common than in a
    clinic screening population, so its PPV is optimistic. Bayes' rule gives
    the PPV at an assumed screening prevalence.
    """
    true_pos = sensitivity * prevalence
    false_pos = (1 - specificity) * (1 - prevalence)
    return true_pos / (true_pos + false_pos)


def bootstrap_ci(y_true, y_prob, metric=roc_auc_score, n_boot=1000, alpha=0.05, seed=0):
    """Metric on the full test set plus a percentile bootstrap confidence interval.

    Resamples the test patients with replacement n_boot times and recomputes
    the metric each time; the middle 95% of those values is the interval.
    The EchoNext test split has one ECG per patient, so resampling ECGs is
    the same as resampling patients. Resamples that contain only one class
    are skipped, because AUROC is undefined there.

    Returns (value, low, high).
    """
    y_true, y_prob = np.asarray(y_true), np.asarray(y_prob)
    rng = np.random.default_rng(seed)
    n = len(y_true)
    values = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if y_true[idx].min() == y_true[idx].max():
            continue
        values.append(metric(y_true[idx], y_prob[idx]))
    low, high = np.percentile(values, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(metric(y_true, y_prob)), float(low), float(high)


def compare_models(y_true, prob_a, prob_b, metric=roc_auc_score, n_boot=1000, alpha=0.05, seed=0):
    """Paired bootstrap of metric(B) - metric(A), both scored on the same test patients.

    Each resample scores both models on the same patients, so the noise that
    comes from which patients ended up in the test set cancels out. If the
    interval does not include 0, the two models really differ.

    Returns (difference, low, high, p), where p is the share of resamples in
    which B was not better than A (a one-sided bootstrap p-value).
    """
    y_true, prob_a, prob_b = np.asarray(y_true), np.asarray(prob_a), np.asarray(prob_b)
    rng = np.random.default_rng(seed)
    n = len(y_true)
    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if y_true[idx].min() == y_true[idx].max():
            continue
        diffs.append(metric(y_true[idx], prob_b[idx]) - metric(y_true[idx], prob_a[idx]))
    diffs = np.array(diffs)
    low, high = np.percentile(diffs, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    diff = metric(y_true, prob_b) - metric(y_true, prob_a)
    return float(diff), float(low), float(high), float(np.mean(diffs <= 0))


def auroc_ci_table(test_probs, test_targets, labels, n_boot=1000, seed=0):
    """One row per label: test AUROC with its 95% bootstrap interval. NaN labels are skipped."""
    rows = []
    for j, name in enumerate(labels):
        keep = ~np.isnan(test_targets[:, j])
        value, low, high = bootstrap_ci(test_targets[keep, j], test_probs[keep, j], n_boot=n_boot, seed=seed)
        rows.append({"label": name, "auroc": value, "low": low, "high": high})
    return pd.DataFrame(rows).set_index("label")


def compare_table(test_targets, probs_a, probs_b, labels, n_boot=1000, seed=0):
    """One row per label: AUROC of model B minus model A, with interval and p-value."""
    rows = []
    for j, name in enumerate(labels):
        keep = ~np.isnan(test_targets[:, j])
        diff, low, high, p = compare_models(test_targets[keep, j], probs_a[keep, j], probs_b[keep, j],
                                            n_boot=n_boot, seed=seed)
        rows.append({"label": name, "auroc_diff": diff, "low": low, "high": high, "p": p})
    return pd.DataFrame(rows).set_index("label")


def logit(p, eps=1e-6):
    """Inverse of the sigmoid, with the probabilities clipped away from 0 and 1."""
    p = np.clip(np.asarray(p, dtype=float), eps, 1 - eps)
    return np.log(p / (1 - p))


def fit_platt(val_probs, val_targets):
    """Platt scaling per label: a logistic regression on the logit of the score.

    Fitted on the validation split only. Returns one (slope, intercept) pair
    per label. Calibration is monotonic, so it never changes the AUROC.
    """
    params = []
    for j in range(val_targets.shape[1]):
        keep = ~np.isnan(val_targets[:, j])
        lr = LogisticRegression(C=1e6, max_iter=1000)
        lr.fit(logit(val_probs[keep, j]).reshape(-1, 1), val_targets[keep, j])
        params.append((float(lr.coef_[0, 0]), float(lr.intercept_[0])))
    return params


def apply_platt(probs, params):
    """Calibrated probabilities from raw scores and the output of fit_platt."""
    out = np.empty_like(np.asarray(probs, dtype=float))
    for j, (a, b) in enumerate(params):
        out[:, j] = 1 / (1 + np.exp(-(a * logit(probs[:, j]) + b)))
    return out


def expected_calibration_error(y_true, y_prob, n_bins=10):
    """ECE: average gap between predicted risk and observed rate over 10 equal-width bins."""
    y_true, y_prob = np.asarray(y_true), np.asarray(y_prob)
    bins = np.minimum((y_prob * n_bins).astype(int), n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        in_bin = bins == b
        if in_bin.any():
            ece += in_bin.mean() * abs(y_prob[in_bin].mean() - y_true[in_bin].mean())
    return float(ece)


def calibration_table(val_probs, val_targets, test_probs, test_targets, labels):
    """Brier score and ECE on the test split, before and after Platt scaling."""
    params = fit_platt(val_probs, val_targets)
    calibrated = apply_platt(test_probs, params)
    rows = []
    for j, name in enumerate(labels):
        keep = ~np.isnan(test_targets[:, j])
        y = test_targets[keep, j]
        raw, cal = test_probs[keep, j], calibrated[keep, j]
        rows.append({"label": name,
                     "brier_raw": brier_score_loss(y, raw), "brier_calibrated": brier_score_loss(y, cal),
                     "ece_raw": expected_calibration_error(y, raw),
                     "ece_calibrated": expected_calibration_error(y, cal)})
    return pd.DataFrame(rows).set_index("label")


def screening_report(val_probs, val_targets, test_probs, test_targets, labels,
                     target_sensitivity=0.90, screening_prevalence=None):
    """One row per label: ranking metrics plus screening figures on the test split.

    Args:
        val_probs, val_targets: arrays of shape (N_val, n_labels).
        test_probs, test_targets: arrays of shape (N_test, n_labels).
        labels: label names, in column order.
        target_sensitivity: sensitivity the threshold must reach on validation.
        screening_prevalence: optional assumed prevalence in a clinic, either
            one number for all labels or a dict {label: prevalence}. Adds a
            column with the PPV expected at that prevalence.
    """
    rows = []
    for j, name in enumerate(labels):
        v_keep = ~np.isnan(val_targets[:, j])
        t_keep = ~np.isnan(test_targets[:, j])
        yv, pv = val_targets[v_keep, j], val_probs[v_keep, j]
        yt, pt = test_targets[t_keep, j], test_probs[t_keep, j]

        threshold = threshold_for_sensitivity(yv, pv, target_sensitivity)
        row = {
            "label": name,
            "n_test": len(yt),
            "prevalence": float(yt.mean()),
            "auroc": roc_auc_score(yt, pt),
            "auprc": average_precision_score(yt, pt),
            "brier": brier_score_loss(yt, pt),
            "threshold": threshold,
        }
        # Sensitivity on test can land slightly off the target, because the
        # threshold was chosen on validation data. That gap is reported as is.
        row.update(screening_stats(yt, pt, threshold))

        if screening_prevalence is not None:
            prev = (screening_prevalence.get(name) if isinstance(screening_prevalence, dict)
                    else screening_prevalence)
            row["ppv_at_screening_prev"] = ppv_at_prevalence(row["sensitivity"], row["specificity"], prev)
        rows.append(row)
    return pd.DataFrame(rows).set_index("label")


if __name__ == "__main__":
    # Smoke test on synthetic predictions: positives score higher on average,
    # so the metrics should be clearly better than chance. No real data used.
    rng = np.random.default_rng(0)
    labels = ["StructuralDisease", "ReducedEF", "ValvularDisease", "LVH"]

    def fake_split(n):
        y = (rng.random((n, len(labels))) < 0.15).astype(float)
        probs = 1 / (1 + np.exp(-(2.0 * y - 1.5 + rng.normal(0, 1, y.shape))))
        y[rng.random(y.shape) < 0.03] = np.nan  # a few missing labels
        return probs, y

    val_probs, val_y = fake_split(2000)
    test_probs, test_y = fake_split(2000)
    report = screening_report(val_probs, val_y, test_probs, test_y, labels,
                              target_sensitivity=0.90, screening_prevalence=0.05)
    pd.set_option("display.width", 200)
    print(report.round(3).T)

    # Confidence intervals, and a second fake model that is slightly better.
    print("\nTest AUROC with 95% bootstrap interval:")
    print(auroc_ci_table(test_probs, test_y, labels, n_boot=200).round(3))
    better = 1 / (1 + np.exp(-(np.log(test_probs / (1 - test_probs)) + 0.5 * (np.nan_to_num(test_y) - 0.5))))
    print("\nModel B minus model A (B should be better, interval above 0):")
    print(compare_table(test_y, test_probs, better, labels, n_boot=200).round(3))

    # Calibration: inflate the scores the way a weighted loss does, then fix them.
    inflate = lambda p: 1 / (1 + np.exp(-(logit(p) + 1.5)))
    print("\nCalibration before and after Platt scaling (calibrated should be lower):")
    print(calibration_table(inflate(val_probs), val_y, inflate(test_probs), test_y, labels).round(3))
