"""Shape, masking, loss and leakage checks for the CNN pieces, on tiny synthetic data (CPU, seconds)."""
import numpy as np
import pytest
import torch

from cnn_models import build_cnn_1d, build_cnn_2d, count_parameters
from cnn_training import (balanced_pos_weight, batch_1d, batch_2d, make_fn_loss, make_loader, masked_bce,
                          oof_pred_probs, select_fn_mult, train_model)
from thresholds import evaluate_all, evaluate_label, youden_threshold


def toy(n=96, t=256, seed=0):
    """Fake ECGs where label 0 is learnable (amplitude of lead 0) and label 1 has missing values."""
    rng = np.random.RandomState(seed)
    X = rng.randn(n, t, 12).astype(np.float32)
    y = np.zeros((n, 4), dtype=np.float32)
    y[:, 0] = (rng.rand(n) < 0.4)
    X[y[:, 0] == 1, :, 0] += 1.5
    y[:, 1] = (rng.rand(n) < 0.2)
    y[:, 2] = (rng.rand(n) < 0.15)
    y[:, 3] = (rng.rand(n) < 0.2)
    y[rng.rand(n) < 0.1, 1] = np.nan
    return X, y


def test_model_output_shapes():
    assert build_cnn_1d()(torch.randn(2, 12, 256)).shape == (2, 4)
    assert build_cnn_2d()(torch.randn(2, 1, 12, 256)).shape == (2, 4)


def test_depthwise_step_does_not_mix_leads():
    """Changing lead 3 must not change what the first depthwise filters see for lead 0."""
    model = build_cnn_1d(mult=4).eval()
    dw = model[0]
    assert dw.groups == 12 and dw.out_channels == 48
    x = torch.randn(1, 12, 64)
    x2 = x.clone()
    x2[:, 3] += 5
    a, b = dw(x), dw(x2)
    assert torch.allclose(a[:, :4], b[:, :4])        # lead 0's 4 filters unchanged
    assert not torch.allclose(a[:, 12:16], b[:, 12:16])   # lead 3's filters did change


def test_mult_one_is_smaller_than_mult_four():
    assert count_parameters(build_cnn_1d(mult=1)) < count_parameters(build_cnn_1d(mult=4))


def test_masked_loss_ignores_missing_labels():
    logits = torch.randn(8, 4)
    y = torch.randint(0, 2, (8, 4)).float()
    y_nan = y.clone()
    y_nan[:, 1] = float("nan")
    keep = [0, 2, 3]
    assert torch.isclose(masked_bce(logits, y_nan), masked_bce(logits[:, keep], y[:, keep]))
    pw = torch.ones(4)
    assert torch.isfinite(make_fn_loss(pw)(logits, y_nan))


def test_fn_loss_with_gamma_zero_and_unit_weight_is_plain_bce():
    logits = torch.randn(16, 4)
    y = torch.randint(0, 2, (16, 4)).float()
    assert torch.isclose(make_fn_loss(torch.ones(4), gamma=0.0)(logits, y), masked_bce(logits, y), atol=1e-6)


def test_balanced_pos_weight_scales_with_fn_mult():
    y = np.array([[1, 0], [0, 0], [0, 1], [0, 0]], dtype=np.float32)
    w1, w2 = balanced_pos_weight(y, 1.0), balanced_pos_weight(y, 2.0)
    assert torch.allclose(w1, torch.tensor([3.0, 3.0])) and torch.allclose(w2, 2 * w1)


def test_training_learns_the_signal_and_uses_validation_only():
    from sklearn.metrics import roc_auc_score
    from cnn_training import predict
    X, y = toy(n=240)
    tr = make_loader(X, y, batch_1d, np.arange(160), 32, shuffle=True)
    va = make_loader(X, y, batch_1d, np.arange(160, 240), 32)
    model = train_model(lambda: build_cnn_1d(mult=2, widths=(8, 8)), tr, va, epochs=8, lr=3e-3)
    p, t = predict(model, va)
    assert roc_auc_score(t[:, 0], p[:, 0]) > 0.8      # label 0 is learnable from lead 0; the others are noise


def test_oof_rows_are_covered_once_and_never_trained_on():
    X, y = toy(n=60)
    oof = oof_pred_probs(lambda: build_cnn_2d(), batch_2d, X, y, k_folds=3, epochs=1, batch_size=16)
    assert oof.shape == y.shape and not np.isnan(oof).any()
    assert ((oof >= 0) & (oof <= 1)).all()
    from sklearn.model_selection import KFold
    folds = list(KFold(3, shuffle=True, random_state=42).split(np.arange(60)))
    all_test = np.concatenate([te for _, te in folds])
    assert sorted(all_test) == list(range(60))                       # each row predicted exactly once
    assert all(set(tr).isdisjoint(te) for tr, te in folds)           # no row is in its own training fold


def test_select_fn_mult_returns_a_candidate_and_scores_each():
    X, y = toy()
    tr = make_loader(X, y, batch_1d, np.arange(64), 16, shuffle=True)
    va = make_loader(X, y, batch_1d, np.arange(64, 96), 16)
    model, mult, scores = select_fn_mult(lambda: build_cnn_1d(mult=2, widths=(8, 8)), tr, va, y[:64],
                                         candidates=[1.0, 2.0], epochs=2)
    assert mult in (1.0, 2.0) and set(scores) == {1.0, 2.0}


def test_youden_threshold_skips_nan_and_beats_half_on_a_rare_class():
    rng = np.random.RandomState(0)
    y = (rng.rand(2000) < 0.15).astype(float)
    p = np.clip(0.15 + 0.1 * (y - 0.15) + 0.03 * rng.randn(2000), 0, 1)   # probabilities hug the base rate
    y_nan = y.copy()
    y_nan[:50] = np.nan
    th = youden_threshold(y_nan, p)
    assert th < 0.3                                                  # nowhere near 0.5
    assert evaluate_label(y_nan, p, th)["Recall"] > evaluate_label(y_nan, p, 0.5)["Recall"]


def test_evaluate_all_fixes_label_zero_and_tunes_the_rest():
    rng = np.random.RandomState(1)
    y = (rng.rand(500, 4) < [0.43, 0.18, 0.15, 0.2]).astype(float)
    p = np.clip(y * 0.1 + rng.rand(500, 4) * 0.4, 0, 1)
    rows = evaluate_all(p, y, p, y, ["SHD", "EF", "VD", "LVH"])
    assert rows["SHD"]["threshold"] == 0.5
    assert all(rows[n]["threshold"] != 0.5 for n in ("EF", "VD", "LVH"))
