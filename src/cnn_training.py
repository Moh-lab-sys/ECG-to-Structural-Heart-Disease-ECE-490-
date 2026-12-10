"""Training pieces shared by the CNN sweep and the data-centric approaches.

Principles encoded here:
- Missing labels (NaN) never contribute to the loss (masked loss).
- The "balanced" loss is a class-weighted focal loss; its false-negative
  multiplier is chosen on the validation split, never on test.
- Out-of-fold predictions come from k-fold models that never saw the rows they
  predict, as confident learning requires.
"""

import copy

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold
from torch.utils.data import DataLoader


def set_seed(seed=42, deterministic=True):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


# ---------------------------------------------------------------- batches

def batch_1d(X, idx, y):
    """(N, 2500, 12) ECGs -> (B, 12, 2500) float tensor and the labels."""
    return torch.tensor(np.stack([X[i].T for i in idx]), dtype=torch.float32), torch.tensor(y)


def batch_2d(X, idx, y):
    """(N, 2500, 12) ECGs -> (B, 1, 12, 2500) float tensor and the labels."""
    return batch_1d(X, idx, y)[0][:, None], torch.tensor(y)


def make_loader(X, y, batch_fn, indices=None, batch_size=128, shuffle=False, num_workers=0):
    indices = np.arange(len(y)) if indices is None else indices
    return DataLoader(indices, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers,
                      collate_fn=lambda idx: batch_fn(X, idx, y[idx]))


# ---------------------------------------------------------------- losses

def masked_bce(logits, y):
    """Plain binary cross-entropy over the labels that are known (not NaN)."""
    m = ~y.isnan()
    return nn.functional.binary_cross_entropy_with_logits(logits[m], y[m])


def balanced_pos_weight(y, fn_mult=1.0):
    """``fn_mult * n_neg / n_pos`` per label. fn_mult=1 is plain inverse-frequency balancing."""
    pos, neg = np.nansum(y, axis=0), np.sum(y == 0, axis=0)
    return torch.tensor(fn_mult * neg / np.maximum(pos, 1), dtype=torch.float32)


def make_fn_loss(pos_weight, gamma=2.0):
    """Class-weighted focal loss that skips NaN labels: BCE * pos_weight * (1 - p_t)^gamma."""
    def fn_loss(logits, y):
        m = (~y.isnan()).float()
        yf = torch.nan_to_num(y)
        bce = nn.functional.binary_cross_entropy_with_logits(
            logits, yf, pos_weight=pos_weight.to(logits.device), reduction="none")
        p = torch.sigmoid(logits)
        p_t = yf * p + (1 - yf) * (1 - p)
        return (bce * (1 - p_t).clamp(min=1e-6) ** gamma * m).sum() / m.sum().clamp(min=1)
    return fn_loss


# ---------------------------------------------------------------- inference / training

@torch.no_grad()
def predict(model, loader, device="cpu"):
    """Sigmoid probabilities and the labels, concatenated over the loader."""
    model.eval()
    probs, ys = [], []
    for x, y in loader:
        probs.append(torch.sigmoid(model(x.to(device))).cpu().numpy())
        ys.append(y.numpy())
    return np.concatenate(probs), np.concatenate(ys)


def mean_auroc(probs, y):
    """Mean AUROC over the labels that have both classes present."""
    out = []
    for k in range(y.shape[1]):
        v = ~np.isnan(y[:, k])
        if len(np.unique(y[v, k])) > 1:
            out.append(roc_auc_score(y[v, k], probs[v, k]))
    return float(np.mean(out)) if out else float("nan")


def train_model(build_fn, train_loader, val_loader, epochs=5, lr=1e-3, loss_fn=None, seed=42, device="cpu", log=None):
    """Train and return the weights of the epoch with the best validation mean AUROC.

    The best epoch is chosen on validation only; the test split is never touched here.
    """
    set_seed(seed)
    loss_fn = loss_fn or masked_bce
    model = build_fn().to(device)
    opt = torch.optim.Adam(model.parameters(), lr)
    best, best_state = -1.0, copy.deepcopy(model.state_dict())
    for ep in range(epochs):
        model.train()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            loss = loss_fn(model(x), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
        score = mean_auroc(*predict(model, val_loader, device))
        if log:
            log(f"epoch {ep + 1}: val mean AUROC {score:.3f}")
        if score > best:
            best, best_state = score, copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    return model


def select_fn_mult(build_fn, train_loader, val_loader, y_train, candidates, gamma=2.0, threshold=0.5,
                   epochs=5, seed=42, device="cpu"):
    """Pick the false-negative multiplier by validation F1 *at the threshold that will be reported*.

    Selecting at a tuned threshold but reporting at 0.5 is what made an earlier 2D model flag
    almost everyone as positive. Returns (best_model, best_fn_mult, {fn_mult: validation F1}).
    """
    from sklearn.metrics import f1_score
    best_f1, best_model, best_mult, scores = -1.0, None, None, {}
    for mult in candidates:
        loss_fn = make_fn_loss(balanced_pos_weight(y_train, mult), gamma)
        model = train_model(build_fn, train_loader, val_loader, epochs, loss_fn=loss_fn, seed=seed, device=device)
        p, y = predict(model, val_loader, device)
        f1s = [f1_score(y[~np.isnan(y[:, k]), k], (p[~np.isnan(y[:, k]), k] >= threshold).astype(int), zero_division=0)
               for k in range(y.shape[1])]
        scores[mult] = round(float(np.mean(f1s)), 3)
        if scores[mult] > best_f1:
            best_f1, best_model, best_mult = scores[mult], model, mult
    return best_model, best_mult, scores


def oof_pred_probs(build_fn, batch_fn, X, y, k_folds=4, epochs=3, batch_size=128, seed=42, device="cpu", num_workers=0):
    """K-fold out-of-fold probabilities: every row is predicted by a model that never trained on it."""
    oof = np.full_like(y, np.nan)
    for fold, (tr_idx, te_idx) in enumerate(KFold(k_folds, shuffle=True, random_state=seed).split(np.arange(len(y)))):
        set_seed(seed + fold)
        model = build_fn().to(device)
        opt = torch.optim.Adam(model.parameters(), 1e-3)
        loader = make_loader(X, y, batch_fn, tr_idx, batch_size, shuffle=True, num_workers=num_workers)
        model.train()
        for _ in range(epochs):
            for x, yb in loader:
                loss = masked_bce(model(x.to(device)), yb.to(device))
                opt.zero_grad()
                loss.backward()
                opt.step()
        oof[te_idx] = predict(model, make_loader(X, y, batch_fn, te_idx, batch_size * 2, num_workers=num_workers), device)[0]
    return oof
