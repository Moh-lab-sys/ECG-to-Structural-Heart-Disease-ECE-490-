"""Robustness of the waveform model: adversarial attacks and realistic damage.

Adversarial attacks change the ECG by a tiny amount, chosen with the model's
own gradients, to make it give the wrong answer. Two standard attacks:

- FGSM (fast gradient sign method): one step of size eps in the direction
  that increases the loss the most (the sign of the gradient).
- PGD (projected gradient descent): several smaller steps of the same kind,
  each time pulled back so that no sample moves by more than eps. Stronger
  than FGSM; the usual benchmark.

Both are untargeted: they push every label away from its true value. eps is
given as a fraction of the signal's standard deviation, so 0.01 means a
change of at most 1% of a typical sample, far below what a cardiologist
would see on paper.

Realistic damage, to check the model is not fragile to ordinary problems:
- Gaussian noise at a given signal-to-noise ratio (dB);
- baseline wander (slow drift, e.g. from breathing);
- missing leads (set to zero), including a single-lead case like a smartwatch;
- for fusion models, missing tabular measurements.

All evaluations report the test AUROC per label, so they compare directly
with the clean result.
"""

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from train import masked_bce, per_label_auroc


def _device(model):
    return next(model.parameters()).device


def fgsm(model, x, y, eps, pos_weight, tab=None):
    """FGSM: x + eps * sign(gradient of the loss with respect to x)."""
    x = x.clone().requires_grad_(True)
    loss = masked_bce(model(x, tab), y, pos_weight)
    grad, = torch.autograd.grad(loss, x)
    return (x + eps * grad.sign()).detach()


def pgd(model, x, y, eps, pos_weight, tab=None, steps=10, step_size=None, seed=0):
    """PGD: `steps` signed-gradient steps, projected back into the eps box around x."""
    step_size = step_size or 2.5 * eps / steps
    gen = torch.Generator(device=x.device).manual_seed(seed)
    # Random start inside the box, as in Madry et al. (2018).
    x_adv = x + (torch.rand(x.shape, generator=gen, device=x.device) * 2 - 1) * eps
    for _ in range(steps):
        x_adv.requires_grad_(True)
        loss = masked_bce(model(x_adv, tab), y, pos_weight)
        grad, = torch.autograd.grad(loss, x_adv)
        x_adv = x_adv.detach() + step_size * grad.sign()
        x_adv = torch.min(torch.max(x_adv, x - eps), x + eps)
    return x_adv.detach()


def add_noise(x, snr_db, gen):
    """Gaussian noise at a signal-to-noise ratio in dB, per ECG and lead."""
    power = x.pow(2).mean(dim=-1, keepdim=True)
    noise_std = torch.sqrt(power / (10 ** (snr_db / 10)))
    return x + noise_std * torch.randn(x.shape, generator=gen, device=x.device)


def baseline_wander(x, amplitude, freq_hz=0.3, fs=250, gen=None):
    """Slow sine drift of a given amplitude (in units of the signal std), random phase per ECG."""
    t = torch.arange(x.shape[-1], device=x.device) / fs
    phase = torch.rand(x.shape[0], 1, 1, generator=gen, device=x.device) * 2 * np.pi
    return x + amplitude * torch.sin(2 * np.pi * freq_hz * t + phase)


def keep_leads(x, leads):
    """Zero every lead except those in `leads` (indices)."""
    mask = torch.zeros(x.shape[1], device=x.device)
    mask[list(leads)] = 1
    return x * mask.view(1, -1, 1)


@torch.no_grad()
def signal_std(dataset, n=512):
    """Standard deviation of the signal over the first n ECGs (to scale eps and wander)."""
    xs = torch.stack([dataset[i][0] for i in range(min(n, len(dataset)))])
    return float(xs.std())


def evaluate(model, dataset, pos_weight, perturb=None, tab_perturb=None, batch_size=128, seed=0):
    """Test probabilities and labels with an optional perturbation of each batch.

    perturb(model, x, y, tab, gen) -> new x. Attacks need gradients, so they
    are run outside no_grad; the model stays in eval mode throughout.
    tab_perturb(tab) -> new tab, for fusion models.
    """
    device = _device(model)
    model.eval()
    gen = torch.Generator(device=device).manual_seed(seed)
    probs, targets = [], []
    for x, tab, y in DataLoader(dataset, batch_size=batch_size):
        x, y = x.to(device), y.to(device)
        tab = tab.to(device) if tab.shape[1] > 0 else None
        if tab is not None and tab_perturb is not None:
            tab = tab_perturb(tab)
        if perturb is not None:
            x = perturb(model, x, y, tab, gen)
        with torch.no_grad():
            probs.append(torch.sigmoid(model(x, tab)).cpu())
        targets.append(y.cpu())
    return torch.cat(probs).numpy(), torch.cat(targets).numpy()


def robustness_table(model, test_ds, pos_weight, labels, lead_names,
                     eps_fracs=(0.005, 0.01, 0.02, 0.05), snrs_db=(30, 20, 10, 5),
                     wander_amps=(0.1, 0.25, 0.5), pgd_steps=10, measurement_cols=None, seed=0):
    """Test AUROC per label under every attack and every kind of damage.

    measurement_cols: for a fusion model, the tabular column positions of the
    ECG measurements and their flags; they are then also tested as missing.
    Returns a DataFrame with one row per (test, strength).
    """
    std = signal_std(test_ds)
    tests = [("clean", 0, None, None)]
    for f in eps_fracs:
        tests.append(("fgsm", f, lambda m, x, y, t, g, e=f * std: fgsm(m, x, y, e, pos_weight, t), None))
    for f in eps_fracs:
        tests.append(("pgd", f, lambda m, x, y, t, g, e=f * std: pgd(m, x, y, e, pos_weight, t,
                                                                     steps=pgd_steps, seed=seed), None))
    for s in snrs_db:
        tests.append(("noise_snr_db", s, lambda m, x, y, t, g, s=s: add_noise(x, s, g), None))
    for a in wander_amps:
        tests.append(("baseline_wander", a, lambda m, x, y, t, g, a=a * std: baseline_wander(x, a, gen=g), None))
    lead_sets = {
        "lead I only": [lead_names.index("I")],
        "limb leads only": [lead_names.index(n) for n in ("I", "II", "III", "aVR", "aVL", "aVF")],
        "chest leads only": [lead_names.index(n) for n in ("V1", "V2", "V3", "V4", "V5", "V6")],
    }
    for name, leads in lead_sets.items():
        tests.append((name, 0, lambda m, x, y, t, g, leads=leads: keep_leads(x, leads), None))
    if measurement_cols:
        def drop_measurements(tab, cols=list(measurement_cols)):
            tab = tab.clone()
            tab[:, cols] = 0.0  # standardised value 0 = training average
            return tab
        tests.append(("measurements missing", 0, None, drop_measurements))

    rows = []
    for name, strength, perturb, tab_perturb in tests:
        probs, targets = evaluate(model, test_ds, pos_weight, perturb, tab_perturb, seed=seed)
        aurocs = per_label_auroc(probs, targets)
        row = {"test": name, "strength": strength, "mean_auroc": float(np.nanmean(aurocs))}
        row.update(dict(zip(labels, aurocs.tolist())))
        rows.append(row)
        print(f"{name:22s} {strength:>6}  mean AUROC {row['mean_auroc']:.3f}")
    return pd.DataFrame(rows)


if __name__ == "__main__":
    # Smoke test on synthetic data: a model trained on a planted signal should
    # lose AUROC as the attacks get stronger, and lose most under PGD.
    from train import ECGDataset, compute_pos_weight, fit, set_seed
    from waveform_model import LABELS, ECGResNet
    from echonext import LEAD_NAMES

    set_seed(0)
    n = 500
    x = np.random.randn(n, 12, 2500).astype(np.float32)
    y = (np.random.rand(n, 4) < 0.3).astype(np.float32)
    for j in range(4):
        x[y[:, j] == 1, j, :] += 0.5
    train_ds, test_ds = ECGDataset(x[:350], y[:350]), ECGDataset(x[350:], y[350:])
    model = ECGResNet()
    fit(model, train_ds, test_ds, epochs=3, batch_size=32, save_path="results/smoke_robust.pt")
    pw = compute_pos_weight(train_ds.y).to(_device(model))
    table = robustness_table(model, test_ds, pw, LABELS, LEAD_NAMES, eps_fracs=(0.01, 0.1),
                             snrs_db=(20, 0), wander_amps=(0.5,), pgd_steps=3)
    print(table.round(3).to_string(index=False))
