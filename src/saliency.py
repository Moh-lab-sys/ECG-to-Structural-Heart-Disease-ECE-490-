"""Saliency: which leads, and which part of the heartbeat, drive a prediction.

Integrated gradients (Sundararajan et al., 2017) gives every sample of every
lead a share of the model's output for one label, by adding up gradients
along a straight path from a flat (all-zero) ECG to the real one.

Single ECGs are not shown. Everything is averaged over many test patients:

- lead importance: mean absolute attribution per lead;
- beat-aligned profile: every heartbeat is cut out around its R-peak
  (found with NeuroKit2 on lead II), then the beats and their attributions
  are averaged. This shows whether the model looks at the P wave, the QRS
  complex or the T wave, which can be checked against cardiology.
"""

import numpy as np
import torch

FS = 250  # EchoNext sampling rate (Hz)


def integrated_gradients(model, x, label, tab=None, steps=32):
    """Attributions of shape x.shape for the logit of one label. x: (B, 12, T) tensor."""
    model.eval()
    total = torch.zeros_like(x)
    for alpha in torch.linspace(1 / steps, 1, steps, device=x.device):
        xi = (alpha * x).requires_grad_(True)
        out = model(xi, tab)[:, label].sum()
        grad, = torch.autograd.grad(out, xi)
        total += grad
    return (x * total / steps).detach()


def collect(model, dataset, label, n=256, steps=32, batch_size=32, positives_only=True):
    """Waveforms and attributions for up to n test ECGs (positives for `label` by default)."""
    device = next(model.parameters()).device
    idx = [i for i in range(len(dataset))
           if not positives_only or dataset.y[i, label] == 1][:n]
    xs, attrs = [], []
    for start in range(0, len(idx), batch_size):
        batch = [dataset[i] for i in idx[start:start + batch_size]]
        x = torch.stack([b[0] for b in batch]).to(device)
        tab = torch.stack([b[1] for b in batch]).to(device) if batch[0][1].numel() else None
        attrs.append(integrated_gradients(model, x, label, tab, steps).cpu().numpy())
        xs.append(x.cpu().numpy())
    return np.concatenate(xs), np.concatenate(attrs)


def lead_importance(attrs):
    """Share of the total absolute attribution that falls on each lead (sums to 1)."""
    per_lead = np.abs(attrs).mean(axis=(0, 2))
    return per_lead / per_lead.sum()


def beat_aligned(xs, attrs, ref_lead=1, before=0.25, after=0.45, fs=FS):
    """Average beat and average |attribution| around R-peaks, over all ECGs.

    Returns (time in seconds, mean beat (12, W), mean |attribution| (12, W), number of beats).
    """
    import neurokit2 as nk

    b, a = int(before * fs), int(after * fs)
    beats, beat_attrs = [], []
    for x, at in zip(xs, attrs):
        try:
            _, info = nk.ecg_peaks(x[ref_lead].astype(float), sampling_rate=fs)
        except Exception:
            continue  # unreadable signal: skip this ECG
        for r in info["ECG_R_Peaks"]:
            if r - b >= 0 and r + a <= x.shape[-1]:
                beats.append(x[:, r - b:r + a])
                beat_attrs.append(np.abs(at[:, r - b:r + a]))
    if not beats:
        raise ValueError("no R-peaks found")
    t = np.arange(-b, a) / fs
    return t, np.mean(beats, axis=0), np.mean(beat_attrs, axis=0), len(beats)


def plot_summary(label_name, importance, t, beat, beat_attr, n_ecgs, n_beats, lead_names, path,
                 show_leads=("II", "V1", "V5")):
    """Two-panel figure: lead importance, and the average beat shaded by attribution."""
    # A Figure object, not pyplot: switching the pyplot backend here would stop a
    # notebook from showing its own charts afterwards.
    from matplotlib.figure import Figure

    fig = Figure(figsize=(4 + 4 * len(show_leads), 3.5))
    axes = fig.subplots(1, 1 + len(show_leads))
    axes[0].bar(lead_names, importance, color="#444444")
    axes[0].set_title("Share of attribution per lead")
    axes[0].tick_params(axis="x", rotation=90)
    for ax, lead in zip(axes[1:], show_leads):
        k = lead_names.index(lead)
        ax.plot(t, beat[k], color="black", lw=1.5, label="average beat")
        ax2 = ax.twinx()
        ax2.fill_between(t, beat_attr[k], color="#B83A32", alpha=0.35, label="|attribution|")
        ax2.set_yticks([])
        ax.axvline(0, color="grey", lw=0.5, ls="--")
        ax.set_title(f"Lead {lead}")
        ax.set_xlabel("time from R-peak (s)")
    fig.suptitle(f"{label_name}: integrated gradients, {n_ecgs} positive test ECGs, {n_beats} beats")
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def saliency_report(model, test_ds, labels, lead_names, out_dir, n=256, steps=32):
    """Lead importance (one row per label) and one figure per label, saved in out_dir."""
    import os
    import pandas as pd

    os.makedirs(out_dir, exist_ok=True)
    rows = []
    for j, name in enumerate(labels):
        xs, attrs = collect(model, test_ds, j, n=n, steps=steps)
        imp = lead_importance(attrs)
        rows.append(dict(zip(lead_names, imp.tolist()), label=name))
        t, beat, beat_attr, n_beats = beat_aligned(xs, attrs, ref_lead=lead_names.index("II"))
        plot_summary(name, imp, t, beat, beat_attr, len(xs), n_beats, lead_names,
                     os.path.join(out_dir, f"saliency_{name}.png"))
        print(f"{name}: {len(xs)} ECGs, {n_beats} beats, top leads "
              + ", ".join(lead_names[k] for k in np.argsort(imp)[::-1][:3]))
    return pd.DataFrame(rows).set_index("label")


if __name__ == "__main__":
    # Smoke test on simulated ECGs (NeuroKit2's simulator, not patient data):
    # label 0 is planted in lead V1, so V1 should get the largest share.
    import neurokit2 as nk
    from train import ECGDataset, fit, set_seed
    from waveform_model import LABELS, ECGResNet
    from echonext import LEAD_NAMES

    set_seed(0)
    n = 160
    base = nk.ecg_simulate(duration=10, sampling_rate=FS, heart_rate=70, random_state=0)[:2500]
    x = np.tile(base, (n, 12, 1)).astype(np.float32) + 0.05 * np.random.randn(n, 12, 2500).astype(np.float32)
    y = (np.random.rand(n, 4) < 0.4).astype(np.float32)
    v1 = LEAD_NAMES.index("V1")
    x[y[:, 0] == 1, v1] *= 1.8  # taller complexes in V1 for label 0
    train_ds, test_ds = ECGDataset(x[:120], y[:120]), ECGDataset(x[120:], y[120:])
    model = ECGResNet()
    fit(model, train_ds, test_ds, epochs=4, batch_size=16, save_path="results/smoke_saliency.pt")
    table = saliency_report(model, test_ds, LABELS[:1], LEAD_NAMES, "results/smoke_saliency", n=20, steps=8)
    print(table.round(3).T)
