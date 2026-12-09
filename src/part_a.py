"""Part A: signal-representation experiments, scored under the main protocol.

Three questions, each answered with the same test set, bootstrap intervals
and screening threshold (90% sensitivity, chosen on validation) as the main
results:

1. Noise handling: does a 0.5-40 Hz band-pass filter help the model, or does
   it only remove useful signal? (variant bandpass_05_40) And does it make
   the model more robust to noise, drift and 60 Hz mains hum?
2. Image transform: does a 2D CNN on per-lead spectrograms beat the 1D
   ResNet on the raw signal? (variant spectrogram_cnn)
3. Lead importance: how much does each lead matter (shuffle one lead across
   patients and measure the AUROC drop), and how well do lead I alone, the
   limb leads alone and the chest leads alone do when the model is
   retrained on them?

Comparisons use matching seeds: a variant trained with seed 0 is compared
with the reference model trained with seed 0 (or the average of the seeds
both have), so the two sides are equally strong.
"""

import os

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from echonext import LEAD_NAMES, make_datasets
from experiments import load_runs
from metrics import auroc_ci_table, compare_table, screening_report
from robustness import add_noise, baseline_wander, evaluate, signal_std
from train import compute_pos_weight, per_label_auroc
from variants import FS, PART_A_CONFIGS, build_model
from waveform_model import LABELS

REFERENCE = "waveform_only"


# ---------------------------------------------------------------- lead importance

class PermutedLead(Dataset):
    """The test set with one lead swapped in from another patient (a fixed shuffle)."""

    def __init__(self, ds, lead, perm):
        self.ds, self.lead, self.perm = ds, lead, perm

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        x, tab, y = self.ds[i]
        x = x.clone()
        x[self.lead] = self.ds[int(self.perm[i])][0][self.lead]
        return x, tab, y


def lead_permutation_importance(model, test_ds, pos_weight, lead_names, seed=0):
    """Test AUROC drop per lead when that lead is shuffled across patients.

    The shuffled lead still looks like a real ECG lead, unlike setting it to
    zero, but it no longer belongs to the patient, so the drop measures how
    much the model relies on that lead's patient-specific information.
    """
    probs, y = evaluate(model, test_ds, pos_weight)
    base = per_label_auroc(probs, y)
    rng = np.random.default_rng(seed)
    rows = []
    for k, lead in enumerate(lead_names):
        perm = rng.permutation(len(test_ds))
        p, _ = evaluate(model, PermutedLead(test_ds, k, perm), pos_weight)
        drop = base - per_label_auroc(p, y)
        rows.append({"lead": lead, "mean_auroc_drop": float(np.nanmean(drop)), **dict(zip(LABELS, drop.tolist()))})
        print(f"  lead {lead:4s} shuffled: mean AUROC drop {np.nanmean(drop):.4f}")
    return pd.DataFrame(rows).sort_values("mean_auroc_drop", ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------- noise handling

def mains_hum(x, amplitude, freq_hz=60.0, fs=FS, gen=None):
    """Power-line interference: a 60 Hz sine (US mains) of a given amplitude, random phase per ECG."""
    t = torch.arange(x.shape[-1], device=x.device) / fs
    phase = torch.rand(x.shape[0], 1, 1, generator=gen, device=x.device) * 2 * np.pi
    return x + amplitude * torch.sin(2 * np.pi * freq_hz * t + phase)


def noise_comparison(models, pos_weight, snrs_db=(20, 10, 5, 0), wander_amps=(0.25, 0.5, 1.0),
                     hum_amps=(0.1, 0.25, 0.5), seed=0):
    """Test AUROC of several models under the same kinds of noise.

    models: {name: (model, test_dataset)}. Noise is added to the raw ECG,
    before any filter inside a model. Amplitudes of drift and hum are in
    units of the signal's standard deviation.
    """
    rows = []
    for name, (model, ds) in models.items():
        std = signal_std(ds)
        tests = [("clean", 0, None)]
        tests += [("white noise (SNR dB)", s, lambda m, x, y, t, g, s=s: add_noise(x, s, g)) for s in snrs_db]
        tests += [("baseline wander", a, lambda m, x, y, t, g, a=a * std: baseline_wander(x, a, gen=g)) for a in wander_amps]
        tests += [("60 Hz mains hum", a, lambda m, x, y, t, g, a=a * std: mains_hum(x, a, gen=g)) for a in hum_amps]
        for test, strength, perturb in tests:
            p, y = evaluate(model, ds, pos_weight, perturb, seed=seed)
            auc = per_label_auroc(p, y)
            rows.append({"model": name, "test": test, "strength": strength, "mean_auroc": float(np.nanmean(auc)),
                         **dict(zip(LABELS, auc.tolist()))})
            print(f"  {name:16s} {test:22s} {strength:>5}  mean AUROC {np.nanmean(auc):.3f}")
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- summary

def _matched(runs, a, b):
    """Seeds both configurations have, and their seed-averaged val/test probabilities."""
    seeds = sorted(set(runs[a]["seeds"]) & set(runs[b]["seeds"]))

    def avg(name, split):
        return np.mean([runs[name][split][runs[name]["seeds"].index(s)] for s in seeds], axis=0)

    return seeds, {n: {s: avg(n, s) for s in ("val", "test")} for n in (a, b)}


def summarise_part_a(data, out_dir, reference=REFERENCE, n_boot=1000):
    """AUROC with intervals, paired comparisons with the reference, and screening, per variant."""
    runs = load_runs(out_dir)
    yv, yt = data["labels"]["val"], data["labels"]["test"]
    auc, comps, screen, done_ref = [], [], [], set()
    for v in PART_A_CONFIGS:
        if v not in runs or reference not in runs:
            continue
        seeds, p = _matched(runs, v, reference)
        if not seeds:
            continue
        tag = ",".join(map(str, seeds))
        for name in (reference, v):
            if name == reference:
                if tag in done_ref:
                    continue
                done_ref.add(tag)
            auc.append(auroc_ci_table(p[name]["test"], yt, LABELS, n_boot=n_boot).assign(config=name, seeds=tag))
            screen.append(screening_report(p[name]["val"], yv, p[name]["test"], yt, LABELS, 0.90, 0.05)
                          .assign(config=name, seeds=tag))
        comps.append(compare_table(yt, p[reference]["test"], p[v]["test"], LABELS, n_boot=n_boot)
                     .assign(comparison=f"{v} vs {reference}", seeds=tag))
    if not comps:
        print("no Part A runs found")
        return {}
    res = {
        "part_a_auroc": pd.concat(auc).reset_index().set_index(["config", "seeds", "label"]),
        "part_a_comparisons": pd.concat(comps).reset_index().set_index(["comparison", "seeds", "label"]),
        "part_a_screening": pd.concat(screen).reset_index().set_index(["config", "seeds", "label"]),
    }
    sdir = os.path.join(out_dir, "summary")
    os.makedirs(sdir, exist_ok=True)
    for name, df in res.items():
        df.to_csv(os.path.join(sdir, f"{name}.csv"))

    pd.set_option("display.width", 220)
    a = res["part_a_auroc"].reset_index()
    a["cell"] = [f"{x:.3f} ({l:.3f}-{h:.3f})" for x, l, h in zip(a.auroc, a.low, a.high)]
    print("\nTest AUROC with 95% interval (seeds used in brackets):")
    print(a.assign(config=a.config + " [" + a.seeds + "]").pivot(index="config", columns="label", values="cell")
          [LABELS].to_string())
    c = res["part_a_comparisons"].reset_index()
    c["cell"] = [f"{d:+.3f} ({l:+.3f} to {h:+.3f}) p={'<0.001' if q < 0.001 else f'{q:.3f}'}"
                 for d, l, h, q in zip(c.auroc_diff, c.low, c.high, c.p)]
    print(f"\nPaired comparison with {reference} (same seeds): AUROC difference, 95% interval, one-sided p")
    print(c.pivot(index="comparison", columns="label", values="cell")[LABELS].to_string())
    s = res["part_a_screening"].reset_index()
    s["cell"] = [f"{r:.0f} referred, PPV {q:.2f}" for r, q in zip(s.referred_per_1000, s.ppv)]
    print("\nScreening at ~90% sensitivity, per 1,000 tested:")
    print(s.assign(config=s.config + " [" + s.seeds + "]").pivot(index="config", columns="label", values="cell")
          [LABELS].to_string())
    return res


# ---------------------------------------------------------------- one-call runs for the notebook

def load_model(out_dir, name, seed=0, device="cpu"):
    """A trained model from its saved weights, ready for evaluation."""
    model = build_model(name).to(device)
    model.load_state_dict(torch.load(os.path.join(out_dir, f"{name}_seed{seed}.pt"), map_location=device))
    return model.eval()


def run_lead_importance(data, out_dir, device="cpu", seed=0):
    """Shuffle-one-lead importance for the reference model; saved to summary/part_a_lead_permutation.csv."""
    path = os.path.join(out_dir, "summary", "part_a_lead_permutation.csv")
    if not os.path.exists(path):
        train_ds, _, test_ds = make_datasets(data, "none")
        table = lead_permutation_importance(load_model(out_dir, REFERENCE, seed, device), test_ds,
                                            compute_pos_weight(train_ds.y).to(device), LEAD_NAMES)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        table.to_csv(path, index=False)
    table = pd.read_csv(path)
    print("\nTest AUROC drop when one lead is shuffled across patients (bigger = more important):")
    print(table.round(4).to_string(index=False))
    return table


def run_noise_tests(data, out_dir, device="cpu", seed=0):
    """Noise, drift and mains hum on the plain and the band-passed model; saved to summary/part_a_noise.csv."""
    path = os.path.join(out_dir, "summary", "part_a_noise.csv")
    if not os.path.exists(path):
        train_ds, _, test_ds = make_datasets(data, "none")
        models = {name: (load_model(out_dir, name, seed, device), test_ds)
                  for name in (REFERENCE, "bandpass_05_40")}
        table = noise_comparison(models, compute_pos_weight(train_ds.y).to(device))
        os.makedirs(os.path.dirname(path), exist_ok=True)
        table.to_csv(path, index=False)
    table = pd.read_csv(path)
    _show_noise(table, "Mean test AUROC under noise: plain model vs band-pass model")
    return table


def _show_noise(table, title):
    print("\n" + title)
    order = list(dict.fromkeys(zip(table["test"], table["strength"])))
    pivot = table.pivot_table(index=["test", "strength"], columns="model", values="mean_auroc")
    print(pivot.reindex(order)[list(dict.fromkeys(table["model"]))].round(3).to_string())


def test_subset(ds, n, seed=0):
    """A fixed random subset of n ECGs of a dataset (same patients every time)."""
    from echonext import IndexedView
    from train import ECGDataset

    idx = np.sort(np.random.default_rng(seed).choice(len(ds), min(n, len(ds)), replace=False))
    return ECGDataset(IndexedView(ds.x, idx), ds.y[idx], None if ds.tab is None else ds.tab[idx])


def run_filter_tests_cpu(data, out_dir, n_test=2000, seed=0):
    """CPU version, no retraining: the trained 1D ResNet with and without a band-pass filter put in front.

    Both are tested on clean ECGs and under white noise, baseline drift and
    60 Hz mains hum, on a fixed random subset of the test set (n_test ECGs)
    to keep the CPU time to about 15-20 minutes. Saved to
    summary/part_a_filter_at_test_time.csv.
    """
    from variants import Bandpass, WithInput

    path = os.path.join(out_dir, "summary", "part_a_filter_at_test_time.csv")
    if not os.path.exists(path):
        train_ds, _, test_ds = make_datasets(data, "none")
        test_ds = test_subset(test_ds, n_test, seed)
        base = load_model(out_dir, REFERENCE, 0, "cpu")
        models = {"no filter": (base, test_ds), "band-pass in front": (WithInput(Bandpass(), base).eval(), test_ds)}
        table = noise_comparison(models, compute_pos_weight(train_ds.y), snrs_db=(10, 5, 0),
                                 wander_amps=(0.5, 1.0), hum_amps=(0.1, 0.25, 0.5)).assign(n_test=len(test_ds))
        os.makedirs(os.path.dirname(path), exist_ok=True)
        table.to_csv(path, index=False)
    table = pd.read_csv(path)
    _show_noise(table, f"Mean test AUROC ({int(table['n_test'].iloc[0]):,} test ECGs): trained 1D ResNet "
                       "without and with a 0.5-40 Hz band-pass filter in front")
    return table
