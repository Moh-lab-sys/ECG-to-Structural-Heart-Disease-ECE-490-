"""Run and summarise every experiment of the project.

Each run saves its validation and test probabilities to <out_dir>/<name>_seed<k>.npz
(and the waveform model's weights to a .pt file next to it). A run whose
file already exists is skipped, so after a Colab disconnect the same cell can
simply be run again and it carries on where it stopped.

Configurations (the five-setup ablation, plus late fusion):
- age_sex_lr, measurements_lr, measurements_xgb: tabular baselines (baselines.py);
- waveform_only, waveform_age_sex, waveform_all: the waveform model with no,
  age/sex, or all tabular inputs (intermediate fusion);
- late_fusion: logistic regression on the logits of waveform_only and
  measurements_xgb, fitted on the validation split;
- the signal-representation variants of variants.py (band-pass filter,
  lead subsets, spectrogram CNN), all waveform-only.

summarise() turns the saved probabilities into the report tables:
- test AUROC per seed (mean and SD over seeds);
- the seed-averaged model's AUROC with 95% bootstrap intervals;
- paired bootstrap comparisons between configurations;
- screening figures at 90% sensitivity, and calibration before/after Platt scaling;
- subgroups: outpatients (closest to screening), sex, age bands;
- the structural disease score checked against the dataset's own SHD flag,
  which is the definition the published EchoNext models use.
"""

import glob
import json
import os
import re

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

import baselines
from echonext import make_datasets, subsample_patients
from metrics import auroc_ci_table, calibration_table, compare_table, logit, screening_report
from train import fit, per_label_auroc, set_seed
from variants import PART_A_CONFIGS, build_model
from waveform_model import LABELS

WAVEFORM_CONFIGS = {"waveform_only": "none", "waveform_age_sex": "age_sex", "waveform_all": "all"}

# Pairs (A, B) compared in the summary: "does B beat A?"
COMPARISONS = [
    ("age_sex_lr", "measurements_xgb"),          # what the ECG measurements add
    ("measurements_xgb", "waveform_only"),        # waveform vs measurements: the main question
    ("measurements_xgb", "waveform_all"),         # waveform + measurements vs measurements
    ("waveform_only", "waveform_age_sex"),        # what age and sex add to the waveform
    ("waveform_age_sex", "waveform_all"),         # what the measurements add on top
    ("waveform_only", "late_fusion"),             # late fusion vs waveform alone
    ("waveform_all", "late_fusion"),              # late vs intermediate fusion
]


def config_kind(name):
    """Tabular input of a configuration: "none", "age_sex" or "all"."""
    base = name.split("@")[0]
    return "none" if base in PART_A_CONFIGS else WAVEFORM_CONFIGS[base]


def run_path(out_dir, name, seed):
    return os.path.join(out_dir, f"{name}_seed{seed}.npz")


@torch.no_grad()
def predict(model, dataset, batch_size=256, num_workers=2):
    """Predicted probabilities, shape (N, n_labels)."""
    device = next(model.parameters()).device
    model.eval()
    out = []
    for x, tab, _ in DataLoader(dataset, batch_size=batch_size, num_workers=num_workers):
        x = x.to(device)
        tab = tab.to(device) if tab.shape[1] > 0 else None
        out.append(torch.sigmoid(model(x, tab)).cpu())
    return torch.cat(out).numpy()


def run_waveform(data, name, seed, out_dir, train_fraction=1.0, num_workers=2, **fit_kwargs):
    """Train one waveform configuration with one seed, unless its results already exist."""
    path = run_path(out_dir, name, seed)
    if os.path.exists(path):
        print(f"{name} seed {seed}: already done, skipping")
        return path
    os.makedirs(out_dir, exist_ok=True)
    kind = config_kind(name)
    idx = subsample_patients(data["rows"]["train"], train_fraction, seed) if train_fraction < 1 else None
    train_ds, val_ds, test_ds = make_datasets(data, kind, idx)
    n_tab = 0 if kind == "none" else train_ds.tab.shape[1]
    print(f"\n=== {name} seed {seed}: {len(train_ds):,} training ECGs, {n_tab} tabular inputs ===")
    set_seed(seed)
    model = build_model(name, n_tab)
    history = fit(model, train_ds, val_ds, save_path=path.replace(".npz", ".pt"),
                  num_workers=num_workers, **fit_kwargs)
    np.savez(path, val=predict(model, val_ds, num_workers=num_workers),
             test=predict(model, test_ds, num_workers=num_workers),
             history=json.dumps(history), n_train=len(train_ds))
    return path


def run_baselines(data, out_dir, seeds=(0,)):
    """All tabular baselines. Logistic regression is deterministic, so it runs with seed 0 only."""
    os.makedirs(out_dir, exist_ok=True)
    for name, (_, kind) in baselines.BASELINES.items():
        for seed in (seeds if kind == "xgb" else (0,)):
            path = run_path(out_dir, name, seed)
            if os.path.exists(path):
                print(f"{name} seed {seed}: already done, skipping")
                continue
            val, test = baselines.run_baseline(data, name, seed)
            np.savez(path, val=val, test=test, n_train=len(data["rows"]["train"]))
            print(f"{name} seed {seed}: done")


def load_runs(out_dir):
    """{config: {"val": [arrays per seed], "test": [...]}} from the saved .npz files."""
    runs = {}
    for path in sorted(glob.glob(os.path.join(out_dir, "*_seed*.npz"))):
        name, seed = re.match(r"(.+)_seed(\d+)\.npz$", os.path.basename(path)).groups()
        f = np.load(path)
        runs.setdefault(name, {"val": [], "test": [], "seeds": []})
        runs[name]["val"].append(f["val"])
        runs[name]["test"].append(f["test"])
        runs[name]["seeds"].append(int(seed))
    return runs


def averaged(runs, name, split):
    """Seed-averaged probabilities of one configuration."""
    return np.mean(runs[name][split], axis=0)


def late_fusion(runs, data, a="waveform_only", b="measurements_xgb"):
    """Per-label logistic regression on [logit(A), logit(B)], fitted on validation."""
    yv = data["labels"]["val"]
    va, vb, ta, tb = averaged(runs, a, "val"), averaged(runs, b, "val"), averaged(runs, a, "test"), averaged(runs, b, "test")
    val_out, test_out = np.zeros_like(va), np.zeros_like(ta)
    for j in range(yv.shape[1]):
        keep = ~np.isnan(yv[:, j])
        xv = np.column_stack([logit(va[:, j]), logit(vb[:, j])])
        xt = np.column_stack([logit(ta[:, j]), logit(tb[:, j])])
        lr = LogisticRegression(max_iter=1000).fit(xv[keep], yv[keep, j])
        val_out[:, j], test_out[:, j] = lr.predict_proba(xv)[:, 1], lr.predict_proba(xt)[:, 1]
    return val_out, test_out


def subgroup_aurocs(probs, labels, rows):
    """Test AUROC per label in subgroups: care setting, sex, age band."""
    groups = {}
    if "location_setting" in rows:
        for s in sorted(rows["location_setting"].dropna().unique()):
            groups[f"setting={s}"] = (rows["location_setting"] == s).to_numpy()
    sex = rows["sex"].astype(str).str.lower()
    for s in sorted(sex.unique()):
        groups[f"sex={s}"] = (sex == s).to_numpy()
    age = rows["age_at_ecg"]
    for name, lo, hi in (("age <50", 0, 50), ("age 50-64", 50, 65), ("age 65-79", 65, 80), ("age 80+", 80, 200)):
        groups[name] = ((age >= lo) & (age < hi)).to_numpy()
    out = []
    for gname, mask in groups.items():
        row = {"group": gname, "n": int(mask.sum())}
        for j, lab in enumerate(LABELS):
            keep = mask & ~np.isnan(labels[:, j])
            y = labels[keep, j]
            row[lab] = roc_auc_score(y, probs[keep, j]) if len(np.unique(y)) == 2 else np.nan
        out.append(row)
    return pd.DataFrame(out).set_index("group")


def summarise(data, out_dir, n_boot=1000):
    """Build every summary table from the saved runs; saves CSVs to <out_dir>/summary."""
    runs = load_runs(out_dir)
    if "waveform_only" in runs and "measurements_xgb" in runs:
        val, test = late_fusion(runs, data)
        runs["late_fusion"] = {"val": [val], "test": [test], "seeds": [0]}
    yv, yt = data["labels"]["val"], data["labels"]["test"]
    sdir = os.path.join(out_dir, "summary")
    os.makedirs(sdir, exist_ok=True)
    res = {}

    # Per-seed AUROC: mean and SD over seeds
    rows = []
    for name, r in runs.items():
        per_seed = np.array([per_label_auroc(t, yt) for t in r["test"]])
        for j, lab in enumerate(LABELS):
            rows.append({"config": name, "label": lab, "seeds": len(r["seeds"]),
                         "auroc_mean": per_seed[:, j].mean(), "auroc_sd": per_seed[:, j].std(ddof=1) if len(per_seed) > 1 else np.nan})
    res["auroc_by_seed"] = pd.DataFrame(rows)

    # Seed-averaged model: AUROC with bootstrap CI, screening, calibration
    ci, screen, calib = [], [], []
    for name in runs:
        pv, pt = averaged(runs, name, "val"), averaged(runs, name, "test")
        ci.append(auroc_ci_table(pt, yt, LABELS, n_boot=n_boot).assign(config=name))
        screen.append(screening_report(pv, yv, pt, yt, LABELS, 0.90, 0.05).assign(config=name))
        calib.append(calibration_table(pv, yv, pt, yt, LABELS).assign(config=name))
    res["auroc_ci"] = pd.concat(ci).reset_index().set_index(["config", "label"])
    res["screening"] = pd.concat(screen).reset_index().set_index(["config", "label"])
    res["calibration"] = pd.concat(calib).reset_index().set_index(["config", "label"])

    # Paired comparisons
    comps = []
    for a, b in COMPARISONS:
        if a in runs and b in runs:
            t = compare_table(yt, averaged(runs, a, "test"), averaged(runs, b, "test"), LABELS, n_boot=n_boot)
            comps.append(t.assign(comparison=f"{b} vs {a}"))
    if comps:
        res["comparisons"] = pd.concat(comps).reset_index().set_index(["comparison", "label"])

    # Subgroups
    res["subgroups"] = pd.concat(
        [subgroup_aurocs(averaged(runs, n, "test"), yt, data["rows"]["test"]).assign(config=n) for n in runs]
    ).reset_index().set_index(["config", "group"])

    # Structural disease score against the dataset's own SHD flag (published definition)
    flag = data["rows"]["test"]["shd_moderate_or_greater_flag"].to_numpy(dtype=float)
    keep = ~np.isnan(flag)
    res["shd_published_definition"] = pd.DataFrame([
        {"config": n, "prevalence": flag[keep].mean(),
         "auroc": roc_auc_score(flag[keep], averaged(runs, n, "test")[keep, LABELS.index("StructuralDisease")])}
        for n in runs]).set_index("config")

    for name, df in res.items():
        df.to_csv(os.path.join(sdir, f"{name}.csv"))
    pd.set_option("display.width", 220)
    print("\nTest AUROC (seed-averaged model) with 95% bootstrap interval:")
    print(res["auroc_ci"].round(3).to_string())
    if "comparisons" in res:
        print("\nPaired comparisons (B minus A, AUROC):")
        print(res["comparisons"].round(3).to_string())
    print("\nAny-SHD score against the published SHD definition:")
    print(res["shd_published_definition"].round(3).to_string())
    return res
