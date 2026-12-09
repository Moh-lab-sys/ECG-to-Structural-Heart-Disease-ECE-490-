"""Exploratory data analysis of the EchoNext metadata (aggregates only).

Writes tables (CSV) and figures (PNG) to an output folder. Every output is a
count, rate or summary statistic over many patients; no individual rows are
written, so the outputs can go into the report.

1. split sizes: ECGs, patients, ECGs per patient;
2. label prevalence and missing labels per split;
3. label co-occurrence on the training split, P(column | row);
4. missing values of the tabular inputs per split;
5. age and sex per split, with an age histogram;
6. prevalence by age band and sex (training split);
7. prevalence by care setting (training split), which shows why care
   setting is kept out of the inputs;
8. ECG measurements by label: median and interquartile range in positives
   and negatives (training split).
"""

import os

import numpy as np
import pandas as pd

from echonext import MEASUREMENTS, make_labels, sex_code
from waveform_model import LABELS

SPLITS = ("train", "val", "test")


def run_eda(meta, out_dir):
    """Run every step on the metadata table; returns a dict of DataFrames."""
    # Figure objects, not pyplot: switching the pyplot backend here would stop a
    # notebook from showing its own charts afterwards.
    from matplotlib.figure import Figure

    os.makedirs(out_dir, exist_ok=True)
    meta = meta[meta["split"].isin(SPLITS)].reset_index(drop=True)
    labels = pd.DataFrame(make_labels(meta), columns=LABELS)
    out = {}

    # 1. Split sizes
    g = meta.groupby("split")
    per_patient = g["patient_key"].value_counts()
    out["split_sizes"] = pd.DataFrame({
        "ecgs": g.size(),
        "patients": g["patient_key"].nunique(),
        "ecgs_per_patient_mean": per_patient.groupby(level=0).mean(),
        "ecgs_per_patient_max": per_patient.groupby(level=0).max(),
    }).loc[list(SPLITS)]
    overlap = {f"{a}&{b}": len(set(meta.loc[meta.split == a, "patient_key"]) & set(meta.loc[meta.split == b, "patient_key"]))
               for a, b in (("train", "val"), ("train", "test"), ("val", "test"))}
    out["patient_overlap"] = pd.Series(overlap, name="shared_patients").to_frame()

    # 2. Prevalence and missing labels
    prev = labels.groupby(meta["split"]).mean().loc[list(SPLITS)]
    miss = labels.isna().groupby(meta["split"]).mean().loc[list(SPLITS)]
    out["label_prevalence"] = prev
    out["label_missing"] = miss

    # 3. Co-occurrence on train: P(column label = 1 | row label = 1)
    tr = labels[meta["split"] == "train"]
    co = pd.DataFrame(index=LABELS, columns=LABELS, dtype=float)
    for a in LABELS:
        given = tr[tr[a] == 1]
        for b in LABELS:
            co.loc[a, b] = given[b].mean()
    out["cooccurrence_train"] = co

    # 4. Missing tabular inputs
    cols = ["age_at_ecg", "sex"] + MEASUREMENTS
    out["input_missing"] = meta[cols].isna().groupby(meta["split"]).mean().loc[list(SPLITS)]

    # 5. Age and sex
    sex = sex_code(meta)
    out["demographics"] = pd.DataFrame({
        "age_mean": meta.groupby("split")["age_at_ecg"].mean(),
        "age_sd": meta.groupby("split")["age_at_ecg"].std(),
        "male_share": sex.groupby(meta["split"]).mean(),
    }).loc[list(SPLITS)]
    fig = Figure(figsize=(6, 3.5))
    ax = fig.subplots()
    for s in SPLITS:
        ax.hist(meta.loc[meta.split == s, "age_at_ecg"].dropna(), bins=30, density=True, histtype="step", label=s)
    ax.set_xlabel("age at ECG (years)")
    ax.set_ylabel("density")
    ax.legend()
    ax.set_title("Age by split")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "age_by_split.png"), dpi=150)

    # 6. Prevalence by age band and sex (train)
    trm = meta[meta["split"] == "train"]
    band = pd.cut(trm["age_at_ecg"], [0, 40, 50, 60, 70, 80, 120], right=False,
                  labels=["<40", "40-49", "50-59", "60-69", "70-79", "80+"])
    out["prevalence_by_age"] = tr.groupby(band, observed=True).mean()
    out["prevalence_by_sex"] = tr.groupby(sex[trm.index].map({0.0: "female", 1.0: "male"})).mean()
    fig = Figure(figsize=(10, 3.5))
    axes = fig.subplots(1, 2)
    out["prevalence_by_age"].plot(ax=axes[0], marker="o", title="Prevalence by age (train)")
    out["prevalence_by_sex"].T.plot(kind="bar", ax=axes[1], title="Prevalence by sex (train)", rot=0)
    for ax in axes:
        ax.set_ylabel("share positive")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "prevalence_by_age_sex.png"), dpi=150)

    # 7. Prevalence by care setting (train)
    if "location_setting" in meta.columns:
        setting = trm["location_setting"].fillna("missing")
        out["prevalence_by_setting"] = tr.groupby(setting).mean().assign(ecgs=setting.value_counts())

    # 8. Measurements by label (train)
    rows = []
    for name in LABELS:
        for status, mask in (("positive", tr[name] == 1), ("negative", tr[name] == 0)):
            q = trm.loc[mask.to_numpy(), MEASUREMENTS].quantile([0.25, 0.5, 0.75])
            for c in MEASUREMENTS:
                rows.append({"label": name, "status": status, "measurement": c,
                             "median": q.loc[0.5, c], "q1": q.loc[0.25, c], "q3": q.loc[0.75, c]})
    out["measurements_by_label"] = pd.DataFrame(rows)

    for name, df in out.items():
        df.to_csv(os.path.join(out_dir, f"{name}.csv"))
    return out


if __name__ == "__main__":
    # Smoke test on a synthetic metadata table in the EchoNext layout.
    import tempfile
    from echonext import LABEL_SOURCES

    rng = np.random.default_rng(0)
    n = 900
    meta = pd.DataFrame({
        "split": rng.choice(["train", "val", "test", "no_split"], n, p=[0.7, 0.1, 0.1, 0.1]),
        "patient_key": rng.integers(0, 400, n),
        "age_at_ecg": rng.normal(60, 15, n),
        "sex": rng.choice(["male", "female"], n),
        "location_setting": rng.choice(["outpatient", "inpatient", "emergency", "procedural"], n),
    })
    for c in MEASUREMENTS:
        meta[c] = rng.normal(100, 20, n)
    meta.loc[rng.random(n) < 0.1, "pr_interval"] = np.nan
    for col in sorted({c for cols in LABEL_SOURCES.values() for c in cols}):
        meta[col] = (rng.random(n) < 0.15).astype(float)
    with tempfile.TemporaryDirectory() as d:
        res = run_eda(meta, d)
        print(sorted(os.listdir(d)))
    pd.set_option("display.width", 200)
    print(res["split_sizes"].round(2))
    print(res["label_prevalence"].round(3))
