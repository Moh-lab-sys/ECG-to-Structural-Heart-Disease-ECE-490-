"""Load the EchoNext files into datasets for the waveform model.

EchoNext ships, for each split (train, val, test, no_split), a waveform file
EchoNext_<split>_waveforms.npy of shape (N, 1, 2500, 12): a 10 s, 12-lead
ECG at 250 Hz. The dataset authors already median-filtered each lead,
clipped it at the 0.1st and 99.9th percentiles and normalised it, so no
further signal processing is done here.

One metadata table, EchoNext_metadata_100k.csv, covers all splits through
its `split` column. Its rows for a split, in file order, line up with the
rows of that split's waveform file.

This module:
1. picks the metadata rows of a split and checks they match the waveform file;
2. maps the 12 echo flags to the 4 project labels (docs/preprocessing.md,
   section 1), leaving a label missing (NaN) when it cannot be decided;
3. turns age and sex into model inputs, scaling age with training-split
   statistics only;
4. reorders each ECG to (12, 2500), the layout ECGResNet expects;
5. builds the tabular inputs for fusion (age, sex and the standard ECG
   measurements), with medians, means and standard deviations taken from
   the training split only and a 0/1 flag for each measurement that can be
   missing (PR and atrial rate are undefined in atrial fibrillation);
6. optionally writes a compact float16 copy of each waveform file, already
   in (N, 12, 2500) order. It is a quarter of the size of the float64
   original, so it fits in the page cache of a Colab machine and training
   no longer waits on the disk.

The no_split ECGs are never loaded. Waveform files are memory-mapped, so
ECGs are read from disk one at a time instead of all at once.
"""

import os

import numpy as np
import pandas as pd

from train import ECGDataset
from waveform_model import LABELS

METADATA_FILE = "EchoNext_metadata_100k.csv"
WAVEFORM_FILE = "EchoNext_{split}_waveforms.npy"
COMPACT_FILE = "EchoNext_{split}_waveforms_f16.npy"  # written by convert_waveforms()

# Standard ECG measurements in the metadata, used by the measurement models
# and by the fusion model. Echo measurements are never inputs (label leakage).
MEASUREMENTS = ["ventricular_rate", "atrial_rate", "pr_interval", "qrs_duration", "qt_corrected"]

# Usual 12-lead order. Check it against the EchoNext dataset page before
# naming leads in the report.
LEAD_NAMES = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]

# Echo flags behind each project label (docs/preprocessing.md, section 1).
LABEL_SOURCES = {
    "StructuralDisease": [
        "shd_moderate_or_greater_flag",
        "rv_systolic_dysfunction_moderate_or_greater_flag",
        "pasp_gte_45_flag",
        "pericardial_effusion_moderate_large_flag",
        "tr_max_gte_32_flag",
    ],
    "ReducedEF": ["lvef_lte_45_flag"],
    "ValvularDisease": [
        "aortic_stenosis_moderate_or_greater_flag",
        "aortic_regurgitation_moderate_or_greater_flag",
        "mitral_regurgitation_moderate_or_greater_flag",
        "tricuspid_regurgitation_moderate_or_greater_flag",
        "pulmonary_regurgitation_moderate_or_greater_flag",
    ],
    "LVH": ["lvwt_gte_13_flag"],
}


def find_file(data_dir, name):
    """Path of `name` inside data_dir, ignoring upper/lower case.

    Colab runs on Linux, where file names are case-sensitive.
    """
    for f in os.listdir(data_dir):
        if f.lower() == name.lower():
            return os.path.join(data_dir, f)
    raise FileNotFoundError(f"{name} not found in {data_dir}")


def make_labels(meta):
    """Map the 12 echo flags to the 4 labels: array of shape (N, 4) with 0, 1 or NaN.

    A label is 1 if any of its source flags is 1, and 0 if all of them are 0.
    If none is 1 but some are missing, the label is NaN (unknown), so the
    training loss skips it instead of counting it as a negative.
    """
    cols = []
    for name in LABELS:
        flags = meta[LABEL_SOURCES[name]]
        positive = (flags == 1).any(axis=1)
        label = positive.astype(float)
        label[~positive & flags.isna().any(axis=1)] = np.nan
        cols.append(label.to_numpy())
    return np.stack(cols, axis=1).astype(np.float32)


def sex_code(meta):
    """Sex as 0 (female) or 1 (male)."""
    codes = {"female": 0.0, "male": 1.0, "0": 0.0, "1": 1.0, "0.0": 0.0, "1.0": 1.0}
    sex = meta["sex"].astype(str).str.strip().str.lower().map(codes)
    if sex.isna().any():
        raise ValueError("unexpected values in the sex column: expected male/female")
    return sex


def age_sex(meta, age_mean, age_std, age_median):
    """Age and sex as model inputs, in the order of TABULAR_FEATURES.

    Age is standardised with the training-split mean and standard deviation
    (a missing age gets the training median). Sex becomes 0 (female) or 1 (male).
    """
    age = meta["age_at_ecg"].fillna(age_median)
    return np.stack([(age - age_mean) / age_std, sex_code(meta)], axis=1).astype(np.float32)


class TabularPrep:
    """Turns metadata rows into tabular model inputs, fitted on the training split only.

    kind="age_sex": standardised age and sex (2 columns).
    kind="all":     age, sex, the 5 ECG measurements, and a 0/1 "was missing"
                    flag for every column that has missing values in the
                    training split.
    Missing values are filled with the training median before standardising,
    so a filled value sits at the training median and its flag says it was
    missing. Care setting and race/ethnicity are never inputs: care setting is
    a shortcut (inpatients are sicker) and race is only used to compare groups.
    """

    def __init__(self, train_rows):
        cols = ["age_at_ecg"] + MEASUREMENTS
        self.cols = cols
        self.median = train_rows[cols].median()
        filled = train_rows[cols].fillna(self.median)
        self.mean = filled.mean()
        self.std = filled.std().replace(0, 1.0)
        self.flag_cols = [c for c in cols if train_rows[c].isna().any()]

    def names(self, kind):
        """Column names of the inputs for one kind, in order."""
        if kind == "age_sex":
            return ["age_at_ecg", "sex"]
        if kind == "all":
            return ["age_at_ecg", "sex"] + MEASUREMENTS + [f"{c}_missing" for c in self.flag_cols]
        raise ValueError(f"unknown tabular kind: {kind}")

    def transform(self, rows, kind):
        """Array of shape (N, len(self.names(kind))), float32."""
        z = (rows[self.cols].fillna(self.median) - self.mean) / self.std
        parts = [z["age_at_ecg"], sex_code(rows)]
        if kind == "all":
            parts += [z[c] for c in MEASUREMENTS]
            parts += [rows[c].isna().astype(float) for c in self.flag_cols]
        elif kind != "age_sex":
            raise ValueError(f"unknown tabular kind: {kind}")
        return np.stack([np.asarray(p, dtype=float) for p in parts], axis=1).astype(np.float32)


class LeadsFirst:
    """View of an (N, 1, 2500, 12) waveform array that returns each ECG as (12, 2500).

    Reorders one ECG at a time when it is read, so a memory-mapped file is
    never copied as a whole.
    """

    def __init__(self, waveforms):
        self.w = waveforms

    def __len__(self):
        return self.w.shape[0]

    def __getitem__(self, i):
        # (1, 2500, 12) -> (2500, 12) -> (12, 2500)
        return self.w[i, 0].T


class IndexedView:
    """The ECGs of `waves` at positions `idx`, read one at a time.

    Used to train on a subset of patients without copying a memory-mapped
    file into RAM (fancy indexing a memmap would copy it).
    """

    def __init__(self, waves, idx):
        self.w, self.idx = waves, np.asarray(idx)

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        return self.w[self.idx[i]]


def load_split(data_dir, split, meta):
    """Metadata rows and memory-mapped waveforms of one split, checked to line up."""
    rows = meta[meta["split"] == split].reset_index(drop=True)
    waves = np.load(find_file(data_dir, WAVEFORM_FILE.format(split=split)), mmap_mode="r")
    if waves.shape[0] != len(rows) or waves.shape[1:] != (1, 2500, 12):
        raise ValueError(f"{split}: {len(rows)} metadata rows but waveforms of shape {waves.shape}")
    return rows, waves


def leads_first_waves(data_dir, split, n_rows):
    """Waveforms of one split as an (N, 12, 2500) array-like.

    Uses the compact float16 copy when convert_waveforms() has written it,
    and otherwise reorders the original file one ECG at a time.
    """
    compact = os.path.join(data_dir, COMPACT_FILE.format(split=split))
    if os.path.exists(compact):
        waves = np.load(compact, mmap_mode="r")
        if waves.shape != (n_rows, 12, 2500):
            raise ValueError(f"{split}: {n_rows} metadata rows but compact waveforms of shape {waves.shape}")
        return waves
    waves = np.load(find_file(data_dir, WAVEFORM_FILE.format(split=split)), mmap_mode="r")
    if waves.shape != (n_rows, 1, 2500, 12):
        raise ValueError(f"{split}: {n_rows} metadata rows but waveforms of shape {waves.shape}")
    return LeadsFirst(waves)


def convert_waveforms(data_dir, split, chunk=2000):
    """Write the compact float16, (N, 12, 2500) copy of one split's waveform file.

    Reads the original in chunks, so it never needs the whole file in RAM.
    The copy is written under a temporary name and renamed at the end, so a
    half-written file is never picked up. Returns the largest rounding error,
    to confirm float16 keeps the signal (it should be around 0.01 or less).
    """
    final = os.path.join(data_dir, COMPACT_FILE.format(split=split))
    if os.path.exists(final):
        return 0.0
    src = np.load(find_file(data_dir, WAVEFORM_FILE.format(split=split)), mmap_mode="r")
    n = src.shape[0]
    tmp = final + ".partial.npy"
    out = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float16, shape=(n, 12, 2500))
    worst = 0.0
    for start in range(0, n, chunk):
        block = np.transpose(np.asarray(src[start:start + chunk, 0], dtype=np.float32), (0, 2, 1))
        if not np.isfinite(block).all() or np.abs(block).max() > 6e4:
            raise ValueError(f"{split}: values outside the float16 range near row {start}")
        out[start:start + chunk] = block.astype(np.float16)
        worst = max(worst, float(np.abs(out[start:start + chunk].astype(np.float32) - block).max()))
    out.flush()
    del out
    os.replace(tmp, final)
    return worst


def subsample_patients(rows, fraction, seed=0):
    """Row positions of a random share of patients (all ECGs of each chosen patient).

    For learning curves: sampling patients, not ECGs, keeps a patient's ECGs together.
    """
    if fraction >= 1:
        return np.arange(len(rows))
    patients = rows["patient_key"].unique()
    rng = np.random.default_rng(seed)
    chosen = rng.choice(patients, size=max(1, int(round(fraction * len(patients)))), replace=False)
    return np.flatnonzero(rows["patient_key"].isin(chosen).to_numpy())


def load_data(data_dir):
    """Everything the experiments need, loaded once.

    Returns a dict with, per split: metadata rows ("rows"), (N, 12, 2500)
    waveforms ("waves") and labels ("labels"); plus "prep", a TabularPrep
    fitted on the training split.
    """
    meta = pd.read_csv(find_file(data_dir, METADATA_FILE), low_memory=False)
    data = {"rows": {}, "waves": {}, "labels": {}}
    for split in ("train", "val", "test"):
        rows = meta[meta["split"] == split].reset_index(drop=True)
        data["rows"][split] = rows
        data["waves"][split] = leads_first_waves(data_dir, split, len(rows))
        data["labels"][split] = make_labels(rows)
    data["prep"] = TabularPrep(data["rows"]["train"])
    return data


def make_datasets(data, tabular="none", train_idx=None):
    """ECGDatasets for train, val and test from load_data() output.

    tabular: "none" (waveform only), "age_sex" or "all" (see TabularPrep).
    train_idx: optional row positions of the training split to use.
    """
    out = []
    for split in ("train", "val", "test"):
        rows, waves, labels = data["rows"][split], data["waves"][split], data["labels"][split]
        if split == "train" and train_idx is not None:
            rows, waves, labels = rows.iloc[train_idx], IndexedView(waves, train_idx), labels[train_idx]
        tab = None if tabular == "none" else data["prep"].transform(rows, tabular)
        out.append(ECGDataset(waves, labels, tab))
    return tuple(out)


def build_datasets(data_dir, use_tabular=False):
    """ECGDatasets for train, val and test, ready for train.fit().

    With use_tabular=True, each ECG also carries scaled age and sex, for a
    model built with ECGResNet(n_tabular=2).
    """
    meta = pd.read_csv(find_file(data_dir, METADATA_FILE), low_memory=False)
    # Age statistics come from the training split only and are reused for val and test.
    train_age = meta.loc[meta["split"] == "train", "age_at_ecg"]
    age_stats = (train_age.mean(), train_age.std(), train_age.median())

    datasets = []
    for split in ("train", "val", "test"):
        rows, waves = load_split(data_dir, split, meta)
        tab = age_sex(rows, *age_stats) if use_tabular else None
        datasets.append(ECGDataset(LeadsFirst(waves), make_labels(rows), tab))
    return tuple(datasets)


if __name__ == "__main__":
    # Smoke test on fake files in the EchoNext format: checks file loading,
    # row alignment, label mapping and shapes. No real data is used.
    import tempfile

    rng = np.random.default_rng(0)
    sizes = {"train": 40, "val": 10, "test": 10, "no_split": 5}
    # Splits in mixed order, to check that rows are picked by the split column.
    splits = np.concatenate([[s] * n for s, n in sizes.items()])
    rng.shuffle(splits)
    meta = pd.DataFrame({
        "split": splits,
        "age_at_ecg": rng.integers(18, 91, len(splits)).astype(float),
        "sex": rng.choice(["male", "female"], len(splits)),
    })
    for col in sorted({c for cols in LABEL_SOURCES.values() for c in cols}):
        meta[col] = (rng.random(len(splits)) < 0.2).astype(float)
    meta.loc[meta.index[:8], "lvef_lte_45_flag"] = np.nan  # a few missing flags

    waves = {s: rng.standard_normal((n, 1, 2500, 12)).astype(np.float32) for s, n in sizes.items()}
    with tempfile.TemporaryDirectory() as d:
        meta.to_csv(os.path.join(d, METADATA_FILE), index=False)
        for s, w in waves.items():
            np.save(os.path.join(d, WAVEFORM_FILE.format(split=s)), w)

        train_ds, val_ds, test_ds = build_datasets(d, use_tabular=True)
        x, tab, y = train_ds[0]
        assert np.array_equal(x.numpy(), waves["train"][0, 0].T), "leads reordered wrongly"
        print(f"sizes: train {len(train_ds)}, val {len(val_ds)}, test {len(test_ds)}")
        print(f"one ECG {tuple(x.shape)}, age/sex {tuple(tab.shape)}, labels {tuple(y.shape)}")
        print(f"missing ReducedEF labels in train: {int(np.isnan(train_ds.y[:, 1]).sum())}")
        # Close the memory-mapped files before the folder is deleted (needed on Windows).
        del train_ds, val_ds, test_ds
