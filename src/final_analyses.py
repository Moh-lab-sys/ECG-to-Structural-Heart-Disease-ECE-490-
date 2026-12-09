"""Final CPU-only analyses for the report: efficiency, training-set size, label noise, error analysis.

Nothing here retrains the 1D ResNet (free GPU time ran out). Everything uses the
models and predictions already saved on Drive, plus XGBoost and logistic
regression, which train in minutes on a CPU.

1. Efficiency (run_efficiency_compute, finish_efficiency): size, compute and
   CPU speed of every architecture the team tried, next to its AUROC.
2. Training-set size (run_learning_curve): the measurement model (XGBoost)
   trained on random shares of the training patients, next to the waveform
   runs trained on growing parts of the training file.
3. Label noise (run_label_noise_xgb, run_label_noise_probe,
   run_test_label_noise): robustness against imperfect ground truth.
   a. XGBoost retrained with corrupted training and validation labels;
   b. the frozen 1D ResNet with a new linear head trained on corrupted labels
      (the only CPU-feasible way to retrain part of the waveform model);
   c. the trained model scored against corrupted test labels, to show how
      noise in the reference standard pulls the measured AUROC down.
   Two kinds of noise: symmetric flips (both directions), and missed disease
   (positives recorded as negatives, e.g. disease that developed after the
   echo or was under-graded). Test labels stay clean in (a) and (b).
4. Error analysis (run_error_analysis): who the model misses and who it
   over-refers at the 90%-sensitivity threshold, how close those errors sit
   to the echo cut-off that defines each label, failure modes (no PR interval,
   wide QRS, fast or slow heart rate, year of recording), and group-averaged
   heartbeats of true/false positives and negatives.

Only aggregates are saved or printed (no per-patient rows, no single ECGs),
under <out_dir>/summary/final_*.csv and <out_dir>/figures/final_*.png.
Each step skips its work when its CSV already exists, so a cell can be re-run
after a disconnect.
"""

import json
import os
import platform
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

import baselines
from echonext import LEAD_NAMES, make_datasets, sex_code, subsample_patients
from experiments import averaged, load_runs
from metrics import bootstrap_ci, screening_report, threshold_for_sensitivity
from train import per_label_auroc
from waveform_model import LABELS, ECGResNet

MAIN = "waveform_age_sex"  # the model behind the screening results in the report
TARGET_SENS = 0.90

# Best validation mean AUROC of the team notebook models (5 epochs, Adam,
# unweighted BCE, single run), as printed in the notebook. Their test AUROCs
# were only plotted, not printed, so validation AUROC is the common measure.
TEAM_VAL_AUROC = {
    "1D CNN (team)": 0.815,
    "2D CNN on lead x time grid (team)": 0.812,
    "GRU RNN (team)": 0.818,
    "CRNN, CNN + GRU (team)": 0.819,
    "Autoencoder encoder + linear head (team)": 0.707,
}

# Overnight runs of 13 Nov: waveform_only trained on the part of the training
# file downloaded so far (the first N ECGs in file order, one run each),
# test AUROC per label in LABELS order, as printed in the notebook.
WAVEFORM_PARTIAL = [
    (4153, [0.813, 0.864, 0.780, 0.742]),
    (10165, [0.818, 0.879, 0.801, 0.755]),
    (14183, [0.824, 0.883, 0.800, 0.755]),
    (17429, [0.824, 0.888, 0.807, 0.751]),
]

NOISE_LEVELS = [("none", 0.0),
                ("symmetric", 0.05), ("symmetric", 0.10), ("symmetric", 0.20), ("symmetric", 0.30),
                ("missed disease", 0.10), ("missed disease", 0.20), ("missed disease", 0.30),
                ("missed disease", 0.50)]

VALVES = ["aortic_stenosis_value", "aortic_regurgitation_value", "mitral_regurgitation_value",
          "tricuspid_regurgitation_value", "pulmonary_regurgitation_value"]


def _paths(out_dir, name, kind="summary"):
    d = os.path.join(out_dir, kind)
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, name)


def _show(df, title, digits=3):
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    pd.set_option("display.max_rows", 200)
    print(f"\n{title}")
    print(df.round(digits).to_string())


# ====================================================================== 1. efficiency

class _Wrap(nn.Module):
    """Gives a plain network the (x, tab=None) interface of ECGResNet."""

    def __init__(self, net, image=False):
        super().__init__()
        self.net, self.image = net, image

    def forward(self, x, tab=None):
        return self.net(x[:, None] if self.image else x)


class GRUNet(nn.Module):
    """The team's RNN (c2=64) and CRNN (c2=128): two strided convolutions, then a bidirectional GRU."""

    def __init__(self, c1=64, c2=64, hidden=128):
        super().__init__()
        self.down = nn.Sequential(nn.Conv1d(12, c1, 7, stride=5, padding=3), nn.BatchNorm1d(c1), nn.ReLU(),
                                  nn.Conv1d(c1, c2, 5, stride=5, padding=2), nn.BatchNorm1d(c2), nn.ReLU())
        self.gru = nn.GRU(c2, hidden, batch_first=True, bidirectional=True)
        self.out = nn.Sequential(nn.Dropout(0.3), nn.Linear(2 * hidden, 4))

    def forward(self, x, tab=None):
        h, _ = self.gru(self.down(x).transpose(1, 2))
        return self.out(h.mean(1))


def team_cnn1d():
    blk = lambda i, o: [nn.Conv1d(i, o, 7, padding=3), nn.BatchNorm1d(o), nn.ReLU(), nn.MaxPool1d(2)]
    return _Wrap(nn.Sequential(*blk(12, 32), *blk(32, 64), *blk(64, 128), *blk(128, 128),
                               nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(128, 4)))


def team_cnn2d():
    blk = lambda i, o, pool: [nn.Conv2d(i, o, (3, 7), padding=(1, 3)), nn.BatchNorm2d(o), nn.ReLU(),
                              nn.MaxPool2d(pool)]
    return _Wrap(nn.Sequential(*blk(1, 16, (1, 2)), *blk(16, 32, (1, 2)), *blk(32, 64, (2, 2)),
                               *blk(64, 128, (2, 2)), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3),
                               nn.Linear(128, 4)), image=True)


def team_ae_classifier():
    """What runs at inference: the encoder and the linear head (the decoder is only for pre-training)."""
    enc = nn.Sequential(nn.Conv1d(12, 32, 7, stride=5, padding=3), nn.BatchNorm1d(32), nn.ReLU(),
                        nn.Conv1d(32, 64, 5, stride=5, padding=2), nn.BatchNorm1d(64), nn.ReLU(),
                        nn.Conv1d(64, 128, 5, stride=5, padding=2), nn.BatchNorm1d(128), nn.ReLU())
    head = nn.Sequential(nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(128, 4))
    return _Wrap(nn.Sequential(enc, head))


RESNET_CONFIGS = {
    "1D ResNet, ECG only (ours)": "waveform_only",
    "1D ResNet + age/sex (ours, main)": "waveform_age_sex",
    "1D ResNet + age/sex + measurements (ours)": "waveform_all",
}


def architectures(n_all=10):
    """{name: (builder, number of tabular inputs)} for every network the team trained."""
    return {
        "1D ResNet, ECG only (ours)": (lambda: ECGResNet(), 0),
        "1D ResNet + age/sex (ours, main)": (lambda: ECGResNet(n_tabular=2), 2),
        "1D ResNet + age/sex + measurements (ours)": (lambda: ECGResNet(n_tabular=n_all), n_all),
        "1D CNN (team)": (team_cnn1d, 0),
        "2D CNN on lead x time grid (team)": (team_cnn2d, 0),
        "GRU RNN (team)": (lambda: GRUNet(64, 64), 0),
        "CRNN, CNN + GRU (team)": (lambda: GRUNet(64, 128), 0),
        "Autoencoder encoder + linear head (team)": (team_ae_classifier, 0),
    }


def _n_all(out_dir):
    """Number of tabular inputs of the saved waveform_all model (10 if it is not on disk)."""
    path = os.path.join(out_dir, "waveform_all_seed0.pt")
    if os.path.exists(path):
        return int(torch.load(path, map_location="cpu")["tab.0.weight"].shape[1])
    return 10


def count_macs(model, x, tab=None):
    """Multiply-accumulates per ECG for convolutions, linear layers and GRUs (BatchNorm, ReLU, pooling left out)."""
    macs, hooks = [], []

    def conv(m, inp, out):
        macs.append(out.numel() * (m.in_channels // m.groups) * int(np.prod(m.kernel_size)))

    def lin(m, inp, out):
        macs.append(out.numel() * m.in_features)

    def gru(m, inp, out):
        b, t, i = inp[0].shape
        d, h = (2 if m.bidirectional else 1), m.hidden_size
        macs.append(b * t * d * 3 * (i * h + h * h))

    for mod in model.modules():
        if isinstance(mod, (nn.Conv1d, nn.Conv2d)):
            hooks.append(mod.register_forward_hook(conv))
        elif isinstance(mod, nn.Linear):
            hooks.append(mod.register_forward_hook(lin))
        elif isinstance(mod, nn.GRU):
            hooks.append(mod.register_forward_hook(gru))
    with torch.no_grad():
        model(x, tab)
    for h in hooks:
        h.remove()
    return sum(macs) / x.shape[0]


@torch.no_grad()
def cpu_seconds(model, n_tab, batch, reps):
    """Median wall-clock seconds of one forward pass on a batch of random ECGs (after 3 warm-up passes)."""
    x = torch.randn(batch, 12, 2500)
    tab = torch.randn(batch, n_tab) if n_tab else None
    for _ in range(10 if batch == 1 else 2):  # warm-up: first passes include one-off set-up costs
        model(x, tab)
    times = []
    for _ in range(reps):
        t = time.perf_counter()
        model(x, tab)
        times.append(time.perf_counter() - t)
    return float(np.median(times))


def memory_child(name, n_all, batch):
    """Run in a fresh process: extra peak memory (MB) of one forward pass on `batch` ECGs."""
    import resource

    builder, n_tab = architectures(n_all)[name]
    model = builder().eval()
    x = torch.randn(batch, 12, 2500)
    tab = torch.randn(batch, n_tab) if n_tab else None
    before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    with torch.no_grad():
        model(x, tab)
    after = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return {"peak_mb": (after - before) / 1024}  # ru_maxrss is in KB on Linux


def _peak_memory_mb(name, n_all, batch):
    code = (f"import sys, json; sys.path.insert(0, {os.path.dirname(os.path.abspath(__file__))!r}); "
            f"import final_analyses as fa; print(json.dumps(fa.memory_child({name!r}, {n_all}, {batch})))")
    try:
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=900)
        return json.loads(r.stdout.strip().splitlines()[-1])["peak_mb"]
    except Exception:
        return float("nan")  # e.g. on Windows, which has no `resource` module


def cpu_name():
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def run_efficiency_compute(out_dir, reps_single=30, reps_batch=5, batch=64):
    """Size, compute, CPU speed and memory of each network. Needs no data. Saved to final_efficiency_compute.csv."""
    path = _paths(out_dir, "final_efficiency_compute.csv")
    if not os.path.exists(path):
        n_all = _n_all(out_dir)
        cpu_seconds(ECGResNet().eval(), 0, 16, 3)  # warm up the CPU kernels once before timing anything
        rows = []
        for name, (builder, n_tab) in architectures(n_all).items():
            torch.manual_seed(0)
            model = builder().eval()
            params = sum(p.numel() for p in model.parameters())
            x1 = torch.randn(1, 12, 2500)
            macs = count_macs(model, x1, torch.randn(1, n_tab) if n_tab else None)
            t1 = cpu_seconds(model, n_tab, 1, reps_single)
            tb = cpu_seconds(model, n_tab, batch, reps_batch)
            rows.append({"model": name, "params": params, "size_mb_fp32": params * 4 / 1e6,
                         "mmacs_per_ecg": macs / 1e6, "cpu_ms_per_ecg_batch1": 1e3 * t1,
                         f"cpu_ms_per_ecg_batch{batch}": 1e3 * tb / batch, f"ecgs_per_s_batch{batch}": batch / tb,
                         f"peak_mem_mb_batch{batch}": _peak_memory_mb(name, n_all, batch),
                         "cpu": cpu_name(), "torch_threads": torch.get_num_threads()})
            print(f"  {name:45s} {params:>9,} weights  {macs / 1e6:7.1f} M MACs  "
                  f"{1e3 * t1:6.1f} ms (1 ECG)  {1e3 * tb / batch:6.2f} ms/ECG (batch {batch})")
        pd.DataFrame(rows).to_csv(path, index=False)
    table = pd.read_csv(path)
    _show(table.drop(columns=["cpu"]).set_index("model"), f"Compute per architecture, CPU: {table['cpu'].iloc[0]}")
    return table


def _seed_mean_auroc(runs, name, split, labels):
    """Mean over seeds of the single model's mean AUROC over the four labels."""
    return float(np.mean([np.nanmean(per_label_auroc(p, labels)) for p in runs[name][split]]))


def xgb_cost(data, seed=0, reps=50):
    """Training time, size and CPU speed of the measurement XGBoost (4 labels x 500 trees)."""
    x = {s: data["prep"].transform(data["rows"][s], "all") for s in ("train", "test")}
    y = data["labels"]["train"]
    models, t = [], time.perf_counter()
    for j in range(len(LABELS)):
        keep = ~np.isnan(y[:, j])
        m = baselines._new_model("xgb", seed)
        m.fit(x["train"][keep], y[keep, j].astype(int))
        models.append(m)
    fit_s = time.perf_counter() - t
    size = sum(len(m.get_booster().save_raw()) for m in models) / 1e6
    one, times = x["test"][:1], []
    for _ in range(reps):
        t = time.perf_counter()
        for m in models:
            m.predict_proba(one)
        times.append(time.perf_counter() - t)
    t = time.perf_counter()
    for m in models:
        m.predict_proba(x["test"])
    per_ecg = (time.perf_counter() - t) / len(x["test"])
    return {"model": "XGBoost on measurements + age/sex (ours)", "params": np.nan, "size_mb_fp32": size,
            "mmacs_per_ecg": np.nan, "cpu_ms_per_ecg_batch1": 1e3 * float(np.median(times)),
            "cpu_ms_per_ecg_batch64": 1e3 * per_ecg, "ecgs_per_s_batch64": 1 / per_ecg,
            "train_time_cpu_min": fit_s / 60, "cpu": cpu_name(), "torch_threads": torch.get_num_threads()}


def finish_efficiency(data, out_dir):
    """Adds XGBoost and the AUROCs to the compute table; saves final_efficiency.csv and a figure."""
    path = _paths(out_dir, "final_efficiency.csv")
    if not os.path.exists(path):
        table = pd.read_csv(_paths(out_dir, "final_efficiency_compute.csv"))
        table = pd.concat([table, pd.DataFrame([xgb_cost(data)])], ignore_index=True)
        runs = load_runs(out_dir)
        yv, yt = data["labels"]["val"], data["labels"]["test"]
        val, test, epochs = [], [], []
        for name in table["model"]:
            cfg = RESNET_CONFIGS.get(name) or ("measurements_xgb" if name.startswith("XGBoost") else None)
            if cfg in runs:
                val.append(_seed_mean_auroc(runs, cfg, "val", yv))
                test.append(_seed_mean_auroc(runs, cfg, "test", yt))
            else:
                val.append(TEAM_VAL_AUROC.get(name, np.nan))
                test.append(np.nan)
            epochs.append(_epochs_run(out_dir, cfg) if cfg in RESNET_CONFIGS.values() else np.nan)
        table["val_mean_auroc"], table["test_mean_auroc_single_model"], table["epochs_run_mean"] = val, test, epochs
        table.to_csv(path, index=False)
    table = pd.read_csv(path)
    cols = ["model", "val_mean_auroc", "test_mean_auroc_single_model", "params", "size_mb_fp32", "mmacs_per_ecg",
            "cpu_ms_per_ecg_batch1", "cpu_ms_per_ecg_batch64", "ecgs_per_s_batch64", "peak_mem_mb_batch64",
            "epochs_run_mean", "train_time_cpu_min"]
    _show(table[[c for c in cols if c in table]].set_index("model"),
          "Accuracy vs cost (AUROC: mean over the 4 labels; team models: validation only, 5 epochs)")
    _plot_efficiency(table, _paths(out_dir, "final_efficiency.png", "figures"))
    return table


def _epochs_run(out_dir, cfg):
    import glob
    n = []
    for p in glob.glob(os.path.join(out_dir, f"{cfg}_seed*.npz")):
        f = np.load(p)
        if "history" in f:
            n.append(len(json.loads(str(f["history"]))))
    return float(np.mean(n)) if n else np.nan


def _plot_efficiency(table, path):
    from matplotlib.figure import Figure

    t = table.dropna(subset=["val_mean_auroc"])
    fig = Figure(figsize=(8, 5))
    ax = fig.subplots()
    size = np.where(t["params"].notna(), np.sqrt(t["params"].fillna(0)) / 6 + 20, 60)
    ax.scatter(t["cpu_ms_per_ecg_batch64"], t["val_mean_auroc"], s=size, color="#2E5A87", alpha=0.75)
    for _, r in t.iterrows():
        ax.annotate(r["model"].replace(" (team)", "").replace(" (ours)", "*").replace(" (ours, main)", "* (main)"),
                    (r["cpu_ms_per_ecg_batch64"], r["val_mean_auroc"]), fontsize=7, xytext=(4, 3),
                    textcoords="offset points")
    ax.set_xscale("log")
    ax.set_xlabel("CPU time per ECG, batch of 64 (ms, log scale)")
    ax.set_ylabel("Validation mean AUROC (4 labels)")
    ax.set_title("Accuracy vs inference cost (marker area ~ number of weights; * = ours)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)


# ====================================================================== 2. training-set size

def run_learning_curve(data, out_dir, fractions=(0.02, 0.05, 0.1, 0.25, 0.5, 1.0), seeds=(0, 1, 2)):
    """XGBoost on random shares of training patients, plus the waveform runs. Saved to final_learning_curve.csv."""
    import glob

    path = _paths(out_dir, "final_learning_curve.csv")
    if not os.path.exists(path):
        prep, yt = data["prep"], data["labels"]["test"]
        x = {s: prep.transform(data["rows"][s], "all") for s in ("train", "test")}
        rows = []
        for frac in fractions:
            for seed in seeds:
                idx = subsample_patients(data["rows"]["train"], frac, seed)
                (test_probs,) = baselines.fit_predict("xgb", x["train"][idx], data["labels"]["train"][idx],
                                                      [x["test"]], seed=seed)
                auc = per_label_auroc(test_probs, yt)
                rows.append({"model": "measurements_xgb", "share_of_patients": frac, "seed": seed,
                             "n_train_ecgs": len(idx), **dict(zip(LABELS, auc))})
                print(f"  XGBoost, {frac:4.0%} of patients ({len(idx):,} ECGs), seed {seed}: "
                      f"mean AUROC {np.nanmean(auc):.3f}")
        for n, auc in WAVEFORM_PARTIAL:
            rows.append({"model": "waveform_only", "share_of_patients": np.nan, "seed": 0, "n_train_ecgs": n,
                         **dict(zip(LABELS, auc))})
        for p in sorted(glob.glob(os.path.join(out_dir, "waveform_only_seed*.npz"))):
            f = np.load(p)
            auc = per_label_auroc(f["test"], yt)
            rows.append({"model": "waveform_only", "share_of_patients": 1.0,
                         "seed": int(p.split("seed")[-1].split(".")[0]),
                         "n_train_ecgs": int(f["n_train"]), **dict(zip(LABELS, auc))})
        pd.DataFrame(rows).to_csv(path, index=False)
    table = pd.read_csv(path)
    table["mean_auroc"] = table[LABELS].mean(axis=1)
    summary = table.groupby(["model", "n_train_ecgs"])[LABELS + ["mean_auroc"]].mean()
    _show(summary, "Test AUROC by number of training ECGs (mean over seeds; waveform below 72k: one run each)")
    _plot_learning_curve(table, _paths(out_dir, "final_learning_curve.png", "figures"))
    return table


def _plot_learning_curve(table, path):
    from matplotlib.figure import Figure

    fig = Figure(figsize=(13, 3.4))
    axes = fig.subplots(1, len(LABELS), sharey=False)
    styles = {"waveform_only": ("#B83A32", "1D ResNet, ECG only"), "measurements_xgb": ("#2E5A87", "XGBoost, measurements")}
    for ax, lab in zip(axes, LABELS):
        for model, (color, name) in styles.items():
            g = table[table["model"] == model].groupby("n_train_ecgs")[lab]
            m, s = g.mean(), g.std().fillna(0)
            ax.errorbar(m.index, m.values, yerr=s.values, marker="o", ms=4, color=color, label=name, capsize=2)
        ax.set_xscale("log")
        ax.set_title(lab)
        ax.set_xlabel("training ECGs (log scale)")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("test AUROC")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)


# ====================================================================== 3. label noise

def corrupt(y, kind, rate, seed=0):
    """Copy of labels y (0/1/NaN) with label noise. Missing labels stay missing."""
    y = np.array(y, dtype=np.float32, copy=True)
    if kind == "none" or rate == 0:
        return y
    rng = np.random.default_rng(seed)
    known, u = ~np.isnan(y), rng.random(y.shape)
    if kind == "symmetric":
        flip = known & (u < rate)
        y[flip] = 1 - y[flip]
    elif kind == "missed disease":
        flip = known & (y == 1) & (u < rate)
        y[flip] = 0
    else:
        raise ValueError(kind)
    return y


def _noise_rows(model, kind, rate, val_probs, val_y, test_probs, test_y):
    """Test AUROC and screening figures; the threshold comes from the (possibly noisy) validation labels."""
    rep = screening_report(val_probs, val_y, test_probs, test_y, LABELS, TARGET_SENS)
    return [{"model": model, "noise": kind, "rate": rate, "label": lab, "auroc": rep.loc[lab, "auroc"],
             "sensitivity": rep.loc[lab, "sensitivity"], "referred_per_1000": rep.loc[lab, "referred_per_1000"],
             "ppv": rep.loc[lab, "ppv"]} for lab in LABELS]


def _show_noise(table, title):
    t = table.copy()
    t["setting"] = t["noise"] + " " + (100 * t["rate"]).round().astype(int).astype(str) + "%"
    order = list(dict.fromkeys(t["setting"]))
    for model in dict.fromkeys(t["model"]):
        tm = t[t["model"] == model]
        auc = tm.pivot(index="setting", columns="label", values="auroc").reindex(order)[LABELS]
        sens = tm.pivot(index="setting", columns="label", values="sensitivity").reindex(order)[LABELS]
        ref = tm.pivot(index="setting", columns="label", values="referred_per_1000").reindex(order)[LABELS]
        both = pd.concat({"AUROC": auc, "sensitivity on clean test": sens, "referred per 1000": ref}, axis=1)
        _show(both, f"{title}: {model}")


def run_label_noise_xgb(data, out_dir, seed=0):
    """XGBoost retrained with noisy training and validation labels, scored on clean test labels."""
    path = _paths(out_dir, "final_label_noise_xgb.csv")
    if not os.path.exists(path):
        prep = data["prep"]
        x = {s: prep.transform(data["rows"][s], "all") for s in ("train", "val", "test")}
        rows = []
        for i, (kind, rate) in enumerate(NOISE_LEVELS):
            ytr = corrupt(data["labels"]["train"], kind, rate, seed=100 + i)
            yv = corrupt(data["labels"]["val"], kind, rate, seed=200 + i)
            val_probs, test_probs = baselines.fit_predict("xgb", x["train"], ytr, [x["val"], x["test"]], seed=seed)
            rows += _noise_rows("measurements_xgb", kind, rate, val_probs, yv, test_probs, data["labels"]["test"])
            print(f"  XGBoost, {kind} {rate:.0%}: mean test AUROC "
                  f"{np.mean([r['auroc'] for r in rows[-len(LABELS):]]):.3f}")
        pd.DataFrame(rows).to_csv(path, index=False)
    table = pd.read_csv(path)
    _show_noise(table, "Training-label noise (train + val labels corrupted, test labels clean)")
    return table


@torch.no_grad()
def resnet_features(model, ds, batch_size=256, num_workers=2):
    """Pooled 256-dimensional ECG features of a trained ECGResNet (the input of its last layer)."""
    model.eval()
    out = []
    for x, _, _ in DataLoader(ds, batch_size=batch_size, num_workers=num_workers):
        out.append(model.pool(model.blocks(model.stem(x))).squeeze(-1).numpy())
    return np.concatenate(out)


def run_label_noise_probe(data, out_dir, n_train=20000, seed=0, num_workers=2):
    """Frozen waveform_only ResNet (seed 0) with a new logistic-regression head trained on noisy labels.

    The backbone itself learnt from clean labels, so this tests how the decision
    layer reacts to label noise, not full retraining (that needs a GPU).
    """
    from part_a import load_model

    path = _paths(out_dir, "final_label_noise_probe.csv")
    if not os.path.exists(path):
        rows_tr = data["rows"]["train"]
        idx = subsample_patients(rows_tr, min(1.0, n_train / len(rows_tr)), seed)
        train_ds, val_ds, test_ds = make_datasets(data, "none", idx)
        model = load_model(out_dir, "waveform_only", 0, "cpu")
        t = time.time()
        feats = {s: resnet_features(model, ds, num_workers=num_workers)
                 for s, ds in (("train", train_ds), ("val", val_ds), ("test", test_ds))}
        print(f"  features of {sum(len(f) for f in feats.values()):,} ECGs in {(time.time() - t) / 60:.1f} min")
        scaler = StandardScaler().fit(feats["train"])
        z = {s: scaler.transform(f) for s, f in feats.items()}
        rows = []
        for i, (kind, rate) in enumerate(NOISE_LEVELS):
            ytr = corrupt(train_ds.y, kind, rate, seed=100 + i)
            yv = corrupt(val_ds.y, kind, rate, seed=200 + i)
            pv, pt = np.zeros((len(z["val"]), len(LABELS))), np.zeros((len(z["test"]), len(LABELS)))
            for j in range(len(LABELS)):
                keep = ~np.isnan(ytr[:, j])
                lr = LogisticRegression(max_iter=2000).fit(z["train"][keep], ytr[keep, j].astype(int))
                pv[:, j], pt[:, j] = lr.predict_proba(z["val"])[:, 1], lr.predict_proba(z["test"])[:, 1]
            rows += _noise_rows(f"ResNet features + new linear head ({len(idx):,} training ECGs)", kind, rate,
                                pv, yv, pt, test_ds.y)
            print(f"  linear head, {kind} {rate:.0%}: mean test AUROC "
                  f"{np.mean([r['auroc'] for r in rows[-len(LABELS):]]):.3f}")
        pd.DataFrame(rows).to_csv(path, index=False)
    table = pd.read_csv(path)
    _show_noise(table, "Training-label noise on the waveform model's last layer (test labels clean)")
    return table


def run_test_label_noise(data, out_dir, config=MAIN, repeats=20):
    """AUROC of the trained model measured against corrupted test labels (reference-standard noise)."""
    path = _paths(out_dir, "final_label_noise_test_labels.csv")
    if not os.path.exists(path):
        probs = averaged(load_runs(out_dir), config, "test")
        rows = []
        for i, (kind, rate) in enumerate(NOISE_LEVELS):
            aucs = np.array([per_label_auroc(probs, corrupt(data["labels"]["test"], kind, rate, seed=1000 * i + r))
                             for r in range(repeats if rate else 1)])
            rows += [{"noise": kind, "rate": rate, "label": lab, "measured_auroc": aucs[:, j].mean(),
                      "sd": aucs[:, j].std()} for j, lab in enumerate(LABELS)]
        pd.DataFrame(rows).to_csv(path, index=False)
    table = pd.read_csv(path)
    t = table.assign(setting=table["noise"] + " " + (100 * table["rate"]).round().astype(int).astype(str) + "%")
    order = list(dict.fromkeys(t["setting"]))
    _show(t.pivot(index="setting", columns="label", values="measured_auroc").reindex(order)[LABELS],
          f"Measured test AUROC of {config} (seed-averaged) when the test labels themselves are noisy "
          f"(mean of {repeats} draws)")
    return table


# ====================================================================== 4. error analysis

def grade(value):
    """Echo severity text -> number: presumed none -1, none 0, trace 1, mild 2, mild-moderate 2.5,
    moderate 3, moderate-severe 3.5, severe 4. Numbers pass through."""
    if pd.isna(value):
        return np.nan
    s = str(value).strip().lower()
    if "presum" in s:
        return -1.0
    if "sev" in s:
        return 3.5 if "mod" in s else 4.0
    if "mod" in s:
        return 2.5 if "mild" in s else 3.0
    if "mild" in s:
        return 2.0
    if "trace" in s or "trivial" in s:
        return 1.0
    if "none" in s or "normal" in s or s in ("no", "absent"):
        return 0.0
    try:
        return float(s)
    except ValueError:
        return np.nan


def echo_context(rows):
    """Echo values behind each label, from the metadata (used only to analyse errors, never as inputs)."""
    def num(col):
        if col not in rows:
            return pd.Series(np.nan, index=rows.index, dtype=float)
        return pd.to_numeric(rows[col], errors="coerce").astype(float)

    ctx = pd.DataFrame(index=rows.index)
    ef = num("lvef_value")
    ctx["lvef"] = ef * 100 if ef.median() <= 1 else ef
    wall = pd.concat([num("ivs_measurement"), num("lvpw_measurement")], axis=1).max(axis=1)
    ctx["wall_mm"] = wall * 10 if wall.median() < 5 else wall
    ctx["pasp"] = num("pasp_value")
    grades = pd.concat([rows[c].map(grade) for c in VALVES if c in rows], axis=1)
    ctx["valve_max"] = grades.clip(lower=0).max(axis=1)
    ctx["valve_presumed"] = (grades == -1).any(axis=1)
    return ctx


def label_bins(lab, ctx):
    """For one label: (bin of the echo value behind it, mask of borderline negatives, mask of near-cut-off positives)."""
    if lab == "ReducedEF":
        b = pd.cut(ctx["lvef"], [0, 35, 45, 50, 55, 60, 101],
                   labels=["<=35%", "35-45%", "45-50%", "50-55%", "55-60%", ">60%"])
        return "LVEF", b, ctx["lvef"].between(45, 55, inclusive="right"), ctx["lvef"].between(35, 45, inclusive="right")
    if lab == "LVH":
        b = pd.cut(ctx["wall_mm"], [0, 9, 11, 13, 15, 100], right=False,
                   labels=["<9 mm", "9-11 mm", "11-13 mm", "13-15 mm", ">=15 mm"])
        return "max wall thickness", b, (ctx["wall_mm"] >= 11) & (ctx["wall_mm"] < 13), \
            (ctx["wall_mm"] >= 13) & (ctx["wall_mm"] < 15)
    if lab == "ValvularDisease":
        b = pd.cut(ctx["valve_max"], [-0.5, 0.5, 1.5, 2.75, 3.25, 4.5],
                   labels=["none", "trace", "mild / mild-moderate", "moderate", "moderate-severe / severe"])
        return "worst valve grade", b, ctx["valve_max"].between(2, 2.5), ctx["valve_max"].between(3, 3.25)
    b = pd.cut(ctx["pasp"], [0, 35, 45, 55, 500], right=False,
               labels=["PASP <35", "PASP 35-45", "PASP 45-55", "PASP >=55"])
    borderline = (ctx["lvef"].between(45, 55, inclusive="right") | ((ctx["wall_mm"] >= 11) & (ctx["wall_mm"] < 13))
                  | ctx["valve_max"].between(2, 2.5) | ((ctx["pasp"] >= 35) & (ctx["pasp"] < 45)))
    near = ctx["lvef"].between(35, 45, inclusive="right") | ctx["valve_max"].between(3, 3.25) | (
        (ctx["pasp"] >= 45) & (ctx["pasp"] < 55))
    return "PASP", b, borderline, near


def _auc(y, p):
    return roc_auc_score(y, p) if len(np.unique(y)) == 2 else np.nan


def run_error_analysis(data, out_dir, config=MAIN, n_boot=200, n_beats=150):
    """Errors of the main model at the 90%-sensitivity threshold. Saves final_error_*.csv and a beat figure."""
    runs = load_runs(out_dir)
    pv, pt = averaged(runs, config, "val"), averaged(runs, config, "test")
    yv, yt = data["labels"]["val"], data["labels"]["test"]
    rows = data["rows"]["test"].reset_index(drop=True)
    ctx = echo_context(rows)
    thr = [threshold_for_sensitivity(yv[~np.isnan(yv[:, j]), j], pv[~np.isnan(yv[:, j]), j], TARGET_SENS)
           for j in range(len(LABELS))]

    # Which values the severity columns hold (aggregate counts only), to check the grade mapping.
    print("\nValues of the valve severity columns in the test split (count) -> grade used:")
    for c in VALVES:
        if c in rows:
            vc = rows[c].value_counts(dropna=False).head(12)
            print(f"  {c}: " + "; ".join(f"{k} ({v}) -> {grade(k)}" for k, v in vc.items()))
    print(f"  LVEF median {ctx['lvef'].median():.1f}, wall median {ctx['wall_mm'].median():.1f} mm, "
          f"PASP median {ctx['pasp'].median():.1f}")

    sex = sex_code(rows).to_numpy()
    setting = rows.get("location_setting", pd.Series("", index=rows.index)).astype(str).str.lower()
    no_pr = rows["pr_interval"].isna().to_numpy()
    qrs, hr = rows["qrs_duration"].to_numpy(dtype=float), rows["ventricular_rate"].to_numpy(dtype=float)

    profile, bins_out, enrich, fails, groups_all = [], [], [], [], {}
    for j, lab in enumerate(LABELS):
        keep = ~np.isnan(yt[:, j])
        y, p = yt[:, j], pt[:, j]
        flag = p >= thr[j]
        grp = np.full(len(y), "", dtype=object)
        grp[keep & (y == 1) & flag], grp[keep & (y == 1) & ~flag] = "TP", "FN"
        grp[keep & (y == 0) & flag], grp[keep & (y == 0) & ~flag] = "FP", "TN"
        groups_all[lab] = grp
        neg_median = np.median(p[keep & (y == 0)])

        # (a) profile of each outcome group
        for g in ("TP", "FN", "FP", "TN"):
            m = grp == g
            profile.append({"label": lab, "group": g, "n": int(m.sum()), "age_mean": rows["age_at_ecg"][m].mean(),
                            "male_pct": 100 * sex[m].mean(), "outpatient_pct": 100 * (setting[m] == "outpatient").mean(),
                            "inpatient_pct": 100 * (setting[m] == "inpatient").mean(),
                            "emergency_pct": 100 * (setting[m] == "emergency").mean(),
                            "no_pr_interval_pct": 100 * no_pr[m].mean(), "qrs_ms_median": np.nanmedian(qrs[m]),
                            "qrs_ge_120_pct": 100 * np.nanmean(qrs[m] >= 120), "hr_median": np.nanmedian(hr[m]),
                            "score_median": np.median(p[m]),
                            "confident_pct": 100 * (np.mean(p[m] < neg_median) if g == "FN" else np.nan)})

        # (b) model referral rate across the echo value behind the label
        what, b, borderline, near = label_bins(lab, ctx)
        for level in b.cat.categories:
            m = keep & (b == level).to_numpy()
            bins_out.append({"label": lab, "echo_value": what, "bin": level, "n": int(m.sum()),
                             "label_positive_pct": 100 * np.mean(y[m]) if m.any() else np.nan,
                             "referred_pct": 100 * np.mean(flag[m]) if m.any() else np.nan})
        presumed = ctx["valve_presumed"].to_numpy()
        neg = keep & (y == 0)
        enrich.append({
            "label": lab,
            "borderline_share_FP_pct": 100 * borderline[grp == "FP"].mean(),
            "borderline_share_TN_pct": 100 * borderline[grp == "TN"].mean(),
            "near_cutoff_share_FN_pct": 100 * near[grp == "FN"].mean(),
            "near_cutoff_share_TP_pct": 100 * near[grp == "TP"].mean(),
            "referred_pct_borderline_negatives": 100 * flag[neg & borderline.to_numpy()].mean(),
            "referred_pct_clear_negatives": 100 * flag[neg & ~borderline.to_numpy()].mean(),
            "referred_pct_negatives_with_presumed_none_valve": 100 * flag[neg & presumed].mean(),
            "referred_pct_negatives_all_valves_graded": 100 * flag[neg & ~presumed].mean(),
        })

        # (c) failure modes: AUROC with bootstrap interval, sensitivity and referrals per subgroup
        subgroups = {"all": np.ones(len(y), bool), "no PR interval (e.g. AF)": no_pr, "PR interval present": ~no_pr,
                     "QRS >= 120 ms": qrs >= 120, "QRS < 120 ms": qrs < 120, "heart rate > 100": hr > 100,
                     "heart rate < 60": hr < 60}
        if "acquisition_year" in rows:
            yr = pd.to_numeric(rows["acquisition_year"], errors="coerce")
            edges = np.unique(np.nanpercentile(yr, [0, 33.3, 66.7, 100]).round())
            for lo, hi in zip(edges[:-1], edges[1:]):
                last = hi == edges[-1]
                subgroups[f"year {int(lo)}-{int(hi)}"] = ((yr >= lo) & ((yr <= hi) if last else (yr < hi))).to_numpy()
        for name, m in subgroups.items():
            m = m & keep
            if m.sum() < 30 or len(np.unique(y[m])) < 2:
                continue
            auc, lo, hi = bootstrap_ci(y[m], p[m], n_boot=n_boot)
            fails.append({"label": lab, "subgroup": name, "n": int(m.sum()), "prevalence": y[m].mean(),
                          "auroc": auc, "low": lo, "high": hi, "sensitivity": flag[m & (y == 1)].mean(),
                          "referred_pct": 100 * flag[m].mean()})

    res = {"final_error_profile": pd.DataFrame(profile).set_index(["label", "group"]),
           "final_error_by_echo_value": pd.DataFrame(bins_out).set_index(["label", "bin"]),
           "final_error_borderline": pd.DataFrame(enrich).set_index("label"),
           "final_error_failure_modes": pd.DataFrame(fails).set_index(["label", "subgroup"])}
    for name, df in res.items():
        df.to_csv(_paths(out_dir, f"{name}.csv"))
    _show(res["final_error_profile"], "Who is caught and who is missed (90%-sensitivity threshold, test split)", 2)
    _show(res["final_error_by_echo_value"], "Share referred by the model across the echo value behind each label", 1)
    _show(res["final_error_borderline"].T, "Are errors close to the label cut-off?", 1)
    _show(res["final_error_failure_modes"], "Failure modes: AUROC [95% CI], sensitivity, referrals by subgroup")

    try:
        _plot_group_beats(data, groups_all, _paths(out_dir, "final_error_average_beats.png", "figures"), n_beats)
    except Exception as e:  # the figure is a bonus; never lose the tables because of it
        print(f"average-beat figure skipped: {e}")
    return res


def _plot_group_beats(data, groups, path, n_per_group=150, labels=("ReducedEF", "LVH"), leads=("II", "V1", "V5")):
    """Average heartbeat of TP, FN, FP and TN (up to n_per_group ECGs each): groups, never single ECGs."""
    from matplotlib.figure import Figure
    from saliency import beat_aligned

    waves = data["waves"]["test"]
    rng = np.random.default_rng(0)
    colors = {"TP": "#B83A32", "FN": "#E3A33B", "FP": "#2E5A87", "TN": "#7A7A7A"}
    fig = Figure(figsize=(4 * len(leads), 3.2 * len(labels)))
    axes = np.atleast_2d(fig.subplots(len(labels), len(leads)))
    for r, lab in enumerate(labels):
        for g, color in colors.items():
            idx = np.flatnonzero(groups[lab] == g)
            if len(idx) == 0:
                continue
            idx = np.sort(rng.choice(idx, min(n_per_group, len(idx)), replace=False))
            xs = np.stack([np.asarray(waves[i], dtype=np.float32) for i in idx])
            t, beat, _, nb = beat_aligned(xs, np.zeros_like(xs), ref_lead=LEAD_NAMES.index("II"))
            for c, lead in enumerate(leads):
                axes[r, c].plot(t, beat[LEAD_NAMES.index(lead)], color=color, lw=1.4,
                                label=f"{g} ({len(idx)} ECGs, {nb} beats)")
        for c, lead in enumerate(leads):
            axes[r, c].set_title(f"{lab}: lead {lead}")
            axes[r, c].axvline(0, color="grey", lw=0.5, ls="--")
            axes[r, c].set_xlabel("time from R-peak (s)")
        axes[r, 0].legend(fontsize=7)
    fig.suptitle("Average heartbeat by outcome at the 90%-sensitivity threshold (group averages only)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)


# ====================================================================== smoke test

if __name__ == "__main__":
    # Synthetic data only (no patient data): checks that every step runs end to end.
    import tempfile

    import neurokit2 as nk
    from echonext import MEASUREMENTS, TabularPrep

    rng = np.random.default_rng(0)
    base = nk.ecg_simulate(duration=10, sampling_rate=250, heart_rate=70, random_state=0)[:2500]
    sevs = np.array(["none", "presumed none", "trace", "mild", "mild-moderate", "moderate", "severe"], dtype=object)
    data = {"rows": {}, "waves": {}, "labels": {}}
    for split, n in (("train", 900), ("val", 300), ("test", 300)):
        y = (rng.random((n, 4)) < 0.25).astype(np.float32)
        y[rng.random(y.shape) < 0.03] = np.nan
        rows = pd.DataFrame({"patient_key": rng.integers(0, n // 2, n), "age_at_ecg": rng.normal(60, 15, n),
                             "sex": rng.choice(["male", "female"], n),
                             "location_setting": rng.choice(["outpatient", "inpatient", "emergency"], n),
                             "acquisition_year": rng.integers(2008, 2022, n),
                             "lvef_value": rng.normal(55, 10, n), "ivs_measurement": rng.normal(1.1, 0.2, n),
                             "lvpw_measurement": rng.normal(1.0, 0.2, n), "pasp_value": rng.normal(35, 10, n)})
        for c in MEASUREMENTS:
            rows[c] = rng.normal(100, 20, n) + 10 * np.nan_to_num(y[:, 0])
        rows.loc[rng.random(n) < 0.1, "pr_interval"] = np.nan
        for c in VALVES:
            rows[c] = rng.choice(sevs, n)
        data["rows"][split], data["labels"][split] = rows, y
        x = np.tile(base, (n, 12, 1)).astype(np.float32) + 0.05 * rng.standard_normal((n, 12, 2500)).astype(np.float32)
        x[np.nan_to_num(y[:, 1]) == 1, 6] *= 1.5
        data["waves"][split] = x
    data["prep"] = TabularPrep(data["rows"]["train"])

    with tempfile.TemporaryDirectory() as out:
        hist = json.dumps([{"epoch": 1}, {"epoch": 2}])
        for name in ("waveform_only", "waveform_age_sex", "measurements_xgb"):
            for seed in (0, 1):
                fake = lambda s: np.clip(0.5 * np.nan_to_num(data["labels"][s]) + 0.5 * rng.random(data["labels"][s].shape), 0, 1)
                np.savez(os.path.join(out, f"{name}_seed{seed}.npz"), val=fake("val"), test=fake("test"),
                         history=hist, n_train=900)
        torch.save(ECGResNet().state_dict(), os.path.join(out, "waveform_only_seed0.pt"))
        torch.save(ECGResNet(n_tabular=10).state_dict(), os.path.join(out, "waveform_all_seed0.pt"))

        run_efficiency_compute(out, reps_single=2, reps_batch=1)
        finish_efficiency(data, out)
        run_learning_curve(data, out, fractions=(0.5, 1.0), seeds=(0,))
        run_label_noise_xgb(data, out)
        run_test_label_noise(data, out, repeats=2)
        run_label_noise_probe(data, out, n_train=400, num_workers=0)
        run_error_analysis(data, out, n_boot=20, n_beats=20)
        print("\nfiles:", sorted(os.listdir(os.path.join(out, "summary"))), sorted(os.listdir(os.path.join(out, "figures"))))
