# ECG to Structural Heart Disease Screening

Structural heart disease is usually confirmed by echocardiography, which is expensive and not available everywhere. An ECG costs almost nothing by comparison. This project asks how much of the echo finding can be recovered from the 12-lead ECG alone, and whether the resulting model is good enough to work as a **low-cost triage step**. It is not meant to replace diagnosis.

**EECE 490/690 term project.** The final report, structured to the course rubric, is at [`report/report.tex`](report/report.tex) (built PDF: [`report/report.pdf`](report/report.pdf)). Executed notebook (with real training/evaluation outputs): [Google Drive link](https://drive.google.com/file/d/1AJKJDuZl8AVprLUUMOLFyVS-IZt-Sqg6/view?usp=sharing). This repository: [github.com/Moh-lab-sys/ECG-to-Structural-Heart-Disease-ECE-490-](https://github.com/Moh-lab-sys/ECG-to-Structural-Heart-Disease-ECE-490-).

## Objectives

- Predict four echo-confirmed targets from the 12-lead ECG:
  - Any structural heart disease
  - Reduced left-ventricular ejection fraction
  - Valvular disease
  - Left-ventricular hypertrophy (LVH)
- Treat the task as **multi-label** and report results for each condition separately.
- Frame the evaluation as **screening**: fix a sensitivity a clinic would accept (e.g. 90%), then report the resulting **positive predictive value (PPV)** and **referral volume**.
- Compare a **waveform model** (deep learning on the raw signal) against a **feature model** built on standard ECG measurements (intervals, axes, amplitudes).

## Dataset

**EchoNext** ([PhysioNet](https://physionet.org/)): about 100,000 12-lead ECGs paired with labels confirmed by echocardiography.

Access requires a PhysioNet credentialed account and acceptance of the data use agreement. Raw data is **not** committed to this repository; place it under `data/` locally.

## Approach

| Component | Waveform model | Measurement model |
|---|---|---|
| Input | Raw 12-lead signal | Standard ECG measurements + age/sex |
| Model | 1D CNN / ResNet | Gradient boosting / logistic regression |
| Output | 4 sigmoid heads (multi-label) | One classifier per label |

**Evaluation (per label):**
- AUROC and AUPRC
- Operating threshold chosen on validation data to hit the target sensitivity
- At that threshold, on the test set: PPV, specificity, and referral volume (the share of patients flagged for echo)
- Calibration
- Patient-level train/val/test splits, so no patient appears in more than one split

## Preprocessing

See [`docs/preprocessing.md`](docs/preprocessing.md) for how the EchoNext flags map to the four targets, how categorical columns are encoded, which echo-derived columns are excluded to prevent label leakage, and how features are scaled and split.

## Setup

```bash
pip install -r requirements.txt
```

## Repository structure

```
data/        # local only, not tracked (EchoNext files)
docs/        # project documentation (preprocessing decisions)
notebooks/   # exploration and analysis (see "Notebooks" below)
src/         # data loading, models, training, evaluation
results/     # metrics tables and figures
report/      # final LaTeX report (report.tex, report.pdf)
```

## Notebooks

There are four notebooks, each with a distinct role:

| Notebook | Role |
|---|---|
| `ECG_to_Structural_Heart_Disease_Screening.ipynb` | The main, **executed** pipeline: tabular baselines, the 1D ResNet waveform model (9 trained models), and the full model-analysis/robustness/efficiency study (Parts A–D). Nearly all numbers in `report/report.tex` come from this notebook's real outputs. |
| `ECG_8cells_runall.ipynb` | A focused 1D/2D CNN architecture sweep (plain vs. balanced loss, fixed vs. tuned threshold), plus a second multimodal representation: each ECG rendered as a clinical-style image (`ecg_plot`) and fed to a CNN and a fine-tuned ResNet-18. |
| `ECG_new_approaches.ipynb` | Three data-centric approaches layered on the CNNs above: confident learning (label-error detection + retraining), ECG-specific data augmentation, and a conditional GAN with soft label probabilities — each closing the loop with a retrain-and-compare step. |
| `ECG_merged.ipynb` | All of the above combined into one notebook, in a single run order, with duplicate data-loading cells removed. Use this one for an end-to-end run. |

Several components of the CNN sweep and the three new approaches are implemented and validated for correctness but have not yet completed a full GPU training run (see `report/README.md` for exactly which numbers are real vs. pending); the report is explicit about this distinction throughout.

## Disclaimer

This is a research project. It is not a medical device and must not be used for clinical decisions.
