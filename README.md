# ECG to Structural Heart Disease Screening

Can a routine 12-lead ECG tell us which patients need an echocardiogram?

Structural heart disease (SHD) is confirmed by echocardiography, which is expensive and not available everywhere. An ECG costs almost nothing. This project asks how much of the echo finding can be recovered from the ECG alone, and whether the result is good enough to work as a **low-cost triage step**. It is not meant to replace diagnosis.

**EECE 490/690 term project.** [Final report](report/report.pdf) · [LaTeX source](report/report.tex) · [Project journey](docs/journey.md) · [Executed notebook (Drive)](https://drive.google.com/file/d/1AJKJDuZl8AVprLUUMOLFyVS-IZt-Sqg6/view?usp=sharing)

---

## Results in one table

Test split of [EchoNext](https://physionet.org/) (5,442 ECGs, patient-level split). Metric: AUROC, higher is better.

| Model | Any SHD | Reduced EF | Valvular | LVH | Notes |
|---|---|---|---|---|---|
| Tabular XGBoost (age, sex, ECG measurements) | 0.760 | 0.790 | 0.767 | 0.689 | no waveform |
| EchoNext-Mini (published baseline) | 0.820 | – | – | 0.734 | dataset authors' model |
| 2D CNN, plain loss | 0.826 | 0.891 | 0.801 | 0.767 | pseudo-image of the 12×2500 signal |
| Depthwise 1D CNN, plain loss | 0.835 | 0.894 | 0.810 | 0.767 | one filter bank per lead |
| **1D ResNet + age/sex** (main model) | **0.844** | **0.905** | **0.828** | **0.777** | mean of 3 seeds |

Findings that matter more than the last decimal:

- **The waveform carries the signal.** Every model that reads the raw ECG beats the best tabular model by 0.03–0.12 AUROC on every label.
- **A balanced loss does not improve discrimination.** It shifts the predicted probabilities, so the decision threshold has to be re-tuned (details in the [journey](docs/journey.md#stage-4--the-cnn-sweep-rewritten-around-the-questions-that-mattered-dec-89)).
- **Rare labels need their own threshold.** Reduced EF, valvular disease and LVH are 15–20% positive, so a model's probabilities rarely reach 0.5. Thresholds for these three are tuned on the validation split (Youden's J); any SHD (≈43% positive) uses 0.5.

---

## The journey, in nine jumps

Each row is a decision made because of something the previous step showed. Full story with numbers: [`docs/journey.md`](docs/journey.md).

| # | From → to | Why | What it bought |
|---|---|---|---|
| 1 | Tabular measurements → raw waveform | Tabular models plateaued near 0.76 | +0.03 to +0.12 AUROC per label (CNNs and ResNet vs best tabular) |
| 2 | Random, leaky evaluation → patient-level split, train-only scaling, NaN labels | One patient's ECGs were in both train and test | A trustworthy baseline (less optimistic, not more accurate) |
| 3 | Many model families → CNNs | CNN / RNN / CRNN tie at 0.81–0.82 val AUROC; autoencoder pre-training 0.71 | A family worth tuning |
| 4 | One threshold → one per label | A fixed 0.5 misses most rare-disease cases | Recall 0.74–0.79 on EF, valvular, LVH |
| 5 | Generic 1D CNN → depthwise-separable 1D CNN | Each lead is its own view of the heart | 0.835 AUROC, within 0.009 of the ResNet |
| 6 | Plain → balanced loss | Missed cases cost more than extra referrals | No AUROC gain; threshold moves instead |
| 7 | Pick the loss multiplier at the threshold you report | Selecting at one threshold and reporting at another collapsed the 2D model | Collapse reduced, not removed (accuracy 0.498) |
| 8 | Waveform → rendered ECG image + pretrained ResNet-18 | Different modality, allows ImageNet transfer | *implemented, not yet run* |
| 9 | Hard labels → confident learning, augmentation, conditional GAN | Labels may be noisy | *implemented, not yet completed* |

---

## How this repo follows ML good practice

| Principle | How it is enforced | Where |
|---|---|---|
| **No leakage across splits** | Official patient-level train/val/test split; imputation and scaling fitted on the training split only; echo-derived columns removed from inputs | `src/echonext.py`, `src/baselines.py`, [`docs/preprocessing.md`](docs/preprocessing.md) |
| **Test set touched once** | Early stopping and loss-multiplier selection use validation only; thresholds are chosen on validation and applied unchanged to test | `src/cnn_training.py`, `src/thresholds.py`, `src/metrics.py` |
| **Honest handling of unknown labels** | Missing labels stay NaN and are masked out of the loss instead of being counted as negatives | `src/echonext.make_labels`, `src/cnn_training.masked_bce` |
| **Baselines first** | Age/sex-only and measurement-only models, plus the published EchoNext-Mini, are the yardsticks | `src/baselines.py` |
| **Metrics that fit the task** | AUROC and AUPRC, sensitivity-matched PPV and referral volume, calibration, bootstrap confidence intervals | `src/metrics.py` |
| **Class imbalance handled explicitly** | Class-weighted and focal losses, per-label thresholds | `src/cnn_training.py`, `src/thresholds.py` |
| **Appropriate inductive bias** | Depthwise-separable 1D CNN filters each lead before mixing them | `src/cnn_models.py` |
| **Cross-validated predictions for label cleaning** | Out-of-fold probabilities only, so no row is scored by a model that trained on it | `src/cnn_training.oof_pred_probs`, `src/label_cleaning.py` |
| **Robustness and error analysis** | Noise, missing leads, adversarial perturbation, subgroup and failure-case analysis | `src/robustness.py`, `src/final_analyses.py` |
| **Reproducibility** | Fixed seeds, deterministic cuDNN, cached checkpoints keyed to their configuration, unit tests | `src/cnn_training.set_seed`, `tests/` |

---

## Repository layout

```
README.md            this file
docs/
  journey.md         the project story: what was tried, what changed, why, with numbers
  preprocessing.md   how EchoNext flags become labels, what is excluded, how data is split
src/                 reusable, tested code (no notebooks needed to import it)
  echonext.py          data loading, label mapping, tabular prep, splits
  baselines.py         tabular baselines on the official split
  waveform_model.py    1D ResNet           train.py   training loop, masked weighted loss
  metrics.py           screening metrics, bootstrap, calibration
  cnn_models.py        depthwise 1D CNN and 2D CNN
  cnn_training.py      balanced focal loss, FN-multiplier selection, out-of-fold predictions
  thresholds.py        validation-tuned thresholds and per-label evaluation
  augment.py           ECG augmentation          label_cleaning.py   confident learning
  robustness.py, saliency.py, part_a.py, variants.py, final_analyses.py, experiments.py, eda.py
tests/               pytest checks on synthetic data (shapes, masking, leakage, thresholds)
notebooks/           see below
report/              final LaTeX report (report.tex, report.pdf, figures/)
results/, data/      outputs and local data (not tracked)
```

### Notebooks

| Notebook | Use it for |
|---|---|
| `ECG_merged.ipynb` | **The one to read or run end to end.** Everything in one place, with a stage map at the top and a banner before each stage. |
| `ECG_to_Structural_Heart_Disease_Screening.ipynb` | The executed 1D ResNet pipeline and analyses (the numbers in the report). |
| `ECG_8cells_runall.ipynb` | The CNN sweep (1D/2D × plain/balanced × 0.5/tuned) with saved outputs, plus the `ecg_plot` image models. |
| `ECG_new_approaches.ipynb` | Confident learning, augmentation, conditional GAN, ResNet-18 on rendered ECGs. Resumable; run top to bottom on a GPU. |

The notebooks are self-contained so they run on a fresh Colab without cloning the repo. `src/` holds the tested reference versions of the same building blocks.

---

## Reproducing

**Data.** EchoNext needs a [PhysioNet](https://physionet.org/) credentialed account and acceptance of the data use agreement. Raw data is not committed; put it under `data/` (local) or on Drive (Colab).

**Colab (the notebooks).** GPU runtime, EchoNext on Drive, then run `ECG_merged.ipynb` top to bottom. Heavy cells cache checkpoints on Drive and reload them on re-run.

**Local code and tests.**

```bash
pip install -r requirements.txt
python -m pytest
```

The tests use small synthetic ECGs and run on a CPU in seconds.

---

## Status and known gaps

- Not yet run to completion: the 2D balanced loss with tuned thresholds, the `ecg_plot` image CNN and ResNet-18 fine-tune, and the confident-learning, augmentation and GAN comparisons. The report describes their methods and does not quote numbers for them.
- The first tabular cells in `ECG_merged.ipynb` keep their original, leaky evaluation for the record (flagged in the notebook). The report's tabular baselines come from `src/baselines.py`.
- Single-institution data, no external validation, no clinician evaluation.

## Who did what

- **Hayam Itani** – 1D ResNet waveform model, fusion, screening metrics, robustness, efficiency, error analysis, EchoNext-Mini comparison.
- **Mohammad Barakeh** – project set-up and preprocessing, tabular baselines, first waveform models, CNN sweep (depthwise 1D, 2D, loss and threshold study), rendered-image models, data-centric approaches, repository and report integration.

## Disclaimer

This is a research project. It is not a medical device and must not be used for clinical decisions.
