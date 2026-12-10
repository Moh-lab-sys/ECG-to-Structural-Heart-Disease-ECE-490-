# Project journey: what was tried, what changed, and why

This is the order the work was done in, with the **jump** between each step: what was
observed, what was changed because of it, and what it bought. All numbers are on the
official EchoNext **test split** (5,442 ECGs) unless the row says "val". A dash means the
step is implemented but has no finished run yet; nothing here is estimated.

Labels, in every table: **SHD** = any structural heart disease, **EF** = reduced ejection
fraction, **VD** = valvular disease, **LVH** = left-ventricular hypertrophy.

## The jumps at a glance

| # | Jump | What changed | Result | Why it was made |
|---|---|---|---|---|
| 1 | Tabular → raw waveform | Stop using the machine's measurements; learn from the 12×2500 signal | AUROC +0.04 to +0.11 per label over the best leak-free tabular model (XGBoost 0.760 / 0.790 / 0.767 / 0.689 → RNN 0.830 / 0.895 / 0.808 / 0.762) | The tabular models plateaued near 0.76 and a leaky split (see stage 1) made even that number unreliable |
| 2 | Fix the evaluation itself | Official patient-level split, train-only imputation/scaling, unknown labels as NaN and masked in the loss | Removes optimism rather than adding accuracy: random ECG-level split and whole-data scaling leaked test information | A patient with several ECGs can land in both train and test; "unknown" had been turned into "negative" |
| 3 | Many families → CNNs | 1D CNN, 2D CNN, RNN, CRNN, autoencoder compared on validation | CNN/RNN/CRNN all 0.81–0.82 val mean AUROC; the autoencoder-pretrained model 0.71 | Pick the family worth tuning; the unsupervised pre-training did not help |
| 4 | One threshold → right threshold per label | Fixed 0.5 for SHD (≈43% positive), validation-tuned Youden threshold for EF/VD/LVH (≈15–20% positive) | Tuned thresholds land at 0.15–0.24, near each label's prevalence; recall 0.74–0.79 | A model on a rare class rarely outputs >0.5, so 0.5 misses most cases |
| 5 | Generic 1D CNN → depthwise-separable 1D | Each lead gets its own filters before any cross-lead mixing; filters per lead raised from 1 to 4 | 0.835 SHD AUROC, 0.009 below the dedicated ResNet; 1 filter per lead under-fit | Each lead is a different view of the same heart, so filter per lead first, mix after |
| 6 | Plain loss → balanced loss | Class-weighted focal loss, multiplier chosen on validation | **AUROC does not improve** (−0.003 to +0.004); it only moves the operating point (see below) | Missed cases cost more than extra echo referrals |
| 7 | Pick the multiplier at the threshold you report | Select FN multiplier by validation F1 *at 0.5* (was: at a tuned threshold, then reported at 0.5) | The 2D model's collapse got less extreme but is not gone: accuracy 0.498, recall 0.979 | Selection and reporting must use the same decision rule |
| 8 | Waveform → rendered ECG image | `ecg_plot` image, small CNN and pretrained ResNet-18 | — (implemented, not run) | A different modality of the same signal; allows ImageNet transfer |
| 9 | Hard labels → data-centric | Confident learning, augmentation, conditional GAN, each with retrain-and-compare | — (implemented, out-of-fold step made resumable, not completed) | If the labels are noisy, cleaning them may help more than a bigger model |

## Stage by stage

### Stage 0 — Set-up and preprocessing decisions (Oct 29–30)
Repository, requirements, and [`preprocessing.md`](preprocessing.md): the 12 echo flags are mapped to four labels,
echo-derived columns are excluded to prevent label leakage, and the plan is a patient-level split.

### Stage 1 — Tabular models (notebook: *Tabular Data Model*)
MLP, XGBoost and SVM on age, sex and the machine's measurements, with the threshold set so recall is
about 90%. Test AUROC (SHD / EF / VD / LVH): XGBoost 0.764 / 0.774 / 0.760 / 0.715, SVM on a 15k
subsample 0.742 / 0.711 / 0.666 / 0.629.

What was wrong, and how it was fixed in the rest of the project:

| Issue in the first notebook | Why it is a problem | Fix (where) |
|---|---|---|
| Median/mean fill and `StandardScaler` fitted on all rows before splitting | Test statistics leak into training | Fit on the training split only (`src/echonext.TabularPrep`, `src/baselines.py`) |
| Random 60/20/20 split of ECGs; official `split` and `patient_key` dropped | One patient's ECGs end up in both train and test | Official patient-level split |
| Missing labels filled with the mean/mode | "Unknown" silently becomes "negative" | Keep NaN, mask them out of the loss (`src/echonext.make_labels`, `src/cnn_training.masked_bce`) |
| SVM trained on the first 15,000 rows (it is slow on the full data) | Not a random sample, so it understates the SVM | Not used in the report |

The stage-1 cells are kept in the notebook as run, with a warning, because they are the starting
point of the journey.

### Stage 2 — First waveform models (notebook: *Trying other models*)
1D CNN, 2D CNN, RNN, CRNN and an autoencoder-pretrained model on the raw 12×2500 signal, each
evaluated three ways: threshold tuned on validation, default 0.5, and FN-weighted focal loss.
The RNN reaches test AUROC 0.830 / 0.895 / 0.808 / 0.762. That is the first big jump: +0.04 to
+0.11 over the best leak-free tabular model. The autoencoder-pretrained model (val 0.707) is clearly
behind, so unsupervised pre-training was dropped.

### Stage 3 — The group's main model (Hayam; notebook: *Waveform model (1D ResNet)* onward)
A 1D ResNet with optional age/sex fusion, three seeds, then robustness, efficiency, error analysis and
a comparison with the published EchoNext-Mini. Test AUROC 0.844 / 0.905 / 0.828 / 0.777. This is the
reference every later model is compared with.

### Stage 4 — The CNN sweep, rewritten around the questions that mattered (Dec 8–9)
Each architecture is run in four cells: **A** plain loss at 0.5 (SHD), **B** balanced loss at 0.5 (SHD),
**C** plain loss with tuned thresholds (EF/VD/LVH), **D** balanced loss with tuned thresholds. Along the way:

1. Cells C and D were added once it was clear that 0.5 is the wrong cut for rare labels (jump 4).
2. The depthwise 1D CNN under-fit with one filter per lead; raising it to four made it competitive (jump 5).
3. The 2D balanced model collapsed to "everything positive" because its multiplier was chosen at a tuned
   threshold but reported at 0.5. Selection was changed to use the reported threshold (jump 7).
4. The notebook was trimmed to just this sweep, then the image and data-centric work was added back
   as separate sections, and finally everything was merged into `ECG_merged.ipynb`.

Test results of the completed cells:

| Model | Label | Threshold | AUROC | Accuracy | Recall | Precision |
|---|---|---|---|---|---|---|
| 1D, plain | SHD | 0.50 | 0.835 | 0.761 | 0.674 | 0.741 |
| 1D, balanced | SHD | 0.50 | 0.832 | 0.760 | 0.658 | 0.748 |
| 2D, plain | SHD | 0.50 | 0.826 | 0.751 | 0.720 | 0.702 |
| 2D, balanced | SHD | 0.50 | 0.823 | 0.498 | 0.979 | 0.458 |
| 1D, plain | EF | 0.236 | 0.894 | 0.838 | 0.783 | 0.528 |
| 1D, plain | VD | 0.172 | 0.810 | 0.730 | 0.756 | 0.334 |
| 1D, plain | LVH | 0.153 | 0.767 | 0.669 | 0.748 | 0.341 |
| 1D, balanced | EF | 0.546 | 0.890 | 0.834 | 0.768 | 0.520 |
| 1D, balanced | VD | 0.570 | 0.807 | 0.702 | 0.785 | 0.314 |
| 1D, balanced | LVH | 0.578 | 0.769 | 0.659 | 0.762 | 0.335 |
| 2D, plain | EF | 0.439 | 0.891 | 0.828 | 0.792 | 0.509 |
| 2D, plain | VD | 0.191 | 0.801 | 0.751 | 0.710 | 0.350 |
| 2D, plain | LVH | 0.147 | 0.767 | 0.679 | 0.744 | 0.348 |

**Reading the plain → balanced jump.** The balanced loss weights positives by
`FN_MULT × n_neg / n_pos` and multiplies each term by a focal factor `(1 − p_t)²`. For the 1D CNN it
changes almost nothing (AUROC 0.835 → 0.832; missed cases 756 → 793). For the 2D CNN the ranking is
unchanged (AUROC 0.826 → 0.823) but the probabilities are shifted upward so much that 0.5 flags 91% of
patients (missed cases 648 → 49, false alarms 709 → 2,683). For the three rarer labels the balanced
loss moves the tuned threshold from 0.15–0.24 to 0.55–0.58 and lands on nearly the same operating point.
Conclusion: the balanced loss does not improve discrimination, it relocates the threshold, so with it the
threshold must always be re-tuned.

### Stage 5 — Rendered images and data-centric approaches (implemented, not yet run to completion)
- `ecg_plot` image → small CNN, then pretrained ResNet-18 (`ECG_8cells_runall.ipynb`, `ECG_merged.ipynb`).
- Confident learning, augmentation and a conditional GAN (`ECG_new_approaches.ipynb`). The first
  attempt at the out-of-fold step never finished (it was stopped during the 2D model's first fold), so it was
  rewritten to be faster (mixed precision, background data workers) and resumable (each finished fold is cached
  on Drive). The reference implementations of the augmentation, label-cleaning and training helpers are in
  `src/` with tests.

## What is still open

1. Re-run the 2D balanced loss with tuned thresholds (cell D of the 2D CNN section).
2. Run the `ecg_plot` image CNN and the ResNet-18 fine-tune.
3. Run `ECG_new_approaches.ipynb` top to bottom on a GPU and report the retrain-and-compare tables.
4. Replace the stage-1 tabular cells with a call to `src/baselines.py` once convenient; the numbers in the
   report already come from that leak-free version.
