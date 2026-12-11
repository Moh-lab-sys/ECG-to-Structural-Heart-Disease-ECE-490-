# Poster script: Mohammad, 3 min 30 s

About 510 spoken words at a relaxed 150 words per minute. Times are targets; the cues in [brackets] say where to point on poster v5.

---

## 1. The problem (0:00 – 0:25)
[Point to the title and the "problem" card]

Hi, I'm Mohammad. Structural heart disease is confirmed with an echocardiogram, which is costly. An ECG is nearly free. So can a ten-second ECG help decide who gets an echo first? Not to diagnose, just to triage. We used 82,543 ECGs from EchoNext and predicted four things: any structural heart disease, reduced ejection fraction, valve disease, and LVH.

## 2. Training choices: balanced loss and tuned thresholds (0:25 – 1:00)
[Point to the 2×2 grid, then the three bar groups]

Two training choices first. Plain loss against a balanced loss that punishes missed cases more. For any structural disease, where about 43 percent of patients are positive, I kept the threshold at 0.5, and the balanced loss changed almost nothing: 0.835 against 0.832 AUROC. The other three diseases are rarer, and there 0.5 is a bad cutoff. Plain loss caught only 38 percent of valve cases and 46 percent of LVH. So I tuned the threshold on validation data, which lifted recall to 69 and 72 percent. Balanced loss pushed it higher, to 85 and 78 percent, but precision dropped. Balanced loss with a tuned threshold, cell D, hasn't finished running.

## 3. Jump 1: measurements stall (1:00 – 1:25)
[Point to the grey bars]

Now the three jumps. Jump one: measurements only, meaning age, sex and the machine's numbers. XGBoost reached 0.764 AUROC and SVM 0.742. And at 90 percent recall, XGBoost was right only 61 percent of the time. So measurements stall around 0.76.

## 4. Jump 2: read the raw waveform (1:25 – 1:50)
[Point to the first two blue bars and the "+0.07"]

Jump two: let a network read the raw waveform. A 1D CNN with separate filters per lead reached 0.835, a 2D CNN 0.826. That is about plus 0.07 over measurements, the biggest jump in the project.

## 5. Jump 3: is it the architecture? (1:50 – 2:10)
[Point to the RNN bar, then the dot chart]

Jump three: an RNN reached 0.830, and Hayam's ResNet 0.844. Different architectures land within 0.02 of each other, so the gain comes from the waveform, and it holds on all four labels.

## 6. Beyond the baselines (2:10 – 2:55)
[Point to the five tiles, left to right]

Then what we tried beyond the baselines, and I'll be clear about what's finished. Confident learning, data augmentation and a conditional GAN are all built, but their full runs aren't finished, so I'm not showing numbers. Fusion is different: adding age and sex to the waveform gives a small but significant gain, plus 0.005 for structural disease and plus 0.011 for valvular, and late fusion matched it. Three-way fusion, adding ECG images, is not implemented. It's our next step.

## 7. Results and limitations (2:55 – 3:15)
[Point to the result cards, then "Limitations"]

Hayam's final model reaches 0.844 against 0.820 for the published EchoNext-Mini, and would avoid 94 to 269 echoes per 1,000 people. But a two percent targeted change fools it, and we only tested on EchoNext, so each clinic must set its own threshold.

## 8. Take-home (3:15 – 3:30)
[Point to the dark band and the QR code]

To sum up: reading the waveform beats measurements, tuned thresholds matter for rarer diseases, and it works as a filter before an echo. Scan the QR code for the code and report. Thank you, happy to take questions.

---

## If someone asks

- **Where do the training-choices numbers come from?** The 0.835 and 0.832 AUROCs come from the per-lead 1D CNN sweep, and the balanced loss picked a weight of 1.0, so it was nearly identical to plain loss. The recall bars come from a separate 1D CNN run on the official test split: plain loss at 0.5, plain loss with a threshold tuned on validation, and a balanced (false-negative-weighted plus focal) loss at 0.5.
- **How was the threshold tuned?** On the validation set, per label (Youden's J), then applied once to the test set.
- **Does the 2D CNN show the same thing?** Yes, more strongly: valve recall is 8 percent at 0.5 and 69 percent with a tuned threshold.
- **Why is jump 1 on a different split?** My XGBoost and SVM numbers use my own random 60/20/20 split of the table. The waveform models use the official test split. It is footnoted on the poster.
- **Where are the GAN, confident learning and augmentation results?** All three are implemented. The full GPU runs did not finish, so there are no numbers rather than guessed ones.
- **Is the +0.07 fair?** It compares measurements on my split (0.764) with the waveform CNN on the official split (0.835). The direction is clear, but the exact gap would be cleaner with both on one split.
