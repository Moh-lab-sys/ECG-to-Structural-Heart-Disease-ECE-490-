# Poster script: Mohammad, 3 min 30 s (poster v6)

About 500 spoken words at a relaxed 150 words per minute. Panel numbers match the poster. Cues in [brackets] say where to point.

---

## Panel 1: The question and the data (0:00 – 0:25)
[Point to the title, then panel 1]

Hi, I'm Mohammad. Structural heart disease is confirmed with an echocardiogram, which is costly. An ECG is nearly free. So can a ten-second ECG help decide who gets an echo first? Not to diagnose, just to triage. We predict four things: any structural heart disease, reduced ejection fraction, valve disease, and LVH. My part is the three jumps that got us to the final model.

## Panel 2: Jump 1, measurements alone (0:25 – 0:55)
[Point to the heartbeat figure, then 0.764]

Jump one: measurements only, meaning age, sex and the numbers the ECG machine prints from each beat: the PR, QRS and QT intervals. XGBoost reaches 0.764 AUROC for structural disease, SVM 0.742. And when set to catch 90 percent of patients, XGBoost is right only 61 percent of the time. Measurements stall around 0.76. This one used my own random split, which is noted on the panel.

## Panel 3: Jump 2, CNNs read the raw waveform (0:55 – 2:15)
[Point to the three numbers, then the table, then the red row]

Jump two: let a network read the raw waveform. A 1D CNN reaches 0.835 and a 2D CNN 0.826, about plus 0.07 over measurements, the biggest jump.

Here I compared a plain loss with a balanced loss that punishes missed cases more, for both CNNs. For structural disease, which is common, I kept the threshold at 0.5, and balanced loss changed nothing: 0.832 against 0.835.

The other three diseases are rarer, so for them the threshold is tuned on validation data. The table shows recall and precision. Look at the 1D CNN: with a tuned threshold, valve recall is 69 percent. The balanced loss raises recall further, to 85, but precision falls to 27.

Now the 2D CNN. With a tuned threshold it behaves like the 1D CNN. With the balanced loss, it breaks. Valvular recall is 98 percent, but precision is 17 percent. It sends 88 percent of patients to echo. The balanced loss over-flags in the 2D CNN, so the plain loss with a tuned threshold is the better choice there.

## Panel 4: Jump 3, other architectures (2:15 – 2:40)
[Point to 0.830]

Jump three: is it the architecture? An RNN, a convolution plus a bidirectional GRU, reaches 0.830. Hayam's ResNet gets 0.844. Different architectures land within 0.02 of each other, so the gain comes from the waveform. Autoencoder pre-training didn't help.

## Panel 5: Beyond the baselines (2:40 – 3:10)
[Point left to right across the four tiles]

Beyond the baselines, we tried four more ideas. Fusing the waveform with age and sex gave a small gain: plus 0.005 for structural disease, plus 0.011 for valvular. Data augmentation gave a slight improvement, so that one worked. Confident learning, where we drop labels that look wrong, gave no improvement. The last tile is built but still pending: a conditional GAN, and ECG images rendered with the ecg_plot library into a fine-tuned pretrained ResNet-18. I show no results for those. Three-way fusion with images is not implemented. It's our next step.

## Hand-off (3:10 – 3:30)
[Point to panels 6 to 8]

Hayam will take it from here: the final ResNet reaches 0.844 against 0.820 for the published model, and avoids 94 to 269 echoes per 1,000 people. Thank you, happy to take questions.

---

## If someone asks

- **Where do the table numbers come from?** The recall and precision figures come from one set of runs of a 4-block 1D CNN and a 2D CNN on the official test split of 5,442 patients. Plain loss uses a threshold tuned on validation data (Youden's J). Balanced loss means a false-negative-weighted focal loss, evaluated at 0.5.
- **Is balanced loss with a tuned threshold in the table?** No. That combination is still pending, so the balanced rows are at 0.5 and labelled that way. The 0.835 and 0.826 AUROCs and the 0.832 SHD result come from a separate per-lead CNN sweep, where the balanced loss picked a weight of 1.0.
- **Is it really overfitting?** The numbers show over-flagging, not overfitting. The 2D balanced model predicts positive for 88 percent of valvular and 68 percent of LVH test patients, and precision collapses. I have not plotted train against validation curves, so say "over-flags" unless you have checked them.
- **Why is jump 1 on a different split?** XGBoost and SVM use my own random 60/20/20 split of the table. The waveform models use the official test split.
- **Is the +0.07 fair?** It compares measurements on my split (0.764) with the waveform CNN on the official split (0.835). The direction is clear, but the exact gap would be cleaner with both on one split.
- **Augmentation and confident learning verdicts:** the poster says augmentation gave a slight improvement and confident learning none. These come from your recollection of the runs; the repo notebooks have no saved outputs and the report still lists them as pending. Check the numbers before presenting, and have them ready if asked.
