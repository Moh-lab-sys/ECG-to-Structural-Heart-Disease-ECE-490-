# Poster script: Mohammad, 3 min 30 s

About 520 words at a relaxed 150 words per minute. Times are targets; the cues in [brackets] say where to point on the poster.

---

## 1. The problem (0:00 – 0:30)
[Point to the title and the "problem" card]

Hi, I'm Mohammad. Structural heart disease is usually confirmed with an echocardiogram, which is costly and not available everywhere. An ECG is nearly free. So our question was: can a ten-second ECG help decide who gets an echo first? Not to diagnose, just to triage. We used 82,543 ECGs from the EchoNext dataset and predicted four things: any structural heart disease, reduced ejection fraction, valve disease, and LVH.

## 2. Jump 1: measurements stall (0:30 – 1:00)
[Point to the grey bars, SVM and XGBoost]

My part is the story in the middle of the poster: three jumps. Jump one. We started with measurements only: age, sex, and the numbers the ECG machine prints out. XGBoost reached 0.764 AUROC for structural heart disease, and SVM 0.742. And when we set it to catch 90 percent of patients, XGBoost was right only 61 percent of the time it flagged someone. So measurements stall around 0.76.

## 3. Jump 2: read the raw waveform (1:00 – 1:30)
[Point to the first two blue bars and the "+0.07"]

Jump two: let a network read the raw waveform. A 1D CNN that filters each lead on its own, then mixes the leads, reached 0.835. A 2D CNN reached 0.826. That is about plus 0.07 AUROC over measurements, the biggest jump in the project. My first 1D CNN under-fit, and giving each lead its own filters fixed it.

## 4. Jump 3: is it the architecture? (1:30 – 2:00)
[Point to the RNN bar, then the dot chart on the right]

Jump three: is it the architecture? I tried an RNN, a convolution plus a bidirectional GRU, and got 0.830. Hayam's ResNet gets 0.844. So three different networks land within about 0.01 to 0.02 of each other. The gain comes from reading the waveform, not from one special model. And the dot chart shows the same jump on all four labels. One negative result: autoencoder pre-training did not help.

## 5. Beyond the baselines (2:00 – 2:50)
[Point to the five tiles, left to right: gold, gold, gold, blue, dashed grey]

Below that is what we tried beyond the baselines, and I want to be clear about what is finished. We built three data-centric ideas: confident learning to flag possible label errors, data augmentation, and a conditional GAN that generates synthetic ECGs. All three are built, but their full runs are not finished, so I'm not showing numbers for them. Fusion is different. Combining the waveform with age and sex gives a small but significant gain: plus 0.005 for structural disease and plus 0.011 for valvular disease, and late fusion with XGBoost matched it. The three-way fusion, waveform plus tabular plus ECG images, is not implemented. It is our clearest next step.

## 6. Results and limitations (2:50 – 3:15)
[Point to the result cards, then "Limitations"]

Hayam's final model reaches 0.844 against 0.820 for the published EchoNext-Mini, and it would avoid 94 to 269 echoes per 1,000 people. But there are limits. A targeted two percent change fools the model, and we only tested on EchoNext, where 42.6 percent of patients already have disease. So each clinic would need to set its own threshold.

## 7. Take-home (3:15 – 3:30)
[Point to the dark band and the QR code]

To sum up: reading the waveform beats measurements by 0.07, different architectures agree, and it works as a filter before an echo. Scan the QR code for the code and report. Thank you, I'm happy to take questions.

---

## If someone asks

- **"Why is jump 1 on a different split?"** My XGBoost and SVM numbers use my own random 60/20/20 split of the table. The waveform models use the official test split. It is footnoted on the poster.
- **"What happened to the GAN, confident learning and augmentation?"** All three are implemented. The full GPU runs did not finish, so we report no numbers rather than guess.
- **"Is the 0.07 fair?"** It compares measurements on my split (0.764) with the waveform CNN on the official test split (0.835). The direction is clear, but the exact gap would be cleaner if the measurements were re-run on the official split.
