# Creative script: Mohammad, 3 min 30 s

Theme: **"Reading the box vs. opening the box."** About 470 spoken words. [Brackets] are pointing cues.

---

## Hook (0:00 – 0:25) · Panel 1
[Look at the audience, then point to panel 1]

Picture a hospital waiting list for heart ultrasounds. One long line, and the sickest patient may be standing at the back. An echo is the gold standard, but it is slow and costly. An ECG takes ten seconds and costs almost nothing. So our question is simple: can those ten seconds tell us who should skip the line? We predict four things: any structural heart disease, weak pumping, valve disease and thick muscle. I'll show you the three jumps we made to get there.

## Jump 1: Reading the box (0:25 – 0:55) · Panel 2
[Point to the heartbeat figure, then 0.764]

First jump: read the label on the box. That means age, sex and the numbers the machine already prints from each beat: the P wave, the QRS complex, the T wave, and the PR, QRS and QT intervals. XGBoost scores 0.764. But ask it to catch 90 percent of sick patients, and only 61 percent of its alarms are real. The label alone stalls around 0.76. Quick honesty note: this one used my own random split.

## Jump 2: Opening the box (0:55 – 2:15) · Panel 3
[Point to 0.835, then the table]

Second jump: open the box. Let a neural network read the raw waveform itself. A 1D CNN reaches 0.835, a 2D CNN 0.826. That is about seven points over the label, our biggest jump.

Now the part I find most interesting: how loud should the alarm be? A balanced loss punishes missed patients harder, so the model shouts more. For structural disease, it changed nothing: 0.832 against 0.835. For the three rarer diseases, we also tuned the threshold on validation data, which is the alarm's sensitivity dial.

[Point to the table]
Look at the 1D CNN: the balanced loss buys recall, 85 percent for valves, but precision drops to 27. Now look at the 2D CNN. [Point to the red row] Balanced loss turns the alarm into a siren. 98 percent recall on valves, but only 17 percent precision, so 88 percent of patients get sent to echo. That defeats the purpose of triage. Lesson: a louder alarm is not a better model. Plain loss with a tuned threshold wins.

## Jump 3: Does the model matter? (2:15 – 2:40) · Panel 4
[Point to 0.830]

Third jump: is it the architecture? We tried a recurrent network, a convolution plus a bidirectional GRU. It scores 0.830, within two points of Hayam's ResNet. Different models, same ceiling. So the signal is in the waveform, not in a clever architecture. Pre-training an autoencoder didn't help either.

## What else we tried (2:40 – 3:10) · Panel 5
[Sweep your hand across the four tiles]

We kept score on the rest. Fusing in age and sex: a small gain. Augmentation: a slight improvement, so it worked. Confident learning, cleaning suspicious labels: no gain. The GAN and the ECG-as-image ResNet-18 are built, but their runs aren't finished, so I show no numbers. Three-way fusion isn't implemented. That's our next step.

## Close and hand-off (3:10 – 3:30)
[Turn toward Hayam's panels]

So: reading the box gets you 0.76, opening the box gets you 0.83, and from there the question is no longer the model but the threshold. Hayam will show how the final ResNet turns that into avoided echoes. Thank you.

---

**Delivery tips:** pause after "who should skip the line"; slow down on "98 percent recall, 17 percent precision"; the box metaphor returns in the close, so keep it.
**Before you present:** the augmentation and confident-learning verdicts come from memory, not saved outputs; have the numbers ready if asked. Say "over-flags", not "overfits", unless you have checked train vs validation curves.
