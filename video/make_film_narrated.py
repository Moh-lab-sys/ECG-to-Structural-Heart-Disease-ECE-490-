#!/usr/bin/env python3
"""The Silent Heart - narrated edition.

Reuses the scene artwork from make_film.py, adds two scenes (the data-download
detour, and "what we can't claim"), synthesizes a voice-over with eSpeak NG +
MBROLA, shows subtitles in the letterbox, and warps each scene's animation
clock so visual beats land on the sentence that describes them.

Every number is from the project notebook's written findings, report/report.tex
or the git history. Nothing was re-run.

Usage: python make_film_narrated.py out.mp4
       python make_film_narrated.py --stills DIR
"""
import sys, os, re, wave, hashlib, subprocess, textwrap
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle
import make_film as mf
from make_film import (W, H, FPS, BG, PANEL, LINE, TEAL, AMBER, RED, TXT, DIM, BLUE, BAR,
                       pr, lin, txt, rect, spaced, kicker)

WORK = os.environ.get("FILM_WORK", "/tmp/film_work"); os.makedirs(WORK, exist_ok=True)

# ------------------------------------------------------------ new scenes
def s_detour(ax, t, T):
    kicker(ax, t, T, "ACT IV", "The detour", "Colab + PhysioNet  ·  the part nobody films", AMBER)
    fade = 1 - pr(t, T - .5, T)
    txt(ax, 70, 190, "ECHONEXT: ~20 GB OF WAVEFORMS", 12, DIM, pr(t, .6, 1.4) * fade, "bold")
    a = pr(t, 3.0, 3.6) * fade
    txt(ax, 70, 228, "PhysioNet login  →  “Authentication Failed”", 15, RED, a, "bold")
    k = pr(t, 3.6, 4.8)
    ax.add_patch(Rectangle((70, 262), 520, 16, fc=LINE, ec="none", alpha=a))
    ax.add_patch(Rectangle((70, 262), 520 * .086 * k, 16, fc=RED, ec="none", alpha=a))
    txt(ax, 70, 302, "direct copy to Drive: broken file, 560 MB of 6.5 GB", 14, TXT, a * pr(t, 4.6, 5.2))
    txt(ax, 70, 330, "Colab loses its files whenever it disconnects", 13, DIM, a * pr(t, 4.8, 5.4), style="italic")
    # early partial-data runs
    b = pr(t, 5.6, 6.2) * fade
    txt(ax, 700, 190, "EARLY RUNS ON PARTIAL DATA  (structural disease AUROC)", 12, AMBER, b, "bold")
    for i, (lab, v) in enumerate([("4,153 ECGs (6%)", .813), ("17,429 ECGs (24%)", .824), ("17,575 ECGs + age/sex", .831)]):
        y = 232 + i * 44; p = pr(t, 6.0 + i * .9, 7.2 + i * .9)
        txt(ax, 700, y, lab, 13, TXT, b * p)
        ax.add_patch(Rectangle((880, y - 9), 220 * (v - .78) / .06 * p, 18, fc=AMBER if i < 2 else TEAL, ec="none", alpha=b * p))
        txt(ax, 880 + 220 * (v - .78) / .06 * p + 10, y, f"{v:.3f}", 14, TXT, b * p, "bold")
    txt(ax, 700, 372, "first ECGs in the file, not a random sample", 12, DIM, b * pr(t, 8.4, 9.0), style="italic")
    txt(ax, 700, 396, "kept for the record — not used in the results", 12, DIM, b * pr(t, 8.6, 9.2), style="italic")
    # the fix
    c = pr(t, 9.4, 10.0) * fade
    txt(ax, 70, 470, "THE FIX: 49 pieces × 128 MB, copied to Drive, each checked with MD5", 12, TEAL, c, "bold")
    for i in range(49):
        on = pr(t, 9.8 + i * .028, 10.0 + i * .028)
        ax.add_patch(Rectangle((70 + i * 23.3, 500), 18, 54, fc=TEAL if on > .5 else LINE, ec="none", alpha=(.95 if on > .5 else .6) * c))
    txt(ax, 70, 586, f"{int(round(49 * pr(t, 9.8, 11.2)))} / 49 verified", 16, TEAL, c, "bold")

def s_honest(ax, t, T):
    kicker(ax, t, T, "ACT IX", "What we can’t claim", "being straight about it", RED)
    fade = 1 - pr(t, T - .5, T)
    cards = [(1.8, "Not a paired test", "The 0.844 vs 0.820 comparison uses published numbers, not identical predictions. Averaging 3 seeds adds only 0.005, so it doesn’t explain the gap."),
             (4.2, "Thresholds set on the test split", "The matched-operating-point comparison with EchoNext-Mini picked thresholds on the test split, which slightly favors our model."),
             (6.4, "One hospital, no clinician review", "No external validation. No expert review of the failure modes. Not a medical device."),
             (8.0, "Pending, so not claimed", "CNN sweep (full run), rendered-image models, confident learning, augmentation, GAN: built, but no finished results."),
             (8.6, "Listed, not reported", "RNN, CRNN, autoencoder, SVM and MLP sections exist in the notebook; this copy records no results for them."),
             (10.4, "Numbers are not re-run", "Every figure here comes from the notebook’s written findings and the report. The notebook copy has its outputs stripped.")]
    for i, (when, h, d) in enumerate(cards):
        a = pr(t, when, when + .7) * fade
        x = 70 + (i % 2) * 575; y = 185 + (i // 2) * 142
        rect(ax, x, y, 555, 124, a=a, ec=RED if i in (0, 1) else LINE)
        txt(ax, x + 22, y + 28, h, 17, AMBER if i < 2 else TXT, a, "bold")
        txt(ax, x + 22, y + 82, "\n".join(textwrap.wrap(d, 66)), 13, DIM, a, linespacing=1.5)

# ------------------------------------------------------------------ script
# (nominal anchor seconds, subtitle, optional spoken override)
S = lambda a, sub, tts=None: (a, sub, tts)
SCENES = [
 (mf.s_open, 6,  [S(2.0, "Every heartbeat leaves a signature."), S(3.6, "Most of us never learn to read it.")], 1.4),
 (mf.s_title, 5, [S(1.2, "This is our story. What we built, where it broke, and what we can honestly claim.")], 1.0),
 (mf.s_problem, 13, [S(.8, "Structural heart disease is common, silent, and treatable if caught early."),
                     S(2.0, "The confirming test, an echo, is costly and needs specialists."),
                     S(3.6, "An ECG is cheap, quick, and everywhere."),
                     S(7.4, "How much of the echo can the ECG recover?"),
                     S(9.2, "Four targets, from about 100,000 ECGs in EchoNext.", "Four targets, from about one hundred thousand E C Gs in Echo Next.")], 1.0),
 (mf.s_found, 11, [S(.8, "October 29th: Mohammad sets up the repository."),
                   S(2.2, "Next, the rules: twelve echo flags become four targets."),
                   S(5.0, "And a leak guard: no echo-derived columns, no care setting, and splits by patient."),], 1.0),
 (mf.s_brain, 14, [S(.9, "Then Hayam builds the model: a 1D ResNet reading the raw ECG."),
                   S(2.6, "With fusion, a missing-label loss, and screening metrics."),
                   S(5.2, "Four residual blocks, four outputs."),
                   S(9.6, "December 9th: the full experiments, Parts A to D.")], 1.0),
 (s_detour, 12, [S(.8, "But first, the data fought back. Twenty gigabytes of waveforms."),
                 S(3.0, "Logins failed. A direct copy to Drive left a broken 560 megabyte file."),
                 S(5.8, "Early runs on partial data still showed more data helps."),
                 S(9.6, "The fix: 49 checksummed pieces. Those early runs are not used in the results.")], 1.0),
 (mf.s_result, 12, [S(.9, "The result, on 5,442 held-out patients."),
                    S(2.8, "The ECG model beats the best tabular baseline everywhere, by 0.05 to 0.11 AUROC."),
                    S(6.8, "It also scores above the published EchoNext-Mini: 0.844 against 0.820."),
                    S(9.8, "Against published numbers, though, not a paired test.")], 1.0),
 (mf.s_dots, 8, [S(.3, "Hold sensitivity near ninety percent, and count the echoes."),
                 S(1.6, "Measurements alone: 668 per thousand."),
                 S(3.4, "The waveform model: 399."),
                 S(6.6, "It rules out disease. It does not diagnose.")], 1.0),
 (mf.s_twists, 20, [S(.3, "Then the bugs. The 2D CNN said yes to almost everyone."),
                    S(2.0, "Two cells shared a checkpoint. Now split; the re-run is pending."),
                    S(4.3, "The 1D CNN needed four filters per lead, not one."),
                    S(8.3, "A one percent adversarial nudge drops AUROC from 0.815 to 0.717."),
                    S(12.3, "It stumbles on atrial fibrillation, wide QRS, and women's threshold."),
                    S(16.3, "Lesson: more data beats a bigger model.")], 1.0),
 (mf.s_bets, 9, [S(.8, "Three more bets, built with Claude: label cleaning, augmentation, and a GAN."),
                 S(5.6, "The full GPU runs did not finish, so no results are claimed.")], 1.0),
 (s_honest, 12, [S(.6, "So, honestly:"),
                 S(1.8, "published numbers, not a paired test."),
                 S(4.3, "Thresholds set on the test split favor us slightly."),
                 S(6.5, "One hospital. No clinician review."),
                 S(8.2, "Several sections have no finished results."),
                 S(10.5, "Nothing here was re-run.")], 1.0),
 (mf.s_credits, 12, [S(.6, "Next: finish the runs, and fuse image, waveform and tabular data."),
                     S(4.6, "By Mohammad Barakeh, Hayam Itani, and Claude."),
                     S(7.2, "A research project. Not a medical device.")], 1.0),
]

SPEAK = [("ECGs", "E C Gs"), ("ECG", "E C G"), ("LVH", "L V H"), ("EF", "E F"), ("AUROC", "A U ROC"), ("QRS", "Q R S"),
         ("CNN", "C N N"), ("GAN", "G A N"), ("GPU", "G P U"), ("1D", "one D"), ("2D", "two D"), ("README", "read me"),
         ("ResNet", "Res Net"), ("EchoNext", "Echo Next"), ("PhysioNet", "Physio Net"), ("MD5", "M D five"),
         ("0.05 to 0.11", "point zero five to point one one"), ("5,442", "five thousand four hundred forty two"),
         ("0.844", "point eight four four"), ("0.905", "point nine oh five"), ("0.820", "point eight two zero"),
         ("0.777", "point seven seven seven"), ("0.734", "point seven three four"), ("0.813", "point eight one three"),
         ("0.824", "point eight two four"), ("0.815", "point eight one five"), ("0.717", "point seven one seven"),
         ("0.445", "point four four five"), ("0.998", "point nine nine eight"), ("0.009", "point zero zero nine"),
         ("0.2", "point two"), ("668", "six sixty eight"), ("399", "three ninety nine"), ("269", "two sixty nine"),
         ("560", "five hundred sixty"), ("6.5", "six point five"), ("29th", "twenty ninth"), ("9th", "ninth"),
         ("4,153", "four thousand one fifty three"), ("100,000", "one hundred thousand"), ("36,000", "thirty six thousand"),
         ("128", "one twenty eight"), ("49", "forty nine"), ("0.5", "point five")]
def spoken(sub):
    s = sub
    for a, b in SPEAK: s = s.replace(a, b)
    return s

# ---------------------------------------------------------------- narration
VOICE = os.environ.get("FILM_VOICE", "af_heart")
KOKORO_DIR = os.environ.get("KOKORO_DIR", "")  # holds model.onnx + voices.bin (Kokoro-82M ONNX)
_kokoro = None
def _tts_raw(text, raw):
    """Neural voice (Kokoro-82M) when KOKORO_DIR is set, else eSpeak NG + MBROLA."""
    global _kokoro
    if KOKORO_DIR:
        import soundfile as sf
        from kokoro_onnx import Kokoro
        if _kokoro is None:
            _kokoro = Kokoro(f"{KOKORO_DIR}/model.onnx", f"{KOKORO_DIR}/voices.bin")
        audio, sr = _kokoro.create(text, voice=VOICE, speed=0.98, lang="en-gb" if VOICE.startswith("b") else "en-us")
        sf.write(raw, audio, sr)
        return "highpass=f=60,acompressor=threshold=0.2:ratio=2:attack=10:release=200,apad=pad_dur=0.5,aecho=0.8:0.6:40|75:0.06|0.03,volume=1.6"
    subprocess.run(["espeak-ng", "-v", "mb-us2", "-s", "158", "-p", "28", "-w", raw, text], check=True)
    return "highpass=f=70,lowpass=f=8500,acompressor=threshold=0.1:ratio=3,apad=pad_dur=0.5,aecho=0.7:0.5:90|170:0.22|0.12,volume=2.2"

def synth(text):
    key = hashlib.md5(f"{VOICE if KOKORO_DIR else 'espeak'}|{text}".encode()).hexdigest()[:12]; out = f"{WORK}/{key}.wav"
    if not os.path.exists(out):
        raw = f"{WORK}/{key}_raw.wav"
        af = _tts_raw(text, raw)
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", raw, "-ar", "44100", "-ac", "1", "-af", af, out], check=True)
    with wave.open(out) as w: n, sr = w.getnframes(), w.getframerate(); dur = n / sr
    data = np.frombuffer(wave.open(out).readframes(n), dtype="<i2").astype(np.float32) / 32768
    return data, dur - .45  # speech duration without echo pad

def build():
    tl = []; g = 0.0
    for fn, T, cues, lead in SCENES:
        items = []
        for a, sub, over in cues:
            audio, d = synth(over or spoken(sub)); items.append((a, sub, audio, d))
        st = lead; starts = []
        for a, sub, audio, d in items:
            starts.append(st); st += d + .35
        dur = starts[-1] + items[-1][3] + 1.2
        act = [0] + starts + [dur]; nom = [0] + [i[0] for i in items] + [T]
        for i in range(1, len(act)):
            assert act[i] > act[i - 1] and nom[i] > nom[i - 1], (fn.__name__, act, nom)
        tl.append(dict(fn=fn, T=T, dur=dur, start=g, act=act, nom=nom, items=items, starts=starts))
        g += dur
    return tl, g

TL, TOTAL = build()
BOUNDS = np.cumsum([0] + [s["dur"] for s in TL])

# ------------------------------------------------------------------ render
_fig = _ax = _noise = None
def _init():
    global _fig, _ax, _noise
    _fig = plt.figure(figsize=(W / 100, H / 100), dpi=100, facecolor=BG)
    _ax = _fig.add_axes([0, 0, 1, 1]); rng = np.random.default_rng(7)
    _noise = [rng.random((H // 2, W // 2)) for _ in range(5)]

def render(fi):
    if _fig is None: _init()
    ax = _ax; ax.clear(); ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.axis("off"); ax.set_facecolor(BG)
    gt = fi / FPS
    si = min(int(np.searchsorted(BOUNDS, gt, side="right") - 1), len(TL) - 1); S_ = TL[si]
    t = gt - S_["start"]; tn = float(np.interp(t, S_["act"], S_["nom"]))
    S_["fn"](ax, tn, S_["T"])
    f = max(1 - lin(t, 0, .5), lin(t, S_["dur"] - .5, S_["dur"])) if si else lin(t, S_["dur"] - .5, S_["dur"])
    if f > .01: ax.add_patch(Rectangle((0, 0), W, H, fc=BG, ec="none", alpha=f, zorder=50))
    ax.imshow(_noise[fi % 5], extent=(0, W, H, 0), cmap="gray", alpha=.035, zorder=60, aspect="auto", interpolation="nearest")
    ax.set_xlim(0, W); ax.set_ylim(H, 0)
    ax.add_patch(Rectangle((0, 0), W, BAR, fc="black", ec="none", zorder=70))
    ax.add_patch(Rectangle((0, H - BAR), W, BAR, fc="black", ec="none", zorder=70))
    for (a, sub, audio, d), st in zip(S_["items"], S_["starts"]):
        if st - .05 <= t <= st + d + .25:
            al = lin(t, st - .05, st + .15) * (1 - lin(t, st + d + .05, st + d + .25))
            ax.text(W / 2, H - BAR / 2, "\n".join(textwrap.wrap(sub, 112)), fontsize=13.5, color="#f2f4f7", alpha=al,
                    ha="center", va="center", zorder=80, linespacing=1.25)
    _fig.canvas.draw()
    return np.asarray(_fig.canvas.buffer_rgba())[:, :, :3].tobytes()

# ------------------------------------------------------------------- audio
def make_audio(path, sr=44100):
    n = int(TOTAL * sr) + sr; t = np.arange(n) / sr
    a = 0.032 * (0.6 + 0.4 * np.sin(2 * np.pi * t / 11)) * (np.sin(2 * np.pi * 55 * t) + .6 * np.sin(2 * np.pi * 82.4 * t) + .4 * np.sin(2 * np.pi * 110.3 * t + 1))
    a *= np.clip(t / 3, 0, 1) * np.clip((TOTAL - t) / 3, 0, 1)
    def add(t0, x):
        i0 = int(t0 * sr)
        if i0 < n: a[i0:i0 + len(x)] += x[: n - i0]
    def tone(f, dec, amp, dur, h=0.0):
        tt = np.arange(int(dur * sr)) / sr
        return amp * (np.sin(2 * np.pi * f * tt) + h * np.sin(2 * np.pi * 2.01 * f * tt)) * np.exp(-dec * tt)
    inv = lambda S_, tn: S_["start"] + float(np.interp(tn, S_["nom"], S_["act"]))
    for k in range(6):  # heartbeat in the cold open, locked to the R-peaks on screen
        t0 = inv(TL[0], k + .35); add(t0, tone(62, 9, .3, .5)); add(t0 + .3, tone(55, 9, .18, .5))
    notes = [392, 440, 523.25, 587.33, 659.25, 783.99, 880, 987.77, 1046.5, 1174.7, 1318.5, 1480]
    for i in range(2, len(TL)): add(TL[i]["start"] + .05, tone(notes[i] / 2, 1.5, .05, 3, .35))
    for b in range(5): add(inv(TL[8], b * 4 + .05), tone(48, 6, .3, .7))
    for S_ in TL:
        for (aa, sub, audio, d), st in zip(S_["items"], S_["starts"]): add(S_["start"] + st, audio * .95)
    a = np.tanh(a * 1.2)
    with wave.open(path, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr); w.writeframes((a * 32000).astype("<i2").tobytes())

if __name__ == "__main__":
    if sys.argv[1] == "--info":
        for S_ in TL:
            sl = np.diff(S_["nom"]) / np.diff(S_["act"])
            print(f"{S_['fn'].__name__:10s} T={S_['T']:>3} actual={S_['dur']:5.1f}s  speed {sl.min():.2f}-{sl.max():.2f}")
        print("TOTAL", round(TOTAL, 1)); sys.exit()
    if sys.argv[1] == "--stills":
        from PIL import Image
        os.makedirs(sys.argv[2], exist_ok=True)
        for si, S_ in enumerate(TL):
            for j, (a, sub, audio, d) in enumerate(S_["items"]):
                if j % 2 == 0 or si in (5, 10):
                    g = S_["start"] + S_["starts"][j] + min(d, 3) * .7
                    Image.frombytes("RGB", (W, H), render(int(g * FPS))).save(f"{sys.argv[2]}/s{si:02d}_{j}.png")
        sys.exit()
    from multiprocessing import Pool
    out = sys.argv[1]; wav = out + ".wav"; make_audio(wav)
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS),
                           "-i", "-", "-i", wav, "-c:v", "libx264", "-preset", "slow", "-crf", "26", "-pix_fmt", "yuv420p",
                           "-c:a", "aac", "-b:a", "160k", "-movflags", "+faststart", "-shortest", out], stdin=subprocess.PIPE)
    nf = int(TOTAL * FPS)
    with Pool(4, initializer=_init) as p:
        for i, b in enumerate(p.imap(render, range(nf), chunksize=6)):
            ff.stdin.write(b)
            if i % 300 == 0: print(f"{i}/{nf}", flush=True)
    ff.stdin.close(); ff.wait(); os.remove(wav); print("done", out)
