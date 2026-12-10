#!/usr/bin/env python3
"""Renders "The Silent Heart" - an animated, movie-style recap of the project.

Every number on screen comes from report/report.tex or the git history.
Usage:  python make_film.py out.mp4            (full render)
        python make_film.py --stills DIR       (one still per scene, for review)
"""
import sys, glob, subprocess, wave, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import Rectangle, FancyBboxPatch, Circle, Polygon, Wedge

for f in glob.glob("/usr/share/fonts/opentype/inter/Inter-*.otf"):
    fm.fontManager.addfont(f)
plt.rcParams["font.family"] = "Inter"

W, H, FPS = 1280, 720, 24
BG, PANEL, LINE = "#07090d", "#10151d", "#1d2733"
TEAL, AMBER, RED, TXT, DIM, BLUE = "#3ee0c2", "#ffb454", "#ff5a6a", "#e8edf2", "#7d8a99", "#6aa7ff"
BAR = 54  # letterbox height

# ----------------------------------------------------------------- helpers
def sm(x):
    x = np.clip(x, 0, 1); return x * x * (3 - 2 * x)
def pr(t, a, b): return float(sm((t - a) / (b - a)))
def lin(t, a, b): return float(np.clip((t - a) / (b - a), 0, 1))

def txt(ax, x, y, s, size=20, color=TXT, a=1.0, w="normal", ha="left", va="center", style="normal", **kw):
    if a <= 0.01 or not s: return
    ax.text(x, y, s, fontsize=size * 0.75, color=color, alpha=min(a, 1), fontweight=w,
            ha=ha, va=va, fontstyle=style, **kw)

def spaced(s, n): return (" " * n).join(s)

def rect(ax, x, y, w, h, fc=PANEL, ec=LINE, a=1.0, lw=1.2, r=10, z=2):
    if a <= 0.01: return
    p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec,
                       lw=lw, alpha=min(a, 1), zorder=z)
    ax.add_patch(p)

def ecg_y(ph):
    ph = np.asarray(ph) % 1.0
    g = lambda c, w: np.exp(-((ph - c) ** 2) / (2 * w * w))
    return 0.13 * g(.15, .025) - 0.12 * g(.31, .008) + 1.0 * g(.34, .010) - 0.25 * g(.37, .010) + 0.30 * g(.60, .045)

def draw_ecg(ax, x0, x1, yc, amp, period, head, color=TEAL, a=1.0, lw=2.4, dot=True):
    xe = min(head, x1)
    if xe <= x0 + 2: return
    xs = np.arange(x0, xe, 1.5)
    ys = yc - amp * ecg_y((xs - x0) / period)
    for k, al in ((7, .07), (3.5, .16)):
        ax.plot(xs, ys, color=color, lw=k, alpha=al * a, solid_capstyle="round", zorder=4)
    ax.plot(xs, ys, color=color, lw=lw, alpha=a, solid_capstyle="round", zorder=5)
    if dot and head < x1:
        ax.add_patch(Circle((xs[-1], ys[-1]), 4.5, fc="white", ec="none", alpha=a, zorder=6))

def kicker(ax, t, T, act, title, who=None, color=TEAL):
    a = pr(t, .2, .9) * (1 - pr(t, T - .5, T))
    txt(ax, 70, 92, spaced(act, 2), 14, color, a, "bold")
    txt(ax, 70, 126, title, 34, TXT, a, "bold")
    if who: txt(ax, W - 70, 100, who, 15, DIM, a, ha="right")
    ax.plot([70, 70 + 70 * pr(t, .3, 1.1)], [150, 150], color=color, lw=2.5, alpha=a)

# ------------------------------------------------------------------ scenes
def s_open(ax, t, T):
    head = 90 + 190 * t
    draw_ecg(ax, 90, 1190, 360, 95, 190, head)
    txt(ax, W / 2, 200, "Every heartbeat leaves a signature.", 34, TXT, pr(t, 2.2, 3.2) * (1 - pr(t, 5.0, 5.8)), "light", "center")
    txt(ax, W / 2, 520, "Most of us never learn to read it.", 24, DIM, pr(t, 3.6, 4.6) * (1 - pr(t, 5.0, 5.8)), "light", "center", style="italic")

def s_title(ax, t, T):
    a = pr(t, .2, 1.6) * (1 - pr(t, T - .5, T))
    txt(ax, W / 2, 300, spaced("THE SILENT HEART", int(3 - 2 * pr(t, 0, 3))), 66, TXT, a, "bold", "center")
    txt(ax, W / 2, 380, "from a 10-second ECG to structural heart disease", 22, TEAL, pr(t, 1.2, 2.2) * (1 - pr(t, T - .5, T)), "light", "center")
    txt(ax, W / 2, 440, "EECE 490  ·  a term-project story", 15, DIM, pr(t, 1.8, 2.8) * (1 - pr(t, T - .5, T)), ha="center")
    draw_ecg(ax, 0, W, 560, 40, 220, 1.4 * W * pr(t, .3, 3.6), a=.55 * (1 - pr(t, T - .6, T)), lw=1.8, dot=False)

def s_problem(ax, t, T):
    kicker(ax, t, T if t < 7 else 7, "ACT I", "The problem") if t < 7 else None
    a1 = pr(t, .6, 1.4) * (1 - pr(t, 6.4, 7.0))
    # echo panel
    rect(ax, 70, 190, 540, 340, a=a1)
    txt(ax, 100, 225, "ECHOCARDIOGRAM", 13, AMBER, a1, "bold")
    ax.add_patch(Wedge((340, 300), 80, 220, 320, fc=AMBER, ec="none", alpha=.12 * a1, zorder=3))
    ax.add_patch(Wedge((340, 300), 80, 220, 320, fc="none", ec=AMBER, lw=1.5, alpha=.6 * a1, zorder=3))
    for i, tag in enumerate(["$$$  costly", "needs a sonographer", "needs a cardiologist", "often after symptoms appear"]):
        txt(ax, 100, 385 + i * 34, tag, 18, TXT, pr(t, 1.6 + i * .5, 2.2 + i * .5) * (1 - pr(t, 6.4, 7.0)))
    # ecg panel
    rect(ax, 670, 190, 540, 340, a=a1)
    txt(ax, 700, 225, "12-LEAD ECG", 13, TEAL, a1, "bold")
    draw_ecg(ax, 700, 1180, 310, 45, 150, 700 + 480 * lin(t, 1.2, 4.0), a=a1)
    for i, tag in enumerate(["almost free", "in nearly every clinic", "takes 10 seconds", "carries patterns eyes can’t see"]):
        txt(ax, 700, 385 + i * 34, tag, 18, TXT, pr(t, 3.0 + i * .5, 3.6 + i * .5) * (1 - pr(t, 6.4, 7.0)))
    # the question
    q = pr(t, 7.4, 8.6)
    txt(ax, W / 2, 170, "How much of the echo can the ECG recover?", 36, TXT, q, "bold", "center")
    txt(ax, W / 2, 222, "As a low-cost triage step — not a replacement for diagnosis.", 18, DIM, pr(t, 8.4, 9.2), ha="center", style="italic")
    for i, n in enumerate(["Structural disease", "Reduced EF", "Valvular disease", "LVH"]):
        c = [TEAL, BLUE, AMBER, RED][i]
        x = 130 + i * 285
        rect(ax, x, 300, 250, 86, fc=PANEL, ec=c, a=pr(t, 9.0 + i * .35, 9.7 + i * .35), lw=1.6)
        txt(ax, x + 125, 343, n, 18, c, pr(t, 9.2 + i * .35, 9.9 + i * .35), "bold", "center")
    d = pr(t, 10.6, 11.6)
    txt(ax, W / 2, 470, "EchoNext  ·  ~100,000 ECGs  ·  ~36,000 patients  ·  Columbia University Irving Medical Center",
        16, DIM, d * (1 - pr(t, T - .5, T)), ha="center")

FLAGS = [("shd ≥ moderate", 0), ("RV systolic dysfunction", 0), ("PASP ≥ 45", 0), ("pericardial effusion", 0), ("TR max ≥ 32", 0),
         ("LVEF ≤ 45", 1),
         ("aortic stenosis", 2), ("aortic regurg.", 2), ("mitral regurg.", 2), ("tricuspid regurg.", 2), ("pulmonary regurg.", 2),
         ("LV wall ≥ 13 mm", 3)]
TGT = [("StructuralDisease", TEAL), ("ReducedEF", BLUE), ("ValvularDisease", AMBER), ("LVH", RED)]

def s_found(ax, t, T):
    kicker(ax, t, T, "ACT II", "The foundation", "Mohammad  ·  Oct 29–30")
    for i, (d, s) in enumerate([("OCT 29", "Initial structure, README, requirements"), ("OCT 30", "Preprocessing: label map, encoding, leakage guard")]):
        a = pr(t, 1.0 + i * .8, 1.8 + i * .8) * (1 - pr(t, T - .5, T))
        x = 70 + i * 560
        rect(ax, x, 172, 520, 54, a=a)
        txt(ax, x + 18, 199, d, 12, AMBER, a, "bold"); txt(ax, x + 88, 199, s, 16, TXT, a)
    y0 = 262; dy = 30
    fade = 1 - pr(t, T - .5, T)
    for i, (n, g) in enumerate(FLAGS):
        a = pr(t, 2.6 + i * .08, 3.1 + i * .08) * fade
        y = y0 + i * dy
        txt(ax, 340, y, n, 14, DIM, a, ha="right")
        c = TGT[g][1]
        ax.add_patch(Circle((362, y), 5, fc=c, ec="none", alpha=a, zorder=4))
        idx = [k for k, f in enumerate(FLAGS) if f[1] == g]
        ty = y0 + np.mean(idx) * dy
        pa = pr(t, 4.2 + i * .1, 5.4 + i * .1)
        if pa > 0:
            xs = np.linspace(362, 640, 40); u = (xs - 362) / 278
            ys = y + (ty - y) * (3 * u ** 2 - 2 * u ** 3)
            ax.plot(xs, ys, color=c, lw=1.3, alpha=.28 * pa * fade, zorder=2)
            k = (t * .55 + i * .13) % 1
            if pa > .9:
                j = int(k * 39)
                ax.add_patch(Circle((xs[j], ys[j]), 3.2, fc=c, ec="none", alpha=.95 * fade, zorder=5))
    for g, (n, c) in enumerate(TGT):
        idx = [k for k, f in enumerate(FLAGS) if f[1] == g]
        ty = y0 + np.mean(idx) * dy
        a = pr(t, 5.2 + g * .25, 5.9 + g * .25) * fade
        rect(ax, 640, ty - 20, 210, 40, fc=PANEL, ec=c, a=a, lw=1.6)
        txt(ax, 745, ty, n, 15, c, a, "bold", "center")
    # leakage guard
    ax.plot([900, 900], [250, 620 - 30], color=LINE, lw=1, alpha=pr(t, 6.6, 7.2) * fade)
    txt(ax, 930, 270, "THE LEAK GUARD", 12, RED, pr(t, 6.8, 7.4) * fade, "bold")
    for i, (a_, b_) in enumerate([("×  echo-derived columns", "the source of the labels"),
                                  ("×  care setting", "inpatient ≠ a clue to hide behind"),
                                  ("×  patient overlap", "splits are patient-level")]):
        aa = pr(t, 7.2 + i * .7, 7.9 + i * .7) * fade
        txt(ax, 930, 320 + i * 78, a_, 17, TXT, aa, "bold"); txt(ax, 930, 346 + i * 78, b_, 13, DIM, aa)
    txt(ax, 70, 640 - 28, "12 echo flags  →  4 targets", 15, DIM, pr(t, 3.0, 3.8) * fade)

def s_brain(ax, t, T):
    kicker(ax, t, T, "ACT III", "The brain", "Hayam  ·  Nov 1–2, then Dec 9")
    fade = 1 - pr(t, T - .5, T)
    chips = [("NOV 1", "1D ResNet for multi-label ECG"), ("NOV 1", "Age + sex fusion (optional)"),
             ("NOV 1", "Masked, class-weighted loss + early stopping"),
             ("NOV 2", "Screening metrics: sensitivity → PPV → referrals"), ("NOV 2", "EchoNext loader: splits, labels, lead order")]
    for i, (d, s) in enumerate(chips):
        a = pr(t, .9 + i * .55, 1.6 + i * .55) * fade
        y = 176 + i * 34
        txt(ax, 70, y, d, 11, AMBER, a, "bold"); txt(ax, 140, y, s, 15, TXT, a)
    # network
    ny = 430
    stages = [("12×2500\nECG", 70, 78, DIM), ("stem\nk15 s2", 168, 70, TEAL), ("32", 258, 52, TEAL), ("64", 330, 52, TEAL), ("128", 402, 52, TEAL), ("256", 474, 52, TEAL),
              ("pool", 560, 56, BLUE), ("linear", 646, 62, BLUE)]
    na = pr(t, 4.4, 5.4) * fade
    for i, (n, x, w, c) in enumerate(stages):
        a = pr(t, 4.4 + i * .25, 5.0 + i * .25) * fade
        rect(ax, x, ny - 40, w, 80, fc=PANEL, ec=c, a=a, lw=1.5, r=8)
        txt(ax, x + w / 2, ny, n, 12 if "\n" in n else 14, c, a, "bold", "center", linespacing=1.2)
        if i < len(stages) - 1:
            ax.plot([x + w, stages[i + 1][1]], [ny, ny], color=LINE, lw=1.5, alpha=a)
    txt(ax, 366, ny + 62, "4 residual blocks  ·  each halves time", 12, DIM, na, ha="center")
    # heads
    for k, (n, c) in enumerate(TGT):
        a = pr(t, 6.6 + k * .2, 7.2 + k * .2) * fade
        hy = ny - 66 + k * 44
        ax.plot([708, 780], [ny, hy], color=c, lw=1.3, alpha=.7 * a)
        rect(ax, 780, hy - 16, 150, 32, fc=PANEL, ec=c, a=a, lw=1.4, r=8)
        txt(ax, 855, hy, n, 12, c, a, "bold", "center")
    # tabular join
    ta = pr(t, 7.4, 8.2) * fade
    rect(ax, 520, ny + 100, 150, 38, fc=PANEL, ec=AMBER, a=ta, lw=1.4, r=8)
    txt(ax, 595, ny + 119, "age + sex → MLP", 12, AMBER, ta, "bold", "center")
    ax.plot([595, 588], [ny + 100, ny + 40], color=AMBER, lw=1.3, alpha=.8 * ta)
    # pulse
    if t > 5.6:
        pth = [70, 168, 258, 330, 402, 474, 560, 646, 708]
        u = ((t - 5.6) * .35) % 1; xp = 70 + u * (708 - 70)
        ax.add_patch(Circle((xp, ny), 6, fc="white", ec="none", alpha=.9 * fade, zorder=7))
    # december strip
    da = pr(t, 9.6, 10.6) * fade
    rect(ax, 70, 596, 1140, 44, fc="#0c1a1c", ec=TEAL, a=da, lw=1.2)
    txt(ax, 92, 618, "DEC 9", 12, AMBER, da, "bold")
    txt(ax, 150, 618, "experiment pipeline  ·  executed notebook  ·  Parts A–D: error analysis, AUPRC, outpatient screening, vs EchoNext-Mini",
        15, TXT, da)

def s_result(ax, t, T):
    kicker(ax, t, T, "ACT V", "The result", "5,442 test patients  ·  3-seed mean")
    fade = 1 - pr(t, T - .5, T)
    Y = lambda v: 570 - (v - .5) / .5 * 360
    for v in (.6, .7, .8, .9, 1.0):
        ax.plot([90, 790], [Y(v)] * 2, color=LINE, lw=1, alpha=.8 * fade, zorder=1)
        txt(ax, 76, Y(v), f"{v:.1f}", 12, DIM, fade, ha="right")
    labs = ["Structural", "Reduced EF", "Valvular", "LVH"]
    ours = [.844, .905, .828, .777]; xgb = [.760, .790, .767, .689]
    for i in range(4):
        gx = 120 + i * 175
        pa = pr(t, 1.0 + i * .5, 2.4 + i * .5)
        pb = pr(t, 1.4 + i * .5, 2.8 + i * .5)
        for j, (v, c, p) in enumerate([(xgb[i], DIM, pb), (ours[i], TEAL, pa)]):
            x = gx + j * 62
            top = Y(.5 + (v - .5) * p)
            ax.add_patch(Rectangle((x, top), 54, 570 - top, fc=c, ec="none", alpha=.95 * fade, zorder=3))
            if p > .6: txt(ax, x + 27, top - 14, f"{.5 + (v - .5) * p:.3f}", 13, c if j else DIM, fade * pr(p, .6, 1), "bold", "center")
        txt(ax, gx + 58, 596, labs[i], 14, TXT, fade * pa, ha="center")
    ax.add_patch(Rectangle((92, 164), 14, 14, fc=TEAL, ec="none", alpha=fade)); txt(ax, 114, 171, "ResNet  (ECG + age/sex)", 13, TXT, fade)
    ax.add_patch(Rectangle((300, 164), 14, 14, fc=DIM, ec="none", alpha=fade)); txt(ax, 322, 171, "best tabular (XGBoost)", 13, DIM, fade)
    txt(ax, 90, 636, "Test AUROC", 12, DIM, fade)
    # vs EchoNext-Mini
    a = pr(t, 6.0, 7.0) * fade
    rect(ax, 850, 200, 360, 360, a=a)
    txt(ax, 874, 232, "vs. the published baseline", 13, AMBER, a, "bold")
    txt(ax, 874, 254, "EchoNext-Mini (Hughes et al.)", 12, DIM, a)
    for i, (n, mine, base) in enumerate([("Structural disease", .844, .820), ("LVH", .777, .734)]):
        yy = 310 + i * 120; k = pr(t, 7.0 + i * 1.0, 8.4 + i * 1.0)
        txt(ax, 874, yy, n, 14, TXT, a * k, "bold")
        txt(ax, 874, yy + 36, f"{base:.3f}", 24, DIM, a * k, "bold")
        txt(ax, 962, yy + 36, "→", 20, DIM, a * k)
        txt(ax, 1000, yy + 36, f"{base + (mine - base) * k:.3f}", 24, TEAL, a * k, "bold")
        txt(ax, 1126, yy + 36, f"+{(mine - base) * k:.3f}", 15, AMBER, a * k, "bold")
    txt(ax, 874, 540, "published numbers, not a paired test \u2014 see Act IX", 12, DIM, pr(t, 9.4, 10.2) * fade, style="italic")

def s_dots(ax, t, T):
    kicker(ax, t, T, "ACT VI", "Screening, not diagnosing", "Reduced EF  ·  ~90% sensitivity  ·  per 1,000 people")
    fade = 1 - pr(t, T - .5, T)
    for r, (lab, n, c, y0) in enumerate([("Measurement model", 668, AMBER, 190), ("Waveform model", 399, TEAL, 420)]):
        a = pr(t, .8 + r * 1.6, 1.6 + r * 1.6) * fade
        txt(ax, 90, y0 - 18, lab.upper(), 12, c, a, "bold")
        k = pr(t, 1.4 + r * 1.6, 4.0 + r * 1.6)
        lit = int(n * k)
        for d in range(1000):
            cx = 90 + (d % 50) * 10.4; cy = y0 + (d // 50) * 10.4
            on = d < lit
            ax.add_patch(Circle((cx, cy), 3.5, fc=c if on else LINE, ec="none", alpha=(.95 if on else .6) * a, zorder=3))
        txt(ax, 660, y0 + 70, f"{lit}", 64, c, a, "bold")
        txt(ax, 660, y0 + 124, "sent for an echo", 15, DIM, a)
    s = pr(t, 5.6, 6.6) * fade
    rect(ax, 900, 300, 310, 140, fc="#0c1a1c", ec=TEAL, a=s, lw=1.5)
    txt(ax, 1055, 355, f"−{int(269 * pr(t, 5.8, 7.0))}", 54, TEAL, s, "bold", "center")
    txt(ax, 1055, 408, "unnecessary echoes per 1,000", 13, TXT, s, ha="center")
    txt(ax, 70, 640, "Other labels: 654 vs 748 (structural)  ·  500 vs 655 (valvular)  ·  616 vs 746 (LVH)  ·  PPV only 8–14% at 5% prevalence: it rules out, it does not diagnose",
        13, DIM, pr(t, 6.6, 7.4) * fade)

def beat(t, i, n=4.0):
    a = pr(t, i * n + .1, i * n + .6) * (1 - pr(t, (i + 1) * n - .5, (i + 1) * n - .05))
    return a, t - i * n

def s_twists(ax, t, T):
    kicker(ax, t, T, "ACT VII", "The jumps", "bugs, breakthroughs, and bad news")
    # 1 : yes-to-everyone
    a, u = beat(t, 0)
    if a > 0:
        txt(ax, 70, 250, "TWIST 1", 13, RED, a, "bold"); txt(ax, 70, 292, "The model that\nsaid yes to everyone", 28, TXT, a, "bold", linespacing=1.2)
        txt(ax, 70, 400, "2D CNN, balanced-loss cell:\nB and D shared one checkpoint, but the loss weight\nwas picked at a tuned threshold and reported at 0.5.", 14, DIM, a, linespacing=1.5)
        for j, (n, b, c) in enumerate([("Accuracy", .445, AMBER), ("Recall", .998, BLUE)]):
            y = 300 + j * 110; v = b * pr(u, .6, 1.6)
            txt(ax, 700, y - 28, n, 14, TXT, a, "bold"); txt(ax, 1190, y - 28, f"{v:.3f}", 22, RED, a, "bold", "right")
            ax.add_patch(Rectangle((700, y), 490, 16, fc=LINE, ec="none", alpha=a))
            ax.add_patch(Rectangle((700, y), 490 * v, 16, fc=RED, ec="none", alpha=a))
        txt(ax, 700, 500, "fix in code: B and D now train and cache separately", 15, TEAL, a * pr(u, 2.2, 3.0), "bold")
        txt(ax, 700, 530, "re-run of the fixed cell: still pending \u2014 no result claimed", 14, AMBER, a * pr(u, 2.6, 3.4), style="italic")
    # 2 : filters
    a, u = beat(t, 1)
    if a > 0:
        txt(ax, 70, 250, "TWIST 2", 13, RED, a, "bold"); txt(ax, 70, 292, "One filter per lead\nwasn’t enough", 28, TXT, a, "bold", linespacing=1.2)
        txt(ax, 70, 392, "The physiologically-correct design — filter each lead\nalone, then mix — was under-capacity at 1 filter.", 14, DIM, a, linespacing=1.5)
        k = pr(u, 1.0, 2.2); m = 1 + 3 * k
        txt(ax, 790, 330, f"{int(round(m))}", 120, TEAL, a, "bold", "center")
        txt(ax, 790, 420, "temporal filters per lead", 15, DIM, a, ha="center")
        for L in range(12):
            for f_ in range(int(round(m))):
                ax.add_patch(Rectangle((690 + L * 18, 470 + f_ * 9), 14, 6, fc=TEAL, ec="none", alpha=.85 * a))
        txt(ax, 790, 560, "AUROC 0.835 in a partial, interrupted run  ·  0.009 below the ResNet", 15, AMBER, a * pr(u, 2.2, 3.0), "bold", "center")
    # 3 : whisper
    a, u = beat(t, 2)
    if a > 0:
        txt(ax, 70, 250, "TWIST 3", 13, RED, a, "bold"); txt(ax, 70, 292, "The 1% whisper", 28, TXT, a, "bold")
        txt(ax, 70, 360, "A tiny adversarial nudge (PGD) to the signal\nand the model collapses below chance.\n\nVerdict: ECGs must come from a trusted pipeline.", 14, DIM, a, linespacing=1.5)
        px = lambda e: 700 + e / 5 * 460; py = lambda v: 520 - (v - .3) / .55 * 300
        ax.plot([700, 1160], [py(.5)] * 2, color=DIM, lw=1, ls="--", alpha=.7 * a)
        txt(ax, 1165, py(.5), "chance", 11, DIM, a)
        k = pr(u, 1.0, 3.0)
        pts = np.array([[0, .815], [1, .717], [5, .373]])
        xs = np.linspace(0, 5 * k, 60)
        ys = np.interp(xs, pts[:, 0], pts[:, 1])
        ax.plot(px(xs), py(ys), color=RED, lw=3, alpha=a)
        for (e, v) in pts:
            if e <= 5 * k + .01:
                ax.add_patch(Circle((px(e), py(v)), 6, fc=RED, ec="none", alpha=a, zorder=5))
                txt(ax, px(e) + 10, py(v) - 18, f"{v:.3f}", 14, TXT, a, "bold")
        for e in (0, 1, 5): txt(ax, px(e), 548, f"{e}%", 12, DIM, a, ha="center")
        txt(ax, 930, 580, "perturbation size (% of signal SD)", 12, DIM, a, ha="center")
    # 4 : stumbles
    a, u = beat(t, 3)
    if a > 0:
        txt(ax, 70, 250, "TWIST 4", 13, RED, a, "bold"); txt(ax, 70, 292, "Where it stumbles", 28, TXT, a, "bold")
        rows = [("No PR interval (e.g. AFib)", "LVH AUROC  0.674  vs  0.782", "irregular rhythm acts as a false alarm"),
                ("Wide QRS ≥ 120 ms", "LVH 0.682  ·  valvular 0.728", "distorts the morphology it reads"),
                ("Women with LVH", "sensitivity 84%  vs  94% in men", "ranks women better — it is the shared threshold")]
        for i, (h, m, w) in enumerate(rows):
            aa = a * pr(u, .5 + i * .7, 1.2 + i * .7)
            rect(ax, 70, 360 + i * 82, 560, 70, a=aa)
            txt(ax, 90, 380 + i * 82, h, 15, AMBER, aa, "bold"); txt(ax, 90, 402 + i * 82, m, 14, TXT, aa)
            txt(ax, 650, 395 + i * 82, w, 13, DIM, aa, style="italic")
    # 5 : data vs size
    a, u = beat(t, 4)
    if a > 0:
        txt(ax, 70, 250, "TWIST 5", 13, TEAL, a, "bold"); txt(ax, 70, 292, "Data beats size", 28, TXT, a, "bold")
        txt(ax, 70, 350, "Doubling the training set vs. quadrupling the model.", 14, DIM, a)
        k = pr(u, .8, 2.4)
        for j, (n, v, c) in enumerate([("2× the data", .010, TEAL), ("4× the model", .001, DIM)]):
            y = 440 + j * 80
            txt(ax, 70, y - 4, n, 16, TXT, a, "bold")
            ax.add_patch(Rectangle((300, y - 14), 800 * (v / .010) * k * .8, 24, fc=c, ec="none", alpha=a))
            txt(ax, 300 + 800 * (v / .010) * k * .8 + 14, y - 2, f"+{v * k:.3f} AUROC", 16, c, a, "bold")

def s_bets(ax, t, T):
    kicker(ax, t, T, "ACT VIII", "Three new bets", "Mohammad + Claude  ·  Dec 8–9", AMBER)
    fade = 1 - pr(t, T - .5, T)
    cards = [("Confident learning", "flag likely label errors\nfrom out-of-fold predictions", "drop them  →  retrain  →  compare"),
             ("ECG-specific augmentation", "perturb the signal the way\nreal recordings vary", "augment  →  retrain  →  compare"),
             ("Conditional GAN", "synthetic ECGs at soft labels\n(“60% likely diseased”)", "mix in  →  retrain  →  compare")]
    for i, (h, d, l) in enumerate(cards):
        a = pr(t, .9 + i * .8, 1.7 + i * .8) * fade
        x = 70 + i * 385
        rect(ax, x, 200, 360, 300, a=a)
        txt(ax, x + 24, 240, h, 19, TEAL, a, "bold"); txt(ax, x + 24, 305, d, 14, TXT, a, linespacing=1.5)
        txt(ax, x + 24, 400, l, 13, AMBER, a * pr(t, 3.6 + i * .3, 4.3 + i * .3), "bold")
        ang = (t * 1.4 + i) % (2 * np.pi)
        ax.add_patch(Wedge((x + 300, 450), 22, 0, 360 * pr(t, 3.6 + i * .3, 5.0 + i * .3), width=4, fc=AMBER, ec="none", alpha=a * .9))
    n = pr(t, 5.8, 6.8) * fade
    rect(ax, 70, 540, 1140, 62, fc="#1a1408", ec=AMBER, a=n, lw=1.3)
    txt(ax, W / 2, 571, "Built and validated — but the full GPU run hasn’t finished, so the report shows no numbers for them. Only what ran gets claimed.",
        15, AMBER, n, "bold", "center")

def s_credits(ax, t, T):
    fade = 1 - pr(t, T - 1.0, T)
    txt(ax, W / 2, 150, spaced("WHAT’S NEXT", 2), 14, TEAL, pr(t, .2, .9) * fade, "bold", "center")
    for i, s in enumerate(["finish the full runs for the CNN sweep + three new bets",
                           "image + waveform + tabular fusion in one head",
                           "sex-specific thresholds  ·  adversarial training  ·  clinician review"]):
        txt(ax, W / 2, 195 + i * 32, s, 17, TXT, pr(t, .8 + i * .5, 1.5 + i * .5) * fade, ha="center")
    c = pr(t, 3.4, 4.2) * fade
    txt(ax, W / 2, 330, spaced("A FILM BY THE TEAM", 2), 12, DIM, c, "bold", "center")
    for i, (n, r, col) in enumerate([("MOHAMMAD BARAKEH", "foundation  ·  preprocessing  ·  integration  ·  merges", TEAL),
                                    ("HAYAM ITANI", "waveform model  ·  training  ·  screening metrics  ·  experiments & analysis", AMBER),
                                    ("CLAUDE", "CNN sweep  ·  new approaches  ·  final report", BLUE)]):
        a = pr(t, 4.0 + i * .8, 4.8 + i * .8) * fade
        txt(ax, W / 2, 380 + i * 66, spaced(n, 2), 22, col, a, "bold", "center")
        txt(ax, W / 2, 408 + i * 66, r, 14, DIM, a, ha="center")
    txt(ax, W / 2, 610, "0.844 AUROC  ·  research project, not a medical device", 13, DIM, pr(t, 7.8, 8.6) * fade, ha="center")
    draw_ecg(ax, 0, W, 640, 12, 160, 1.2 * W * pr(t, 6.0, 11), a=.4 * fade, lw=1.4, dot=False)

SCENES = [(s_open, 6), (s_title, 5), (s_problem, 13), (s_found, 11), (s_brain, 14), (s_result, 12),
          (s_dots, 8), (s_twists, 20), (s_bets, 9), (s_credits, 12)]
STARTS = np.cumsum([0] + [d for _, d in SCENES])
TOTAL = int(STARTS[-1])

# ------------------------------------------------------------- compositing
_fig = _ax = _noise = None
def _init():
    global _fig, _ax, _noise
    _fig = plt.figure(figsize=(W / 100, H / 100), dpi=100, facecolor=BG)
    _ax = _fig.add_axes([0, 0, 1, 1]);
    rng = np.random.default_rng(7)
    _noise = [rng.random((H // 2, W // 2)) for _ in range(5)]

def render(fi):
    if _fig is None: _init()
    ax = _ax; ax.clear()
    ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.axis("off"); ax.set_facecolor(BG)
    gt = fi / FPS
    si = int(np.searchsorted(STARTS, gt, side="right") - 1); si = min(si, len(SCENES) - 1)
    fn, dur = SCENES[si]; t = gt - STARTS[si]
    fn(ax, t, dur)
    if si not in (2,):  # fade handled inside scene 2 for its own sub-sections
        pass
    # scene cross-fade to/from black
    f = max(1 - lin(t, 0, .45), lin(t, dur - .45, dur)) if si not in (0,) else lin(t, dur - .45, dur)
    if si == 2: f = max(1 - lin(t, 0, .45), 0)
    if si == 2 and t > dur - .45: f = lin(t, dur - .45, dur)
    if f > 0.01: ax.add_patch(Rectangle((0, 0), W, H, fc=BG, ec="none", alpha=f, zorder=50))
    ax.imshow(_noise[fi % 5], extent=(0, W, H, 0), cmap="gray", alpha=.035, zorder=60, aspect="auto", interpolation="nearest")
    ax.set_xlim(0, W); ax.set_ylim(H, 0)
    ax.add_patch(Rectangle((0, 0), W, BAR, fc="black", ec="none", zorder=70))
    ax.add_patch(Rectangle((0, H - BAR), W, BAR, fc="black", ec="none", zorder=70))
    _fig.canvas.draw()
    return np.asarray(_fig.canvas.buffer_rgba())[:, :, :3].tobytes()

# ------------------------------------------------------------------- audio
def make_audio(path, sr=44100):
    n = int(TOTAL * sr); t = np.arange(n) / sr
    lfo = 0.6 + 0.4 * np.sin(2 * np.pi * t / 11)
    a = 0.05 * lfo * (np.sin(2 * np.pi * 55 * t) + .6 * np.sin(2 * np.pi * 82.4 * t) + .4 * np.sin(2 * np.pi * 110.3 * t + 1))
    a *= np.clip(t / 3, 0, 1) * np.clip((TOTAL - t) / 3, 0, 1)
    def thump(t0, f=62, amp=.45, dec=9):
        i0 = int(t0 * sr); m = min(int(.5 * sr), n - i0)
        if m <= 0: return
        tt = np.arange(m) / sr; a[i0:i0 + m] += amp * np.sin(2 * np.pi * f * tt) * np.exp(-dec * tt)
    for k in range(10):
        thump(k + .35); thump(k + .65, 55, .28)
    def bell(t0, f, amp=.12, dec=1.6):
        i0 = int(t0 * sr); m = min(int(3 * sr), n - i0); tt = np.arange(m) / sr
        a[i0:i0 + m] += amp * (np.sin(2 * np.pi * f * tt) + .35 * np.sin(2 * np.pi * 2.01 * f * tt)) * np.exp(-dec * tt)
    notes = [392, 440, 523.25, 587.33, 659.25, 783.99, 880, 987.77, 1046.5, 1174.7]
    for i in range(1, len(SCENES)): bell(STARTS[i] + .05, notes[i] / 2)
    for i, ts in enumerate(np.arange(STARTS[7], STARTS[8], 4.0)): thump(ts + .1, 48, .5, 6)
    a = np.tanh(a * 1.3)
    with wave.open(path, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr); w.writeframes((a * 32000).astype("<i2").tobytes())

# -------------------------------------------------------------------- main
if __name__ == "__main__":
    if sys.argv[1] == "--stills":
        out = sys.argv[2]; os.makedirs(out, exist_ok=True)
        from PIL import Image
        marks = [4.5, 7.5, 12, 18, 23, 24, 29, 31, 40, 43, 44, 50, 52, 54, 55, 57, 62, 65, 78, 82, 86, 90]
        pts = {"01_open": 4.5, "02_title": 8.0, "03a_problem": 15, "03b_question": 21, "04_found": 32, "05_brain": 46, "06_result": 57, "07_dots": 66, "08a": 72, "08b": 76, "08c": 80, "08d": 84, "08e": 88, "09_bets": 95, "10_credits": 106}
        for k, g in pts.items():
            Image.frombytes("RGB", (W, H), render(int(g * FPS))).save(f"{out}/{k}.png")
        sys.exit()
    from multiprocessing import Pool
    out = sys.argv[1]; wav = out + ".wav"; make_audio(wav)
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS),
                           "-i", "-", "-i", wav, "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
                           "-c:a", "aac", "-b:a", "160k", "-shortest", out], stdin=subprocess.PIPE)
    nf = TOTAL * FPS
    with Pool(4, initializer=_init) as p:
        for i, b in enumerate(p.imap(render, range(nf), chunksize=6)):
            ff.stdin.write(b)
            if i % 240 == 0: print(f"{i}/{nf}", flush=True)
    ff.stdin.close(); ff.wait(); os.remove(wav); print("done", out)
