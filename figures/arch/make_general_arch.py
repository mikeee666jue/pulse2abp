"""Architecture figure of the Stage 2 general model (p2a/general.py, GeneralNet on p2a/unet1d.py).

    python3 figures/arch/make_general_arch.py

Writes figures/arch/general_arch.{png,pdf}. The waveforms in the mask panel are drawn shapes for
illustration, not data. Channel widths and lengths are those of the default run (--base 64, 1,250 samples).
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import logging
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

for f in font_manager.findSystemFonts():
    if "Inter" in f and "Display" not in f:
        font_manager.fontManager.addfont(f)
plt.rcParams.update({"font.family": ["Inter", "Helvetica Neue", "Arial", "DejaVu Sans"], "font.size": 10, "pdf.fonttype": 42})

INK, INK2, LINE = "#0b0b0b", "#52514e", "#b9b8b2"
SIG = dict(abp="#d6453d", ppg="#2a78d6", ecg="#1baf7a")
ENC, MID, DEC, EMB, OUT = "#eaf2fc", "#fdf0e3", "#eaf2fc", "#f3ecfb", "#e9f7f1"
ENC_E, MID_E, EMB_E, OUT_E = "#2a78d6", "#eb6834", "#8a5cd0", "#1baf7a"


def box(ax, x, y, w, h, text, fc, ec, size=9.5, weight="normal", color=INK, ls="-"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.9",
                                fc=fc, ec=ec, lw=1.2, ls=ls))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, color=color,
            weight=weight, linespacing=1.35)


def arrow(ax, p, q, color=INK2, ls="-", lw=1.3, rad=0.0, head=9):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=head, color=color, lw=lw,
                                 ls=ls, connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0))


def label(ax, x, y, text, size=9, color=INK2, ha="center", va="center", **kw):
    ax.text(x, y, text, ha=ha, va=va, fontsize=size, color=color, linespacing=1.35, **kw)


# ---------------------------------------------------------------- illustration waveforms
def abp_wave(t):
    ph = (t * 1.2) % 1.0
    return np.exp(-((ph - 0.15) / 0.07) ** 2) + 0.35 * np.exp(-((ph - 0.42) / 0.06) ** 2) + 0.5 * (1 - ph)


def ppg_wave(t):
    ph = (t * 1.2 - 0.08) % 1.0
    return np.exp(-((ph - 0.22) / 0.11) ** 2) + 0.3 * np.exp(-((ph - 0.5) / 0.1) ** 2)


def ecg_wave(t):
    ph = (t * 1.2 - 0.02) % 1.0
    return 1.2 * np.exp(-((ph - 0.1) / 0.012) ** 2) - 0.25 * np.exp(-((ph - 0.13) / 0.015) ** 2) \
        + 0.25 * np.exp(-((ph - 0.4) / 0.05) ** 2)


def trace(ax, x0, y0, w, h, f, color, hidden=None, gap=None):
    t = np.linspace(0, 4, 600)
    v = f(t)
    v = (v - v.min()) / (v.max() - v.min())
    xs, ys = x0 + t / 4 * w, y0 + v * h
    if hidden:
        ax.add_patch(Rectangle((x0, y0 - 0.6), w, h + 1.2, fc="#f1f0ec", ec="none"))
        ax.plot(xs, ys, color=color, lw=1.1, ls=(0, (2, 1.6)), alpha=0.75)
        return
    if gap:
        a, b = x0 + gap[0] * w, x0 + gap[1] * w
        ax.add_patch(Rectangle((a, y0 - 0.6), b - a, h + 1.2, fc="#f1f0ec", ec="none"))
        inside = (xs >= a) & (xs <= b)
        ax.plot(np.where(inside, np.nan, xs), ys, color=color, lw=1.3)
        ax.plot(np.where(inside, xs, np.nan), ys, color=color, lw=1.1, ls=(0, (2, 1.6)), alpha=0.75)
        return
    ax.plot(xs, ys, color=color, lw=1.3)


def main():
    out = Path(__file__).resolve().parent
    fig = plt.figure(figsize=(15, 8.4))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 150)
    ax.set_ylim(0, 84)
    ax.axis("off")

    ax.text(2, 81, "Stage 2 general model (GeneralNet): one network over ABP, PPG and ECG that generates whatever the mask hides",
            fontsize=13.5, weight="semibold", color=INK, va="center")

    # ------------------------------------------------------------ 1. the mask
    label(ax, 2, 76.5, "1   A task is a mask  (1 = visible, 0 = hidden)", size=10.5, color=INK, ha="left", weight="semibold")
    rows = [("ABP", "abp", abp_wave, "hidden whole", dict(hidden=True)),
            ("PPG", "ppg", ppg_wave, "visible", {}),
            ("ECG", "ecg", ecg_wave, "visible, one gap", dict(gap=(0.45, 0.72)))]
    for i, (name, key, f, state, kw) in enumerate(rows):
        y = 69 - i * 7.2
        label(ax, 2.5, y + 2.2, name, size=9.5, color=SIG[key], ha="left", weight="semibold")
        trace(ax, 8, y, 22, 4.4, f, SIG[key], **kw)
        label(ax, 31, y + 2.2, state, size=8.5, ha="left")
    label(ax, 2.5, 50.2, "Grey = hidden, to be generated. 10 s at 125 Hz (1,250 samples).\n"
          "Training: each signal hidden whole (p 0.4), one 0.25-8 s gap (p 0.2),\n"
          "else visible. Stage 1's task = \"PPG visible, ABP and ECG hidden\".", size=8.3, ha="left", va="top")

    # ------------------------------------------------------------ 2. input stack
    label(ax, 2, 40.5, "2   Network input: 9 channels", size=10.5, color=INK, ha="left", weight="semibold")
    box(ax, 2.5, 32.2, 38, 5.6, "noisy hidden entries   $x_t\\odot(1-m)$   (3 ch)\nvisible entries never enter as noise",
        "#fbe9e8", SIG["abp"], size=8.6)
    box(ax, 2.5, 25.6, 38, 5.6, "visible values   $x\\odot m$   (3 ch)", ENC, ENC_E, size=8.6)
    box(ax, 2.5, 19.0, 38, 5.6, "mask   $m$   (3 ch): tells the network which task", "#f4f4f1", INK2, size=8.6)
    label(ax, 21.5, 17.0, "concatenate, pad 1,250 to 1,256", size=8.3)
    arrow(ax, (40.5, 28.5), (47.0, 71.0), rad=-0.25)

    # ------------------------------------------------------------ 3. U-Net
    label(ax, 47, 76.5, "3   1D U-Net  (channels x length)", size=10.5, color=INK, ha="left", weight="semibold")
    bw, bh = 20, 6.0
    enc_x, dec_x = 47, 93
    lv = [("64 x 1,256", 61.5), ("128 x 628", 51), ("256 x 314", 40.5), ("256 x 157", 30)]
    box(ax, enc_x, 69.2, bw, 3.6, "input conv k3: 9 -> 64", "#f4f4f1", INK2, size=8.3)
    arrow(ax, (enc_x + bw / 2, 69.2), (enc_x + bw / 2, lv[0][1] + bh))
    for i, (shape, y) in enumerate(lv):
        box(ax, enc_x, y, bw, bh, f"2 ResBlocks\n{shape}", ENC, ENC_E, size=8.8)
        box(ax, dec_x, y, bw, bh, f"3 ResBlocks\n{shape}", DEC, ENC_E, size=8.8)
        arrow(ax, (enc_x + bw, y + bh / 2), (dec_x, y + bh / 2), color=LINE, ls=(0, (4, 3)), lw=1.1)
        if i < 3:
            nxt = lv[i + 1][1]
            arrow(ax, (enc_x + bw / 2, y), (enc_x + bw / 2, nxt + bh))
            label(ax, enc_x + bw / 2 + 0.8, (y + nxt + bh) / 2, "stride-2 conv", size=7.8, ha="left")
            arrow(ax, (dec_x + bw / 2, nxt + bh), (dec_x + bw / 2, y))
            label(ax, dec_x + bw / 2 + 0.8, (y + nxt + bh) / 2, "nearest x2 upsample", size=7.8, ha="left")
    label(ax, (enc_x + bw + dec_x) / 2, lv[0][1] + bh / 2 + 1.6, "skip (concatenate)", size=8, color=INK2)

    # bottleneck
    my = 16.5
    box(ax, 59, my, 13.5, 6.0, "ResBlock", MID, MID_E, size=9)
    box(ax, 74, my, 14.5, 6.0, "self-attention\n4 heads, 157 tokens", MID, MID_E, size=8.5)
    box(ax, 90, my, 13.5, 6.0, "ResBlock", MID, MID_E, size=9)
    label(ax, 81.2, my - 2.2, "bottleneck  256 x 157", size=8.5, color=MID_E, weight="semibold")
    arrow(ax, (enc_x + bw / 2, lv[3][1]), (62, my + 6.0), rad=0.15)
    arrow(ax, (72.5, my + 3), (74, my + 3))
    arrow(ax, (88.5, my + 3), (90, my + 3))
    arrow(ax, (100, my + 6.0), (dec_x + bw / 2, lv[3][1]), rad=0.15)

    # output head
    box(ax, dec_x, 69.2, bw, 3.6, "GroupNorm, SiLU, conv k3: 64 -> 3", "#f4f4f1", INK2, size=8.3)
    arrow(ax, (dec_x + bw / 2, lv[0][1] + bh), (dec_x + bw / 2, 69.2))

    # ------------------------------------------------------------ 4. embedding
    label(ax, 47, 12.0, "4   Embedding (256-d), added inside every ResBlock", size=10.5, color=INK, ha="left", weight="semibold")
    box(ax, 47, 6.0, 42, 3.8, "diffusion time $t$:  sinusoid -> MLP", EMB, EMB_E, size=8.6)
    box(ax, 47, 1.2, 42, 3.8, "earlier reading (SBP, DBP) -> MLP,  or a learned 'no reading' vector", EMB, EMB_E, size=8.3)
    ax.add_patch(plt.Circle((94.5, 5.5), 1.8, fc="white", ec=EMB_E, lw=1.2))
    label(ax, 94.5, 5.5, "+", size=13, color=EMB_E)
    arrow(ax, (89, 7.9), (92.9, 6.3), color=EMB_E)
    arrow(ax, (89, 3.1), (92.9, 4.7), color=EMB_E)
    arrow(ax, (96.3, 5.5), (101, 5.5), color=EMB_E)
    label(ax, 102, 5.5, "emb -> every ResBlock\n(down, bottleneck, up)", size=8.3, color=EMB_E, ha="left")

    # ResBlock inset
    label(ax, 117, 31.5, "ResBlock", size=10, color=INK, ha="left", weight="semibold")
    steps = ["GroupNorm, SiLU, conv k3", "+ Linear(emb)", "GroupNorm, SiLU, conv k3", "+ input (1x1 conv if widths differ)"]
    for i, s in enumerate(steps):
        y = 26.5 - i * 4.3
        is_emb = "emb" in s
        box(ax, 117, y, 31, 3.3, s, EMB if is_emb else "#f4f4f1", EMB_E if is_emb else INK2, size=8.2)
        if i < 3:
            arrow(ax, (132.5, y), (132.5, y - 1.0))

    # ------------------------------------------------------------ 5. output, loss, sampling
    label(ax, 117, 76.5, "5   Output and training", size=10.5, color=INK, ha="left", weight="semibold")
    arrow(ax, (dec_x + bw, 71.0), (117, 69.5))
    box(ax, 117, 64.5, 31, 7.0, "v-prediction for all 3 signals\n3 x 1,250", OUT, OUT_E, size=8.8)
    box(ax, 117, 53.8, 31, 8.4, "loss: squared error on the hidden\nentries only; each example's mean\ncounts once, gap or whole signal",
        OUT, OUT_E, size=8.3)
    box(ax, 117, 42.0, 31, 9.6, "sampling: start from noise, 50\ndeterministic steps, then copy the\nvisible entries back. K = 19 draws\ngive the spread (90% band, CRPS).",
        OUT, OUT_E, size=8.3)
    arrow(ax, (132.5, 64.5), (132.5, 62.2))
    arrow(ax, (132.5, 53.8), (132.5, 51.6))

    label(ax, 2.5, 9.5, "Regression twin (g1_twin): the same network\n"
          "without the noisy input and without $t$ (6 input\n"
          "channels). It outputs the hidden signals directly,\n"
          "trained with absolute error on hidden entries.\n"
          "Same masks, same reading input: a difference\n"
          "between the two comes from generation.", size=8.3, ha="left", va="top")

    for ext in ("png", "pdf"):
        fig.savefig(out / f"general_arch.{ext}", dpi=250, bbox_inches="tight", pad_inches=0.15, facecolor="white")


if __name__ == "__main__":
    main()
