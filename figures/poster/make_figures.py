"""Poster figures for the pulse2abp project, drawn from numbers already computed from the saved results.

    python make_figures.py --data poster_data.json --shape <folder with results/shape/*.npz> --out <folder>

poster_data.json is written by extract_poster_data.py from the saved predictions in results/. Every
number in a figure comes from that file or from the shape files; nothing is typed in by hand.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import PathPatch
from matplotlib.path import Path as MPath

for f in font_manager.findSystemFonts():
    if "Inter" in f and "Display" not in f:
        font_manager.fontManager.addfont(f)

SURFACE, INK, INK2, GRID = "#ffffff", "#0b0b0b", "#52514e", "#e4e3de"
C = dict(pair="#2a78d6", num="#eb6834", diff="#1baf7a", blind="#eda100", robust="#e87ba4", hold="#8c8b86", truth=INK)
NAME = dict(hold="Hold the last reading (no model)", blind="PPG now, no reading", diff="Subtraction baseline (no training)",
            num="Model: reading as numbers", pair="Model: reading with its PPG", robust="Model: reading with its PPG, trained on bad readings")
plt.rcParams.update({
    "font.family": "Inter", "font.size": 11, "axes.edgecolor": GRID, "axes.linewidth": 1, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "xtick.labelsize": 10, "ytick.labelsize": 10, "axes.titlesize": 12.5,
    "axes.titleweight": "semibold", "axes.titlecolor": INK, "axes.titlelocation": "left", "axes.titlepad": 10,
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE, "legend.frameon": False,
    "legend.fontsize": 9.5, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
})
AGE_MIN = {1: 1 / 6, 3: 0.5, 6: 1, 15: 2.5, 30: 5, 60: 10, 120: 20, 240: 40}
AGE_LBL = {1: "10 s", 3: "30 s", 6: "1 min", 15: "2.5", 30: "5", 60: "10", 120: "20", 240: "40 min"}


def quiet(ax, grid="y"):
    ax.grid(axis=grid, color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)


def save(fig, out, name):
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{name}.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def rounded_bars(ax, pos, values, colors, thick_px=20, horizontal=True, r_px=4):
    """Bars with a square baseline and a 4 px rounded data end. Call after the axes limits are final."""
    fig = ax.figure
    fig.canvas.draw()
    inv = ax.transData.inverted()
    px = fig.dpi / 72.0                                           # display pixels per point
    o = inv.transform((0, 0))
    ux, uy = inv.transform((px, 0))[0] - o[0], inv.transform((0, px))[1] - o[1]      # data units per point
    k = 0.5523
    for p, v, c in zip(pos, values, colors):
        if horizontal:
            h, rx, ry = thick_px * uy / 2, r_px * ux, r_px * uy
            verts = [(0, p - h), (v - rx, p - h), (v - rx + k * rx, p - h), (v, p - h + ry - k * ry), (v, p - h + ry),
                     (v, p + h - ry), (v, p + h - ry + k * ry), (v - rx + k * rx, p + h), (v - rx, p + h), (0, p + h), (0, p - h)]
        else:
            h, rx, ry = thick_px * ux / 2, r_px * ux, r_px * uy
            verts = [(p - h, 0), (p - h, v - ry), (p - h, v - ry + k * ry), (p - h + rx - k * rx, v), (p - h + rx, v),
                     (p + h - rx, v), (p + h - rx + k * rx, v), (p + h, v - ry + k * ry), (p + h, v - ry), (p + h, 0), (p - h, 0)]
        codes = [MPath.MOVETO, MPath.LINETO, MPath.CURVE4, MPath.CURVE4, MPath.CURVE4, MPath.LINETO,
                 MPath.CURVE4, MPath.CURVE4, MPath.CURVE4, MPath.LINETO, MPath.CLOSEPOLY]
        ax.add_patch(PathPatch(MPath(verts, codes), facecolor=c, edgecolor="none", zorder=3))


def line(ax, x, rows, key, label_end=None, lw=2.0, dy=0):
    m = np.array([r[0] for r in rows]); lo = np.array([r[1] for r in rows]); hi = np.array([r[2] for r in rows])
    ax.fill_between(x, lo, hi, color=C[key], alpha=0.12, linewidth=0, zorder=2)
    ax.plot(x, m, color=C[key], linewidth=lw, solid_capstyle="round", solid_joinstyle="round", zorder=3)
    ax.plot(x, m, linestyle="none", marker="o", markersize=7.5, markerfacecolor=C[key], markeredgecolor=SURFACE,
            markeredgewidth=1.6, zorder=4)
    if label_end is not None:
        ax.annotate(label_end, (x[-1], m[-1]), xytext=(9, dy), textcoords="offset points", va="center", ha="left",
                    color=INK, fontsize=10, fontweight="semibold")


def legend(ax, keys, **kw):
    handles = [Line2D([0], [0], color=C[k], linewidth=2.2, marker="o", markersize=6.5, markerfacecolor=C[k],
                      markeredgecolor=SURFACE, markeredgewidth=1.2, label=NAME[k]) for k in keys]
    return ax.legend(handles=handles, handlelength=1.6, labelcolor=INK, **kw)


def fig_staleness(d, out):
    G = d["G"]; x = [AGE_MIN[g] for g in G]
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 5.1), sharey=True)
    fig.subplots_adjust(wspace=0.16, top=0.71, bottom=0.13, left=0.065, right=0.955)
    panels = (("stale", ("hold", "blind", "diff", "num", "pair"), "Cuff reading without error"),
              ("noise", ("hold", "blind", "diff", "num", "pair", "robust"), "Cuff reading with 8 mmHg error"))
    for ax, (src, keys, title) in zip(axes, panels):
        quiet(ax)
        for key in keys:
            end = f"{d[src][key][-1][0]:.1f}" if key in ("hold", "pair", "robust") else None
            dy = {"pair": 6, "robust": -6}.get(key, 0) if src == "noise" else 0      # two lines that end 0.2 mmHg apart
            line(ax, x, d[src][key], key, label_end=end, dy=dy)
        ax.set_xscale("log"); ax.set_xticks(x); ax.set_xticklabels([AGE_LBL[g] for g in G]); ax.minorticks_off()
        ax.set_xlim(x[0] * 0.8, x[-1] * 1.25); ax.set_ylim(0, 14); ax.set_yticks(range(0, 15, 2))
        ax.set_title(title, fontsize=11.5, fontweight="medium", color=INK2, pad=6)
        ax.set_xlabel("Age of the reading (at least)")
    axes[0].set_ylabel("MAP error (mmHg)")
    handles = [Line2D([0], [0], color=C[k], linewidth=2.2, marker="o", markersize=6.5, markerfacecolor=C[k],
                      markeredgecolor=SURFACE, markeredgewidth=1.2, label=NAME[k]) for k in ("hold", "blind", "diff", "num", "pair", "robust")]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.055, 0.925), ncol=3, columnspacing=1.8, handletextpad=0.6,
               handlelength=1.6, labelcolor=INK)
    fig.suptitle("A reading kept with its PPG stays useful as it ages", x=0.065, y=0.985, ha="left", fontsize=14,
                 fontweight="semibold", color=INK)
    save(fig, out, "fig1_reading_age")


def fig_ladder(d, out):
    i = d["G"].index(30)
    rows = [("PPG now, no reading", d["stale"]["blind"][i][0], C["hold"]),
            ("Hold the 5-minute-old reading (no model)", d["stale"]["hold"][i][0], C["hold"]),
            ("Model: reading as numbers", d["stale"]["num"][i][0], C["hold"]),
            ("Subtraction baseline (no training)", d["stale"]["diff"][i][0], C["hold"]),
            ("Model: reading with its PPG", d["stale"]["pair"][i][0], C["pair"])]
    fig, ax = plt.subplots(figsize=(7.4, 3.0))
    fig.subplots_adjust(left=0.47, right=0.93, top=0.80, bottom=0.17)
    pos = np.arange(len(rows))[::-1]
    ax.set_xlim(0, 10.5); ax.set_ylim(-0.6, len(rows) - 0.4)
    quiet(ax, grid="x"); ax.spines["left"].set_visible(False)
    ax.set_yticks(pos); ax.set_yticklabels([r[0] for r in rows], color=INK, fontsize=10.5)
    ax.set_xlabel("MAP error (mmHg), reading at least 5 minutes old")
    rounded_bars(ax, pos, [r[1] for r in rows], [r[2] for r in rows], thick_px=17)
    for p, (_, v, _) in zip(pos, rows):
        ax.text(v + 0.18, p, f"{v:.1f}", va="center", ha="left", color=INK, fontsize=10.5, fontweight="semibold")
    fig.suptitle("What each source of information is worth", x=0.02, y=0.97, ha="left", fontsize=13.5, fontweight="semibold", color=INK)
    save(fig, out, "fig2_ladder")


def fig_shape(d, shape_dir, out):
    b, m = np.load(shape_dir / "b1_s15k.npz"), np.load(shape_dir / "m1_s15k.npz")
    names = list(m["scalars"]); nr = names.index("notch_rate")
    truth, reg, draw = m["waves"][:, 0], b["waves"][:, 1], m["waves"][:, 1]
    k = len(truth)
    lvl = lambda w: np.abs(w.mean(1) - truth.mean(1))
    ok = np.flatnonzero((m["truth_feat"][:k, nr] >= 0.9) & (b["single_feat"][:k, nr] <= 0.2) & (m["single_feat"][:k, nr] >= 0.8)
                        & (lvl(reg) < 8) & (lvl(draw) < 8))
    pick = ok[np.argsort((lvl(reg) + lvl(draw))[ok])][:2]
    fig = plt.figure(figsize=(11.6, 4.6))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.75, 1.0], wspace=0.42, hspace=0.42, left=0.06, right=0.965, top=0.78, bottom=0.13)
    t = np.arange(truth.shape[1]) / 125.0
    for row, i in enumerate(pick):
        ax = fig.add_subplot(gs[row, 0]); quiet(ax)
        sl = slice(250, 250 + 500)                                                  # four seconds
        ax.plot(t[sl], truth[i, sl], color=C["truth"], linewidth=2.0, zorder=4, solid_capstyle="round")
        ax.plot(t[sl], reg[i, sl], color=C["num"], linewidth=2.0, zorder=3, solid_capstyle="round")
        ax.plot(t[sl], draw[i, sl], color=C["pair"], linewidth=2.0, zorder=3, solid_capstyle="round")
        ax.set_xlim(t[sl][0], t[sl][-1]); ax.set_ylabel("ABP (mmHg)")
        if row == 1:
            ax.set_xlabel("Seconds (two test segments, chosen to show the difference)")
        else:
            ax.set_xticklabels([])
            ax.legend(handles=[Line2D([0], [0], color=C["truth"], lw=2.2, label="True arterial pressure"),
                               Line2D([0], [0], color=C["num"], lw=2.2, label="Regression"),
                               Line2D([0], [0], color=C["pair"], lw=2.2, label="One diffusion draw")],
                      loc="lower left", bbox_to_anchor=(-0.01, 1.02), ncol=3, handlelength=1.5, columnspacing=1.5, labelcolor=INK)
    sb, sm, tr = d["shape"]["b1_s15k"], d["shape"]["m1_s15k"], d["shape"]["m1_s15k"]["truth"]
    bars = (("Beats with a dicrotic notch (%)", [("True waveform", 100 * tr["notch_rate_mean"], C["truth"]),
                                                 ("Regression", 100 * sb["views"]["single"]["notch_rate"], C["num"]),
                                                 ("Mean of 19 draws", 100 * sm["views"]["mean"]["notch_rate"], C["hold"]),
                                                 ("One diffusion draw", 100 * sm["views"]["single"]["notch_rate"], C["pair"])], 75),
            ("Fine detail kept: power above 5 Hz (% of the true waveform)", [("True waveform", 100.0, C["truth"]),
                                                                            ("Regression", 100 * sb["views"]["single"]["hf_ratio"], C["num"]),
                                                                            ("Mean of 19 draws", 100 * sm["views"]["mean"]["hf_ratio"], C["hold"]),
                                                                            ("One diffusion draw", 100 * sm["views"]["single"]["hf_ratio"], C["pair"])], 118))
    for row, (title, rows, top) in enumerate(bars):
        ax = fig.add_subplot(gs[row, 1]); quiet(ax, grid="x"); ax.spines["left"].set_visible(False)
        pos = np.arange(len(rows))[::-1]; ax.set_ylim(-0.6, len(rows) - 0.4); ax.set_xlim(0, top)
        ax.set_yticks(pos); ax.set_yticklabels([r[0] for r in rows], color=INK, fontsize=10)
        ax.set_title(title, fontsize=10.5, fontweight="medium", color=INK2, pad=6, x=-0.42)
        rounded_bars(ax, pos, [r[1] for r in rows], [r[2] for r in rows], thick_px=13)
        for p_, (_, v, _) in zip(pos, rows):
            ax.text(v + top * 0.02, p_, f"{v:.0f}", ha="left", va="center", color=INK, fontsize=10.5, fontweight="semibold")
    fig.suptitle("A regression waveform is too smooth; a single diffusion draw keeps the shape", x=0.06, y=0.975,
                 ha="left", fontsize=14, fontweight="semibold", color=INK)
    save(fig, out, "fig3_shape")
    return [int(m["idx"][i]) for i in pick]


def fig_uncertainty(d, out):
    g = d["gen"]["p1_ppg_gen"]; gr = d["gen"]["p1_ppg_gen_robust"]
    fig, axes = plt.subplots(1, 3, figsize=(11.6, 4.1), gridspec_kw=dict(width_ratios=[1.1, 1.0, 1.15]))
    fig.subplots_adjust(wspace=0.36, top=0.76, bottom=0.17, left=0.06, right=0.985)
    # (a) the 90% interval widens as the reading ages
    ax = axes[0]; quiet(ax)
    lbl = [AGE_LBL[x].replace(" min", "").replace(" s", " s") for x in d["GG"]]
    pos = np.arange(len(lbl)); ax.set_xlim(-0.6, len(lbl) - 0.4); ax.set_ylim(0, 32)
    ax.set_xticks(pos); ax.set_xticklabels(["10 s", "1 min", "5", "10", "40 min"], color=INK)
    rounded_bars(ax, pos, g["width90"], [C["pair"]] * len(pos), thick_px=22, horizontal=False)
    for p_, w, c in zip(pos, g["width90"], g["cov90"]):
        ax.text(p_, w + 0.6, f"{w:.0f}", ha="center", va="bottom", color=INK, fontsize=10.5, fontweight="semibold")
        ax.text(p_, 1.0, f"{100 * c:.0f}%", ha="center", va="bottom", color="#ffffff", fontsize=9, fontweight="medium", zorder=5)
    ax.set_ylabel("Width of the 90% interval (mmHg)"); ax.set_xlabel("Age of the reading (at least)")
    ax.set_title("The interval widens with the reading's age\n(inside the bar: how often it holds the truth)", fontsize=10.5, fontweight="medium", color=INK2)
    # (b) stated probability of hypotension against how often it is true
    ax = axes[1]; quiet(ax, grid="both")
    r = np.array(d["reliab_all"])
    ax.plot([0, 1], [0, 1], color=C["hold"], linewidth=1.2, zorder=2)
    ax.errorbar(100 * r[:, 0], 100 * r[:, 1], yerr=196 * r[:, 3], fmt="none", ecolor=C["pair"], elinewidth=1.4, zorder=3)
    ax.plot([0, 100], [0, 100], color=C["hold"], linewidth=1.2, zorder=2)
    ax.plot(100 * r[:, 0], 100 * r[:, 1], linestyle="none", marker="o", markersize=8, markerfacecolor=C["pair"], markeredgecolor=SURFACE,
            markeredgewidth=1.6, zorder=4)
    ax.set_xlim(-4, 104); ax.set_ylim(-4, 104); ax.set_aspect("equal")
    ax.set_xticks(range(0, 101, 25)); ax.set_yticks(range(0, 101, 25))
    ax.set_xlabel("Generator says: chance that MAP < 65 (%)"); ax.set_ylabel("How often it is true (%)")
    ax.annotate("perfect", (78, 78), xytext=(84, 62), color=INK2, fontsize=9.5, arrowprops=dict(arrowstyle="-", color=C["hold"], lw=1))
    ax.set_title("Its stated chance of hypotension is right", fontsize=10.5, fontweight="medium", color=INK2)
    # (c) coverage when the reading belongs to another patient
    ax = axes[2]; quiet(ax)
    groups = (("Trained on\ncorrect readings", g["fixed"]["cov90"], g["other"]["cov90"]), ("Trained with 15%\nwrong readings", gr["fixed"]["cov90"], gr["other"]["cov90"]))
    ax.set_xlim(-0.6, 1.6); ax.set_ylim(0, 108); ax.set_xticks([0, 1]); ax.set_xticklabels([x[0] for x in groups], color=INK)
    ax.axhline(90, color=INK2, linewidth=1, zorder=2); ax.text(1.58, 91.5, "aim: 90%", ha="right", va="bottom", color=INK2, fontsize=9.5)
    fig.canvas.draw()
    off = 0.17
    rounded_bars(ax, [0 - off, 1 - off], [100 * groups[0][1], 100 * groups[1][1]], [C["pair"]] * 2, thick_px=22, horizontal=False)
    rounded_bars(ax, [0 + off, 1 + off], [100 * groups[0][2], 100 * groups[1][2]], [C["num"]] * 2, thick_px=22, horizontal=False)
    for j, (_, a_, b_) in enumerate(groups):
        ax.text(j - off, 100 * a_ + 1.5, f"{100 * a_:.0f}", ha="center", va="bottom", color=INK, fontsize=10.5, fontweight="semibold")
        ax.text(j + off, 100 * b_ + 1.5, f"{100 * b_:.0f}", ha="center", va="bottom", color=INK, fontsize=10.5, fontweight="semibold")
    ax.set_ylabel("Truth inside the 90% interval (%)")
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=C["pair"], label="the patient's own reading"),
                       plt.Rectangle((0, 0), 1, 1, color=C["num"], label="another patient's reading")],
              loc="upper center", bbox_to_anchor=(0.5, -0.26), ncol=2, handlelength=1.0, handleheight=1.0, columnspacing=1.4, labelcolor=INK)
    ax.set_title("Given a wrong reading it is sure and wrong,\nunless it saw wrong readings in training", fontsize=10.5, fontweight="medium", color=INK2)
    fig.suptitle("What the generator adds: an interval and a probability that can be checked", x=0.06, y=0.975, ha="left",
                 fontsize=14, fontweight="semibold", color=INK)
    save(fig, out, "fig4_uncertainty")


def fig_recuff(d, out):
    r = d["recuff"]["30"]["frac"]["0.2"]["hold"]
    rows = [("No new readings", r["none"], C["hold"]), ("New reading for a random 20%", r["random"], C["hold"]),
            ("20% picked by the subtraction baseline", r["diff"], C["hold"]), ("20% picked by the model", r["model"], C["pair"]),
            ("Best possible 20%", r["best"], C["hold"])]
    fig, ax = plt.subplots(figsize=(7.4, 3.0))
    fig.subplots_adjust(left=0.45, right=0.93, top=0.80, bottom=0.17)
    pos = np.arange(len(rows))[::-1]
    ax.set_xlim(0, 10); ax.set_ylim(-0.6, len(rows) - 0.4)
    quiet(ax, grid="x"); ax.spines["left"].set_visible(False)
    ax.set_yticks(pos); ax.set_yticklabels([x[0] for x in rows], color=INK, fontsize=10.5)
    ax.set_xlabel("MAP error of the reading on the screen (mmHg)")
    rounded_bars(ax, pos, [x[1][0] for x in rows], [x[2] for x in rows], thick_px=17)
    for p_, (_, v, _) in zip(pos, rows):
        ax.text(v[0] + 0.18, p_, f"{v[0]:.1f}", va="center", ha="left", color=INK, fontsize=10.5, fontweight="semibold")
    fig.suptitle("The model can say which readings to take again", x=0.02, y=0.97, ha="left", fontsize=13.5, fontweight="semibold", color=INK)
    save(fig, out, "fig5_recuff")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--shape", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    d = json.loads(Path(a.data).read_text())
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    fig_staleness(d, out)
    fig_ladder(d, out)
    picked = fig_shape(d, Path(a.shape), out)
    fig_uncertainty(d, out)
    fig_recuff(d, out)
    print("figures written to", out, "| example segments in fig3 (test rows):", picked)


if __name__ == "__main__":
    main()
