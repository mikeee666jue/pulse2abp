"""Single-panel figures for the poster slides (larger type, no titles or legends: the slide carries those).

    python make_slide_figures.py --data poster_data.json --data2 poster_data2.json --shape <results/shape> --out <folder>
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_figures as mf                                             # noqa: E402
from make_figures import AGE_LBL, AGE_MIN, C, GRID, INK, INK2, SURFACE, plt, quiet, rounded_bars   # noqa: E402

plt.rcParams.update({"font.size": 13, "xtick.labelsize": 12.5, "ytick.labelsize": 12.5, "axes.labelsize": 13})
DPI = 220


def save(fig, out, name):
    fig.savefig(out / f"{name}.png", dpi=DPI)
    plt.close(fig)


def hbars(out, name, rows, xmax, xlabel, size, left, fmt="{:.1f}", band=None, thick=17):
    fig, ax = plt.subplots(figsize=size)
    fig.subplots_adjust(left=left, right=0.93, top=0.97, bottom=0.2 if xlabel else 0.08)
    pos = np.arange(len(rows))[::-1]
    ax.set_xlim(0, xmax); ax.set_ylim(-0.6, len(rows) - 0.4)
    quiet(ax, grid="x"); ax.spines["left"].set_visible(False)
    ax.set_yticks(pos); ax.set_yticklabels([r[0] for r in rows], color=INK, fontsize=13)
    if xlabel:
        ax.set_xlabel(xlabel)
    else:
        ax.set_xticklabels([])
    if band:
        ax.set_ylim(-0.6, len(rows) + 0.35)
        ax.axvspan(band[0], band[1], color="#eda100", alpha=0.22, linewidth=0, zorder=1)
        ax.text(band[1] + xmax * 0.012, len(rows) - 0.28, band[2], ha="left", va="center", color=INK2, fontsize=11.5)
    rounded_bars(ax, pos, [r[1] for r in rows], [r[2] for r in rows], thick_px=thick)
    for p, r in zip(pos, rows):
        ax.text(r[1] + xmax * 0.015, p, fmt.format(r[1]), va="center", ha="left", color=INK, fontsize=13, fontweight="semibold")
    save(fig, out, name)


def age_panel(d, out, src, keys, name):
    G = d["G"]; x = [AGE_MIN[g] for g in G]
    fig, ax = plt.subplots(figsize=(5.4, 3.45))
    fig.subplots_adjust(left=0.115, right=0.9, top=0.97, bottom=0.185)
    quiet(ax)
    for key in keys:
        end = f"{d[src][key][-1][0]:.1f}" if key in ("hold", "pair", "robust") else None
        dy = {"pair": 7, "robust": -7}.get(key, 0) if src == "noise" else 0
        mf.line(ax, x, d[src][key], key, label_end=end, dy=dy)
    for t in ax.texts:
        t.set_fontsize(12.5)
    ax.set_xscale("log"); ax.set_xticks(x); ax.set_xticklabels([AGE_LBL[g] for g in G]); ax.minorticks_off()
    ax.set_xlim(x[0] * 0.8, x[-1] * 1.25); ax.set_ylim(0, 14); ax.set_yticks(range(0, 15, 2))
    ax.set_xlabel("Age of the reading (at least)"); ax.set_ylabel("MAP error (mmHg)")
    save(fig, out, name)


def waves(shape_dir, out):
    b, m = np.load(shape_dir / "b1_s15k.npz"), np.load(shape_dir / "m1_s15k.npz")
    nr = list(m["scalars"]).index("notch_rate")
    truth, reg, draw = m["waves"][:, 0], b["waves"][:, 1], m["waves"][:, 1]
    k = len(truth)
    lvl = lambda w: np.abs(w.mean(1) - truth.mean(1))
    ok = np.flatnonzero((m["truth_feat"][:k, nr] >= 0.9) & (b["single_feat"][:k, nr] <= 0.2) & (m["single_feat"][:k, nr] >= 0.8)
                        & (lvl(reg) < 8) & (lvl(draw) < 8))
    pick = ok[np.argsort((lvl(reg) + lvl(draw))[ok])][:2]
    fig, axes = plt.subplots(2, 1, figsize=(6.6, 3.9))
    fig.subplots_adjust(left=0.1, right=0.985, top=0.97, bottom=0.14, hspace=0.22)
    t = np.arange(truth.shape[1]) / 125.0
    sl = slice(250, 750)
    for row, (ax, i) in enumerate(zip(axes, pick)):
        quiet(ax)
        ax.plot(t[sl], truth[i, sl], color=C["truth"], linewidth=2.2, zorder=4, solid_capstyle="round")
        ax.plot(t[sl], reg[i, sl], color=C["num"], linewidth=2.2, zorder=3, solid_capstyle="round")
        ax.plot(t[sl], draw[i, sl], color=C["pair"], linewidth=2.2, zorder=3, solid_capstyle="round")
        ax.set_xlim(t[sl][0], t[sl][-1]); ax.set_ylabel("mmHg")
        if row == 0:
            ax.set_xticklabels([])
        else:
            ax.set_xlabel("Seconds")
    save(fig, out, "s_waves")


def uncertainty(d, out):
    g, gr = d["gen"]["p1_ppg_gen"], d["gen"]["p1_ppg_gen_robust"]
    # (a) width of the 90% interval by age of the reading
    fig, ax = plt.subplots(figsize=(4.5, 3.5)); fig.subplots_adjust(left=0.16, right=0.97, top=0.95, bottom=0.19); quiet(ax)
    pos = np.arange(5); ax.set_xlim(-0.6, 4.6); ax.set_ylim(0, 31)
    ax.set_xticks(pos); ax.set_xticklabels(["10 s", "1 min", "5", "10", "40 min"], color=INK)
    rounded_bars(ax, pos, g["width90"], [C["pair"]] * 5, thick_px=30, horizontal=False)
    for p_, w, c in zip(pos, g["width90"], g["cov90"]):
        ax.text(p_, w + 0.6, f"{w:.0f}", ha="center", va="bottom", color=INK, fontsize=13, fontweight="semibold")
        ax.text(p_, 1.0, f"{100 * c:.0f}%", ha="center", va="bottom", color="#ffffff", fontsize=11, fontweight="medium", zorder=5)
    ax.set_ylabel("Width of 90% interval (mmHg)"); ax.set_xlabel("Age of the reading (at least)")
    save(fig, out, "s_width")
    # (b) stated chance of hypotension against how often it is true
    fig, ax = plt.subplots(figsize=(4.0, 3.5)); fig.subplots_adjust(left=0.2, right=0.96, top=0.95, bottom=0.19); quiet(ax, grid="both")
    r = np.array(d["reliab_all"])
    ax.plot([0, 100], [0, 100], color=C["hold"], linewidth=1.3, zorder=2)
    ax.errorbar(100 * r[:, 0], 100 * r[:, 1], yerr=196 * r[:, 3], fmt="none", ecolor=C["pair"], elinewidth=1.5, zorder=3)
    ax.plot(100 * r[:, 0], 100 * r[:, 1], linestyle="none", marker="o", markersize=9, markerfacecolor=C["pair"], markeredgecolor=SURFACE,
            markeredgewidth=1.7, zorder=4)
    ax.set_xlim(-4, 104); ax.set_ylim(-4, 104); ax.set_xticks(range(0, 101, 25)); ax.set_yticks(range(0, 101, 25))
    ax.set_xlabel("Stated chance that MAP < 65 (%)"); ax.set_ylabel("How often true (%)")
    ax.annotate("perfect", (72, 72), xytext=(80, 52), color=INK2, fontsize=11.5, arrowprops=dict(arrowstyle="-", color=C["hold"], lw=1))
    save(fig, out, "s_reliab")
    # (c) coverage with the patient's own and with another patient's reading
    fig, ax = plt.subplots(figsize=(4.5, 3.5)); fig.subplots_adjust(left=0.16, right=0.97, top=0.95, bottom=0.19); quiet(ax)
    groups = (("Trained on\ncorrect readings", g["fixed"]["cov90"], g["other"]["cov90"]), ("Trained with 15%\nwrong readings", gr["fixed"]["cov90"], gr["other"]["cov90"]))
    ax.set_xlim(-0.6, 1.6); ax.set_ylim(0, 108); ax.set_xticks([0, 1]); ax.set_xticklabels([x[0] for x in groups], color=INK)
    ax.axhline(90, color=INK2, linewidth=1, zorder=2); ax.text(1.58, 91.5, "aim: 90%", ha="right", va="bottom", color=INK2, fontsize=11.5)
    off = 0.19
    rounded_bars(ax, [0 - off, 1 - off], [100 * groups[0][1], 100 * groups[1][1]], [C["pair"]] * 2, thick_px=30, horizontal=False)
    rounded_bars(ax, [0 + off, 1 + off], [100 * groups[0][2], 100 * groups[1][2]], [C["num"]] * 2, thick_px=30, horizontal=False)
    for j, (_, a_, b_) in enumerate(groups):
        ax.text(j - off, 100 * a_ + 1.5, f"{100 * a_:.0f}", ha="center", va="bottom", color=INK, fontsize=13, fontweight="semibold")
        ax.text(j + off, 100 * b_ + 1.5, f"{100 * b_:.0f}", ha="center", va="bottom", color=INK, fontsize=13, fontweight="semibold")
    ax.set_ylabel("Truth inside 90% interval (%)")
    save(fig, out, "s_wrong")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True); p.add_argument("--data2", required=True)
    p.add_argument("--shape", required=True); p.add_argument("--out", required=True)
    a = p.parse_args()
    d, d2 = json.loads(Path(a.data).read_text()), json.loads(Path(a.data2).read_text())
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    c = d2["ceiling"]
    hbars(out, "s_ceiling", [("No signal (constant)", d2["constant_20k"]["map"], C["hold"]),
                             ("Regression U-Net", c["b1_s15k"]["map"], C["pair"]),
                             ("Diffusion", c["m1_s15k"]["map"], C["pair"]),
                             ("Flow matching", c["m1_linear_s15k"]["map"], C["pair"]),
                             ("Diffusion + PPG foundation encoder", c["m2_lora_s15k"]["map"], C["pair"]),
                             ("One masked model for 3 signals", c["g1"]["map"], C["pair"]),
                             ("  the same, given PPG and ECG", c["g1_ecg"]["map"], C["pair"])],
          xmax=13, xlabel="MAP error (mmHg), PPG alone", size=(7.6, 3.9), left=0.44)
    age_panel(d, out, "stale", ("hold", "blind", "diff", "num", "pair"), "s_age_clean")
    age_panel(d, out, "noise", ("hold", "blind", "diff", "num", "pair", "robust"), "s_age_noise")
    waves(Path(a.shape), out)
    sb, sm = d["shape"]["b1_s15k"], d["shape"]["m1_s15k"]; tr = sm["truth"]
    hbars(out, "s_notch", [("True waveform", 100 * tr["notch_rate_mean"], C["truth"]), ("Regression", 100 * sb["views"]["single"]["notch_rate"], C["num"]),
                           ("Mean of 19 draws", 100 * sm["views"]["mean"]["notch_rate"], C["hold"]),
                           ("One diffusion draw", 100 * sm["views"]["single"]["notch_rate"], C["pair"])],
          xmax=75, xlabel=None, size=(5.0, 1.75), left=0.4, fmt="{:.0f}%", thick=15)
    hbars(out, "s_detail", [("True waveform", 100.0, C["truth"]), ("Regression", 100 * sb["views"]["single"]["hf_ratio"], C["num"]),
                            ("Mean of 19 draws", 100 * sm["views"]["mean"]["hf_ratio"], C["hold"]),
                            ("One diffusion draw", 100 * sm["views"]["single"]["hf_ratio"], C["pair"])],
          xmax=122, xlabel=None, size=(5.0, 1.75), left=0.4, fmt="{:.0f}%", thick=15)
    uncertainty(d, out)
    r = d["recuff"]["30"]["frac"]["0.2"]["hold"]
    hbars(out, "s_recuff", [("No new readings", r["none"][0], C["hold"]), ("New reading for a random 20%", r["random"][0], C["hold"]),
                            ("20% picked by subtraction baseline", r["diff"][0], C["hold"]), ("20% picked by the model", r["model"][0], C["pair"]),
                            ("Best possible 20%", r["best"][0], C["hold"])],
          xmax=10, xlabel="MAP error on the screen (mmHg)", size=(6.6, 2.9), left=0.5)
    A = d2["aami"]
    hbars(out, "s_aami", [("PPG now, no reading", A["no_reading"]["mae"][0], C["hold"]), ("Hold the reading (no model)", A["hold"]["mae"][0], C["hold"]),
                          ("Model: reading as numbers", A["num"]["mae"][0], C["hold"]), ("Subtraction baseline", A["diff"]["mae"][0], C["hold"]),
                          ("Model: reading with its PPG", A["pair"]["mae"][0], C["pair"]), ("Model: three readings with PPG", A["pair3"]["mae"][0], C["pair"])],
          xmax=36, xlabel="SBP error (mmHg)", size=(6.6, 3.4), left=0.44,
          band=(17.7, 19.8, "published range"))
    print("slide figures written to", out)


if __name__ == "__main__":
    main()
