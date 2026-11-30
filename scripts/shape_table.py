"""One table of the waveform shape scores written by scripts/evaluate_shape.py, and paired differences.

    python scripts/shape_table.py --names b1_s15k m1_s15k g1_twin g1 m3_s15k r1_num r1_ppg p1_num_g30 p1_ppg_g30
    python scripts/shape_table.py --names b1_s15k m1_s15k --pairs b1_s15k/m1_s15k g1_twin/g1 --data results/ids

The table has a row per model and view: `single` (single draws, or the one output of a regression model)
and, for a generator, `mean` (the average of its draws). The numbers are read from results/shape/<name>.json.

--pairs A/B prints "A minus B" for the `single` view of both, on the segments the two files share: the
difference of the medians over segments of tmpl_rmse, upslope_ratio, hf_ratio and pp_ratio (the statistic
the table shows), with a 95% interval from a bootstrap over patients. Write A:mean or B:mean to use the
mean view of that model instead, for example b1_s15k/m1_s15k:mean. Needs the .npz files and --data.

For a generator the table's `single` row is the average over the scored draws of each draw's median,
while the saved per-segment `single_*` arrays hold each segment's average over those draws; a ratio
averaged over draws is skewed upwards, so the median of that array is a little higher than the table's
number. The view `first` avoids this: it is the first draw alone, recomputed from the saved features,
and its median is one draw's median. Use A/B:first to compare a regression model with one draw.
"""
import argparse
import json
from pathlib import Path

import numpy as np

COLS = ("tmpl_rmse", "upslope_ratio", "hf_ratio", "pp_ratio", "notch_rate", "notch_kept", "ppv_corr", "frechet")
PAIRED = ("tmpl_rmse", "upslope_ratio", "hf_ratio", "pp_ratio")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", default="results/shape")
    p.add_argument("--names", nargs="+", required=True)
    p.add_argument("--pairs", nargs="*", default=[], help="A/B, each optionally with :mean, for example b1_s15k/m1_s15k or b1_s15k/m1_s15k:mean")
    p.add_argument("--data", default=None, help="patient ids are read from <data>/<split>/meta.npz (for --pairs)")
    p.add_argument("--split", default="test")
    p.add_argument("--boot", type=int, default=1000)
    a = p.parse_args()
    R = Path(a.results)

    print(f"{'model':<20} {'view':<7} {'n':>5} " + " ".join(f"{c:>13}" for c in COLS) + f" {'SBP/DBP/MAP MAE':>20}")
    for name in a.names:
        d = json.loads((R / f"{name}.json").read_text())
        num = " / ".join(f"{d['numbers'][q]['mae']:.2f}" for q in ("sbp", "dbp", "map"))
        for view, s in d["views"].items():
            print(f"{name:<20} {view:<7} {d['n']:5d} " + " ".join(f"{s[c]:13.3f}" for c in COLS) + f" {num:>20}")
        t, g = d["truth"], d["ppg"]
        print(f"{'':<20} truth: notch in {t['notch_rate_mean']:.3f} of beats, share of power above 5 Hz {t['hf']:.4f}, "
              f"median PPV {t['ppv']:.1f}%, Frechet floor {t['frechet_floor']:.4f}; "
              f"PPG amplitude variation vs true PPV, rank correlation {g['amp_variation_vs_true_ppv_corr']:.3f}")

    if not a.pairs:
        return
    assert a.data, "--pairs needs --data"
    subj_all = np.load(Path(a.data) / a.split / "meta.npz")["subj"]
    rng = np.random.default_rng(0)

    def side(spec):
        name, _, view = spec.partition(":")
        z = np.load(R / f"{name}.npz")
        view = view or "single"
        if view != "first":
            return name, view, {key: z[f"{view}_{key}"].astype(float) for key in PAIRED}, z["idx"]
        names = [str(s) for s in z["scalars"]]
        ratio = lambda c: z["single_feat"][:, names.index(c)].astype(float) / z["truth_feat"][:, names.index(c)].astype(float)
        d = z["single_tmpl"].astype(float) - z["truth_tmpl"].astype(float)
        with np.errstate(divide="ignore", invalid="ignore"):
            vals = dict(tmpl_rmse=np.sqrt((d ** 2).mean(1)), upslope_ratio=ratio("upslope_n"), hf_ratio=ratio("hf"), pp_ratio=ratio("pp"))
        return name, view, vals, z["idx"]

    print(f"\nA minus B: difference of the medians over segments, 95% interval from a bootstrap over patients ({a.boot} resamples)")
    for pair in a.pairs:
        (na, va, za, xa), (nb, vb, zb, xb) = (side(s) for s in pair.split("/"))
        common, ia, ib = np.intersect1d(xa, xb, return_indices=True)
        s = np.unique(subj_all[common], return_inverse=True)[1]
        members = [np.flatnonzero(s == u) for u in range(s.max() + 1)]
        picks = [np.concatenate([members[j] for j in rng.integers(len(members), size=len(members))]) for _ in range(a.boot)]
        print(f"{na} ({va}) minus {nb} ({vb}): {len(common)} segments, {len(members)} patients")
        for key in PAIRED:
            x, y = za[key][ia], zb[key][ib]
            stat = lambda i: np.nanmedian(x[i]) - np.nanmedian(y[i])
            lo, hi = np.percentile([stat(i) for i in picks], [2.5, 97.5])
            print(f"   {key:<14} {np.nanmedian(x):.3f} against {np.nanmedian(y):.3f}:  {stat(np.arange(len(common))):+.3f} [{lo:+.3f}, {hi:+.3f}]")


if __name__ == "__main__":
    main()
