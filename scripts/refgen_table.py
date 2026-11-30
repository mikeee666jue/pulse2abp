"""Tables for the generative reference models, from the files written by slurm/evalref.sbatch with SET=gen.

    python scripts/refgen_table.py --data results/ids
    python scripts/refgen_table.py --data results/ids --runs p1_ppg_gen p1_ppg_gen_robust --reg p1_ppg p1_ppg_robust

Needs no GPU. --runs are the generators (the first is the reference for "second minus first"), --reg the
regression model each one is compared with at every age of the reading (same order as --runs).

Part 1 prints, from each .json, four numbers for MAP and SBP:
`mae` (error of the mean of the draws), `crps`, `cov90` and `width90`, by age of the reading, on the
Stage 1 test (fixed, far, other) and for the variants of a 30-segment-old reading.

Part 2 prints paired differences from the saved draws (.npz) with a 95% interval from a bootstrap over
patients. Per segment: absolute error of the mean of the draws, CRPS, hit (truth inside the central 90%
interval, the same order statistics as p2a.metrics.coverage), width of that interval, and the SD of the
draws. Two files are compared on the segments both have, so an age-against-age row uses fewer segments
than either file. Last, the rank correlation between a segment's draw SD and its absolute error.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from p2a.metrics import crps  # noqa: E402

Q = (("MAP", "map", 2), ("SBP", "sbp", 0))
AGES = (1, 6, 30, 60, 240)
VARIANTS = (("past_g30", "as trained"), ("past_g30_noise8", "8 mmHg error"), ("past_g30_numbers", "reading alone"), ("past_g30_blind", "no reading"))
STAGE1 = ("fixed", "far", "other")
ALL = ("mae", "crps", "cov", "width", "sd")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", default="results/refcal")
    p.add_argument("--runs", nargs="+", default=["p1_ppg_gen", "p1_ppg_gen_robust"])
    p.add_argument("--reg", nargs="+", default=["p1_ppg", "p1_ppg_robust"])
    p.add_argument("--data", required=True, help="patient ids are read from <data>/<split>/meta.npz")
    p.add_argument("--split", default="test")
    p.add_argument("--boot", type=int, default=1000)
    a = p.parse_args()
    R = Path(a.results)
    subj_all = np.load(Path(a.data) / a.split / "meta.npz")["subj"]
    rng = np.random.default_rng(0)
    cache = {}

    def js(run, name):
        f = R / run / f"{name}.json"
        return json.loads(f.read_text()) if f.exists() else None

    def four(run, name, key):
        d = js(run, name)
        if d is None:
            return f"{'not run':^27}"
        m = d["metrics"][key]
        return f"{m['mae']:6.2f} {m['crps']:6.2f} {m['cov90']:6.3f} {m['width90']:6.1f}"

    def load(run, name, q):
        if (run, name, q) not in cache:
            f = R / run / f"{name}.npz"
            if not f.exists():
                cache[run, name, q] = None
            else:
                z = np.load(f)
                s, y = z["samples"][:, :, q].astype(float), z["truth"][:, q].astype(float)
                d = dict(idx=z["idx"], mae=np.abs(s.mean(1) - y))
                k = s.shape[1]
                if k > 1:
                    r = max(1, int(round(0.05 * (k + 1))))
                    so = np.sort(s, axis=1)
                    lo, hi = so[:, r - 1], so[:, k - r]
                    d.update(crps=crps(s, y), cov=((y >= lo) & (y <= hi)).astype(float), width=hi - lo, sd=s.std(1, ddof=1))
                cache[run, name, q] = d
        return cache[run, name, q]

    def row(label, x, y, whats=ALL):
        """mean over segments of x minus y, on the segments both files have."""
        if x is None or y is None:
            print(f"  {label:<40} (a file is missing)")
            return
        common, ix, iy = np.intersect1d(x["idx"], y["idx"], return_indices=True)
        s = np.unique(subj_all[common], return_inverse=True)[1]
        n = s.max() + 1
        cnt = np.bincount(s, minlength=n)
        cells = []
        for w in whats:
            if w not in x or w not in y:
                continue
            d = x[w][ix] - y[w][iy]
            tot = np.bincount(s, weights=d, minlength=n)
            pick = rng.integers(n, size=(a.boot, n))
            lo, hi = np.percentile(tot[pick].sum(1) / cnt[pick].sum(1), [2.5, 97.5])
            f = "+.3f" if w == "cov" else "+.2f"
            cells.append(f"{w} {d.mean():{f}} [{lo:{f}}, {hi:{f}}]")
        print(f"  {label:<40} n={len(common):5d}  " + "   ".join(cells))

    for label, key, q in Q:
        print(f"\n################ {label} ################")
        print("\n1. By age of the reading: mae / crps / cov90 / width90")
        print(f"{'G':>4} {'n':>5} | {'hold':>6} " + " ".join(f"{r:>13}" for r in a.reg) + " | " + " | ".join(f"{g:^27}" for g in a.runs))
        for g in AGES:
            regs = [js(r, f"past_g{g}") for r in a.reg]
            first = next((d for d in regs if d), None)
            if first is None:
                print(f"{g:4d}   (no regression file)")
                continue
            print(f"{g:4d} {first['n']:5d} | {first['hold'][key]['mae']:6.2f} " + " ".join(f"{d['metrics'][key]['mae']:13.2f}" if d else f"{'not run':>13}" for d in regs)
                  + " | " + " | ".join(four(r, f"past_g{g}", key) for r in a.runs))
        print("\n2. Stage 1 test: mae / crps / cov90 / width90")
        for name in STAGE1:
            print(f"{name:>14} | " + " | ".join(four(r, name, key) for r in a.runs))
        print("\n3. Reading 30 segments old: mae / crps / cov90 / width90")
        for name, what in VARIANTS:
            print(f"{what:>14} | " + " | ".join(four(r, name, key) for r in a.runs))

        print("\nA. Generator minus its regression model, error of the mean of the draws")
        for run, reg in zip(a.runs, a.reg):
            for name in [f"past_g{g}" for g in AGES] + ["past_g30_noise8"] + list(STAGE1):
                row(f"{name}: {run} - {reg}", load(run, name, q), load(reg, name, q), ("mae",))
        if len(a.runs) > 1:
            for other in a.runs[1:]:
                print(f"\nB. {other} minus {a.runs[0]}")
                for name in [f"past_g{g}" for g in AGES] + [v for v, _ in VARIANTS[1:]] + list(STAGE1):
                    row(name, load(other, name, q), load(a.runs[0], name, q))
        for run in a.runs:
            print(f"\nC. {run}: one condition minus another, same model")
            pairs = [(f"past_g{AGES[i + 1]}", f"past_g{AGES[i]}") for i in range(len(AGES) - 1)] + [(f"past_g{AGES[-1]}", f"past_g{AGES[0]}")]
            pairs += [(v, "past_g30") for v, _ in VARIANTS[1:]] + [("other", "fixed"), ("far", "fixed")]
            for x, y in pairs:
                row(f"{x} - {y}", load(run, x, q), load(run, y, q))
            print("   rank correlation between a segment's draw SD and its absolute error: "
                  + "  ".join(f"{name} {spearmanr(d['sd'], d['mae'])[0]:.2f}" for name in ("past_g1", "past_g30", "past_g240", "fixed", "other", "far")
                              if (d := load(run, name, q)) is not None))


if __name__ == "__main__":
    sys.exit(main())
