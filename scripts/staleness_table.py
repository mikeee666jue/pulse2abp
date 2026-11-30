"""How fast does a reading go stale?  Tables from the files written by scripts/evaluate_ref.py --cal past.

    python scripts/staleness_table.py --data results/ids --runs r1_num r1_ppg
    python scripts/staleness_table.py --data results/ids --runs p3_ppg --refs 3
    python scripts/staleness_table.py --data results/ids --runs p1_ppg --against p1_num
    python scripts/staleness_table.py --data results/ids --runs p3_ppg --refs 3 --against p3_ppg --against-refs 1

For each run and each age G of the newest reading (in segments; one segment is at least 10 s) it reads

    results/refcal/<run>/past_g<G>.npz         the model given the reading(s)
    results/refcal/<run>/past_g<G>_blind.npz   the same segments, no reading given
    results/refcal/<run>/past_g<G>_hold.npz    the newest reading shown unchanged, no model

and prints the mean absolute error of each and the differences "model minus hold" and "model minus
blind" with a 95% interval from a bootstrap over patients. With --against it also prints "this run minus
that run" on the same segments; --against-refs says how many readings that run was given (default: as
many as --refs), so the last example above compares three readings with the newest one alone on the
same weights. Needs no GPU. --quantity is map (default), sbp or dbp.

--tag noise8 reads the files written with a cuff error instead (past_g<G>_noise8.npz and its _hold file,
which holds the same noisy reading); the blind column still comes from past_g<G>_blind.npz, because a
model that is given no reading does not depend on the reading's error.
    python scripts/staleness_table.py --data results/ids --runs p1_ppg --tag noise8 --against p1_num
"""
import argparse
import sys
from pathlib import Path

import numpy as np

Q = {"sbp": 0, "dbp": 1, "map": 2}
GAPS = (1, 3, 6, 15, 30, 60, 120, 240)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", default="results/refcal")
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--refs", type=int, default=1, help="files written with --refs N are named past_g<G>_r<N> (N > 1)")
    p.add_argument("--against", default=None, help="another run: adds 'run minus that run' on the same segments")
    p.add_argument("--against-refs", type=int, default=None, help="readings given to the --against run (default: --refs)")
    p.add_argument("--quantity", choices=list(Q), default="map")
    p.add_argument("--tag", default="", help="variant of the reading, e.g. noise8: files past_g<G>_<tag>.npz")
    p.add_argument("--data", required=True, help="patient ids are read from <data>/<split>/meta.npz")
    p.add_argument("--split", default="test")
    p.add_argument("--boot", type=int, default=1000)
    a = p.parse_args()
    q = Q[a.quantity]
    subj_all = np.load(Path(a.data) / a.split / "meta.npz")["subj"]
    suffix = "" if a.refs == 1 else f"_r{a.refs}"
    other_refs = a.refs if a.against_refs is None else a.against_refs
    other_suffix = "" if other_refs == 1 else f"_r{other_refs}"
    other_label = a.against if a.against is None or other_refs == a.refs else f"{a.against} ({other_refs})"
    tag = f"_{a.tag}" if a.tag else ""
    rng = np.random.default_rng(0)

    def err(run, name):
        f = Path(a.results) / run / f"{name}.npz"
        if not f.exists():
            return None
        z = np.load(f)
        return dict(idx=z["idx"], e=np.abs(z["samples"][:, :, q].astype(float).mean(1) - z["truth"][:, q]),
                    age=z["ref_age"][:, 0] if "ref_age" in z.files else None)

    def diff(x, y, idx):
        d = x - y
        s = np.unique(subj_all[idx], return_inverse=True)[1]
        n = s.max() + 1
        tot, cnt = np.bincount(s, weights=d, minlength=n), np.bincount(s, minlength=n)
        pick = rng.integers(n, size=(a.boot, n))
        lo, hi = np.percentile(tot[pick].sum(1) / cnt[pick].sum(1), [2.5, 97.5])
        return f"{d.mean():+.2f} [{lo:+.2f}, {hi:+.2f}]"

    for run in a.runs:
        head = (f"\n== {run}, {a.quantity.upper()} MAE in mmHg" + (f", {a.refs} readings" if a.refs > 1 else "")
                + (f", reading variant {a.tag}" if a.tag else ""))
        print(head)
        cols = f"{'age G':>6} {'n':>6} {'minutes':>8} | {'hold':>6} {'model':>6} {'blind':>6} | {'model minus hold':>24} | {'model minus blind':>24}"
        if a.against:
            cols += f" | {'minus ' + other_label:>24}"
        print(cols)
        for g in GAPS:
            m, b, h = err(run, f"past_g{g}{suffix}{tag}"), err(run, f"past_g{g}{suffix}_blind"), err(run, f"past_g{g}{suffix}{tag}_hold")
            if m is None or b is None or h is None:
                print(f"{g:6d}   (not run)")
                continue
            assert np.array_equal(m["idx"], b["idx"]) and np.array_equal(m["idx"], h["idx"]), (run, g)
            line = (f"{g:6d} {len(m['idx']):6d} {np.median(m['age']):8.1f} | {h['e'].mean():6.2f} {m['e'].mean():6.2f} {b['e'].mean():6.2f} | "
                    f"{diff(m['e'], h['e'], m['idx']):>24} | {diff(m['e'], b['e'], m['idx']):>24}")
            if a.against:
                o = err(a.against, f"past_g{g}{other_suffix}{tag}")
                if o is not None and np.array_equal(o["idx"], m["idx"]):
                    line += f" | {diff(m['e'], o['e'], m['idx']):>24}"
                else:
                    line += f" | {'(other run missing)':>24}"
            print(line)


if __name__ == "__main__":
    sys.exit(main())
