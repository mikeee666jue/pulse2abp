"""Join two prepared splits into one, for a test set that comes with its own calibration set.

PulseDB ships such a pair: VitalDB_AAMI_Test_Subset holds a few segments per patient, chosen so that the
pressures cover the ranges the device standard (AAMI / ISO 81060-2) asks for, and VitalDB_AAMI_Cal_Subset
holds other segments of the same patients, meant for calibration. After scripts/prep_pulsedb.py has
written each as a split of the data folder:

    python scripts/merge_splits.py --root $DATA --pool aami_cal --targets aami_test --out aami

writes the split `aami`: the pool rows followed by the target rows, with two extra files that
p2a.refcal.RefDataset reads:

    targets.npy   True for the rows that are evaluated (the test subset)
    pool.npy      True for the rows a reference may be taken from (the calibration subset)

seg.npy, demo.npy and ecg.npy are carried over when both parts have them, so run
scripts/add_segment_order.py on the two parts first if readings from the past are wanted, then merge
again with --force. A pool row whose waveform is identical to a target row of the same patient is taken
out of the pool, so that a target is never calibrated with itself.

The script prints what a reader needs before trusting the split: rows and patients of each part, how many
target patients have calibration rows, and how many target patients also occur in the other splits of
the folder (train and val must be 0 for a test on unseen patients). Last line: MERGE_OK.
"""
import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True)
    p.add_argument("--pool", required=True, help="split whose rows may serve as references")
    p.add_argument("--targets", required=True, help="split whose rows are evaluated")
    p.add_argument("--out", required=True)
    p.add_argument("--force", action="store_true", help="overwrite an existing --out split")
    a = p.parse_args()
    root = Path(a.root)
    dp, dt, do = root / a.pool, root / a.targets, root / a.out
    if (do / "meta.npz").exists() and not a.force:
        sys.exit(f"{do} exists; use --force to write it again")
    mp, mt = np.load(dp / "meta.npz"), np.load(dt / "meta.npz")
    n_p, n_t = len(mp["subj"]), len(mt["subj"])
    do.mkdir(parents=True, exist_ok=True)

    meta = {k: np.concatenate([mp[k], mt[k]]) for k in mp.files if k in mt.files}
    np.savez(do / "meta.npz", **meta)
    carried = []
    for name in ("ppg.npy", "abp.npy", "ecg.npy", "seg.npy", "demo.npy"):
        if (dp / name).exists() and (dt / name).exists():
            np.save(do / name, np.concatenate([np.load(dp / name, mmap_mode="r"), np.load(dt / name, mmap_mode="r")]))
            carried.append(name)
        elif name in ("ppg.npy", "abp.npy"):
            sys.exit(f"{name} is missing in one of the parts")
        elif (do / name).exists():
            (do / name).unlink()                       # left from an earlier merge; the parts no longer both have it
    targets = np.concatenate([np.zeros(n_p, bool), np.ones(n_t, bool)])
    pool = ~targets

    # a target must not be calibrated with itself: drop pool rows identical to a target row of the same patient
    abp = np.load(do / "abp.npy", mmap_mode="r")
    subj = meta["subj"]
    key = lambda i: (int(subj[i]), hashlib.sha1(np.ascontiguousarray(abp[i]).tobytes()).digest())
    seen = {key(i) for i in np.flatnonzero(targets)}
    t_subj = set(subj[targets].tolist())
    dup = np.array([i for i in np.flatnonzero(pool) if int(subj[i]) in t_subj and key(i) in seen], dtype=np.int64)
    pool[dup] = False
    np.save(do / "targets.npy", targets)
    np.save(do / "pool.npy", pool)

    ps, ts = np.unique(subj[pool]), np.unique(subj[targets])
    per = np.array([(subj[pool] == s).sum() for s in ts])
    print(f"[{a.out}] {n_p} pool rows of {len(np.unique(mp['subj']))} patients + {n_t} target rows of {len(ts)} patients; carried over: {', '.join(carried)}")
    print(f"  pool rows identical to a target row (taken out of the pool): {len(dup)}")
    print(f"  target patients with calibration rows: {int((per > 0).sum())} of {len(ts)}; "
          f"calibration rows per target patient: median {int(np.median(per))}, min {int(per.min())}, max {int(per.max())}; "
          f"pool patients that are not target patients: {len(np.setdiff1d(ps, ts))}")
    bp = meta["bp"]
    for name, m in (("targets", targets), ("pool", pool)):
        print(f"  {name}: SBP mean {bp[m, 0].mean():.1f} (SD {bp[m, 0].std():.1f}), DBP {bp[m, 1].mean():.1f} ({bp[m, 1].std():.1f}), "
              f"MAP {bp[m, 2].mean():.1f} ({bp[m, 2].std():.1f}); SBP >= 160: {100 * (bp[m, 0] >= 160).mean():.1f}%, "
              f"SBP <= 100: {100 * (bp[m, 0] <= 100).mean():.1f}%, MAP < 65: {100 * (bp[m, 2] < 65).mean():.1f}%")
    for other in ("train", "val", "test"):
        f = root / other / "meta.npz"
        if f.exists() and other not in (a.pool, a.targets, a.out):
            os_ = np.unique(np.load(f)["subj"])
            print(f"  target patients that also occur in split '{other}': {len(np.intersect1d(ts, os_))} of {len(ts)}")
    if "seg.npy" in carried:
        seg = np.load(do / "seg.npy")
        earlier = np.array([((subj[pool] == subj[i]) & (seg[pool] < seg[i])).sum() for i in np.flatnonzero(targets)])
        print(f"  targets with at least one earlier calibration row: {int((earlier > 0).sum())} of {n_t}")
    print(f"MERGE_OK {do}")


if __name__ == "__main__":
    main()
