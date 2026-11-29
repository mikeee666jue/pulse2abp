"""Do neighbouring PulseDB segments share samples?  Needs seg.npy (scripts/add_segment_order.py).

    python scripts/segment_overlap.py --data $DATA --split test

Stage 3 treats one step of the recording order as a separate 10-s segment. If two segments that are
neighbours in the recording overlapped in time, the end of one would repeat as the start of the next.
For pairs of segments g steps apart (g = 1, 2, 3) this script slides the later ABP over the earlier one
and reports the best match: the shift, and the mean absolute difference at that shift, in mmHg. ABP is
used because it is stored in mmHg; the PPG is rescaled per segment. A shared stretch shows as a
difference near zero at one shift for most pairs. Without overlap the best difference stays at several
mmHg, as it does for pairs far apart, which are printed for comparison.
"""
import argparse
from pathlib import Path

import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--data", required=True)
p.add_argument("--split", default="test")
p.add_argument("--pairs", type=int, default=300)
p.add_argument("--min-shared", type=int, default=125, help="shortest shared stretch tried, in samples (125 = 1 s)")
a = p.parse_args()

d = Path(a.data) / a.split
seg = np.load(d / "seg.npy").astype(np.int64)
subj = np.load(d / "meta.npz")["subj"]
abp = np.load(d / "abp.npy", mmap_mode="r")
n = abp.shape[1]
rng = np.random.default_rng(0)
key = {(int(s), int(g)): i for i, (s, g) in enumerate(zip(subj, seg))}


def best(i, j):
    """Smallest mean |x_i[s:] - x_j[:n-s]| over shifts s that leave at least --min-shared samples."""
    x, y = np.asarray(abp[i], dtype=np.float64), np.asarray(abp[j], dtype=np.float64)
    out = (np.inf, -1)
    for s in range(0, n - a.min_shared + 1):
        v = np.abs(x[s:] - y[:n - s]).mean()
        if v < out[0]:
            out = (v, s)
    return out


print(f"[{a.split}] {len(seg)} segments; ABP best match when the later segment is slid over the earlier one")
for gap in (1, 2, 3, 50):
    pairs = [(i, key[(int(s), int(g) + gap)]) for i, (s, g) in enumerate(zip(subj, seg)) if (int(s), int(g) + gap) in key]
    pick = [pairs[k] for k in rng.choice(len(pairs), size=min(a.pairs, len(pairs)), replace=False)]
    res = np.array([best(i, j) for i, j in pick])
    diff, shift = res[:, 0], res[:, 1].astype(int)
    common = np.bincount(shift).argmax()
    print(f"  {gap:3d} steps apart: {len(pick)} pairs; best difference median {np.median(diff):.2f} mmHg, "
          f"10th percentile {np.percentile(diff, 10):.2f}; pairs under 0.5 mmHg: {100 * (diff < 0.5).mean():.0f}%; "
          f"most common best shift {common} samples ({100 * (shift == common).mean():.0f}% of pairs)")
print("OVERLAP_CHECK_DONE")
