"""SegIDX distance between each test segment and its 'fixed' calibration partner (same rule as p2a/data.py).

    python scripts/partner_gap.py results/ids/test/meta.npz results/ids/test/seg_idx.npz

Reproduces PulseDataset._partner for pair='fixed', seed 0, and evaluate.py's seeded 7,200-segment subset;
keep it in step with p2a/data.py if that changes.
"""
import sys
import numpy as np

subj = np.load(sys.argv[1])["subj"].astype(np.int64)
seg = np.load(sys.argv[2])["seg_idx"].astype(np.int64)
n, seed = len(subj), 0
order = np.argsort(subj, kind="stable")
uniq, start = np.unique(subj[order], return_index=True)
start = np.append(start, n)
group_of = np.searchsorted(uniq, subj)
pos = np.empty(n, dtype=np.int64)
pos[order] = np.arange(n) - start[group_of[order]]

partner = np.full(n, -1)
for i in range(n):
    a, b = start[group_of[i]], start[group_of[i] + 1]
    if b - a < 2:
        continue
    r = int(np.random.default_rng([seed, i]).integers(b - a - 1))
    if r >= pos[i]:
        r += 1
    partner[i] = order[a + r]

eval_idx = np.sort(np.random.default_rng(seed).choice(n, 7200, replace=False))  # evaluate.py --n 7200
for label, idx in (("all 57,600", np.arange(n)), ("evaluated 7,200", eval_idx)):
    ok = idx[partner[idx] >= 0]
    gap = seg[partner[ok]] - seg[ok]          # >0: partner recorded later
    ag = np.abs(gap)
    print(f"{label}: |SegIDX gap| median {np.median(ag):.0f}, p10 {np.percentile(ag,10):.0f}, p90 {np.percentile(ag,90):.0f}; "
          f"gap<=1 {np.mean(ag<=1):.3f}, <=5 {np.mean(ag<=5):.3f}, <=30 {np.mean(ag<=30):.3f}; partner later {np.mean(gap>0):.3f}")
