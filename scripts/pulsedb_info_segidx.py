"""Rebuild the subset row order from a PulseDB Info file (as Generate_Subset.m does) and compare with our meta.npz.

Generate_Subset: for each subject in sorted(unique(Subj_Name)), the Info rows of that subject in Info order.
Prints whether per-subject segment counts and their order match, and how SegIDX is distributed.

    python scripts/pulsedb_info_segidx.py ext/pulsedb_info/VitalDB_CalFree_Test_Info.mat \
        results/ids/test/meta.npz results/ids/test/seg_idx.npz

SegIDX is the segment's index in the subject's PulseDB segment file (recording order), not a time.
Needs h5py. Info files: Box/Google Drive/OneDrive links in PulseDB's Supplementary_Info_Files guide.
"""
import sys
import h5py
import numpy as np

info_path, meta_path = sys.argv[1], sys.argv[2]
with h5py.File(info_path, "r") as f:
    g = f[[k for k in f if k != "#refs#"][0]]
    names = np.array(["".join(chr(c) for c in np.asarray(f[r][()]).reshape(-1)) for r in g["Subj_Name"][()].reshape(-1)])
    seg = np.array([float(np.asarray(f[r][()]).reshape(-1)[0]) for r in g["Subj_SegIDX"][()].reshape(-1)])
    sbp = np.array([float(np.asarray(f[r][()]).reshape(-1)[0]) for r in g["Seg_SBP"][()].reshape(-1)])

order = np.concatenate([np.where(names == s)[0] for s in sorted(set(names))])  # subset row -> info row
n_sub, seg_sub = names[order], seg[order]
print(f"rows {len(names)}, subjects {len(set(names))}, SegIDX range {seg.min():.0f}..{seg.max():.0f}")

subj = np.load(meta_path)["subj"]
print("rows match:", len(subj) == len(names))
# same grouping? subject boundaries in our meta vs rebuilt order
b_ours = np.flatnonzero(np.diff(subj)) + 1
b_info = np.flatnonzero(n_sub[1:] != n_sub[:-1]) + 1
print("subject boundaries identical:", np.array_equal(b_ours, b_info))

# within each subject: is Info order already sorted by SegIDX? how far apart are indices?
sorted_frac, spans, steps = [], [], []
for s in sorted(set(names)):
    k = seg_sub[n_sub == s]
    sorted_frac.append(np.all(np.diff(k) > 0))
    spans.append(k.max() - k.min())
    steps.extend(np.diff(np.sort(k)))
steps = np.array(steps)
print(f"subjects whose rows are in SegIDX order: {np.mean(sorted_frac):.2f}")
print(f"segments per subject: median {np.median(np.bincount(np.unique(n_sub, return_inverse=True)[1])):.0f}")
print(f"SegIDX span per subject: median {np.median(spans):.0f}, max {np.max(spans):.0f}")
print(f"gap between consecutive selected SegIDX: median {np.median(steps):.0f}, p10 {np.percentile(steps,10):.0f}, p90 {np.percentile(steps,90):.0f}, share ==1 {np.mean(steps==1):.3f}")
np.savez(sys.argv[3], seg_idx=seg_sub.astype(np.int32), sbp_info=sbp[order], name=n_sub)
print("saved", sys.argv[3])
