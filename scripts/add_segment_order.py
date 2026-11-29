"""Add the recording order and the patient data of PulseDB to a prepared data folder.

PulseDB's subset files hold each patient's segments in shuffled order. Its Info files list, for every
row, the segment's index in the patient's recording (Subj_SegIDX) and the patient's age, sex, height,
weight and BMI. This script rebuilds the row order of the subset from the Info file (as PulseDB's
Generate_Subsets.m does), checks it against a split written by scripts/prep_pulsedb.py, and writes

    <root>/<split>/seg.npy     int32 (N,)      position of each segment in its patient's recording
    <root>/<split>/demo.npy    float32 (N, 5)  age (years), sex (1 = male, 0 = female), height (cm), weight (kg), BMI

    python scripts/add_segment_order.py --info ext/pulsedb_info/VitalDB_Train_Info.mat --root $DATA --splits train val
    python scripts/add_segment_order.py --info ext/pulsedb_info/VitalDB_CalFree_Test_Info.mat --root $DATA --splits test

Nothing is written for a split unless all three checks pass for it: the number of rows, the patient
code of every row, and the source's own SBP and DBP labels of every row (stored by prep_pulsedb.py in
meta.npz) against the Info file. One step of seg is one kept 10-s segment; PulseDB removed bad
segments, so seg differences give a lower bound on elapsed time, not the time itself.
Info files: the download links are in the Supplementary_Info_Files guide of the PulseDB repository.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np


def read_info(path):
    """Columns of an Info file (MATLAB v7.3: every cell is its own small dataset)."""
    import h5py
    with h5py.File(path, "r") as f:
        g = f[[k for k in f if k != "#refs#"][0]]

        def col(name, text=False):
            refs = g[name][()].reshape(-1)
            if text:
                return np.array(["".join(chr(c) for c in np.asarray(f[r][()]).reshape(-1)) for r in refs])
            return np.array([float(np.asarray(f[r][()]).reshape(-1)[0]) for r in refs])

        out = dict(name=col("Subj_Name", text=True), seg=col("Subj_SegIDX"), sbp=col("Seg_SBP"), dbp=col("Seg_DBP"),
                   age=col("Subj_Age"), height=col("Subj_Height"), weight=col("Subj_Weight"), bmi=col("Subj_BMI"))
        out["male"] = (col("Subj_Gender") == ord("M")).astype(np.float64)
    return out


def subset_order(names):
    """Row order of the subset file: patients in sorted order, each patient's rows in Info order."""
    names = np.asarray(names)
    return np.concatenate([np.flatnonzero(names == s) for s in sorted(set(names.tolist()))])


def align(info, table, meta, tol=0.01):
    """Rows of the Info file (in subset order) that belong to this split, or raise ValueError."""
    order = subset_order(info["name"])
    code = np.array([table.get(str(nm), -1) for nm in info["name"][order]], dtype=np.int64)
    rows = order[np.isin(code, np.unique(meta["subj"]))]
    if len(rows) != len(meta["subj"]):
        raise ValueError(f"row count differs: Info has {len(rows)} rows for these patients, the split has {len(meta['subj'])}")
    code = np.array([table[str(nm)] for nm in info["name"][rows]], dtype=np.int64)
    if not np.array_equal(code, meta["subj"]):
        raise ValueError(f"patient codes differ in {int((code != meta['subj']).sum())} rows")
    for key, lbl in (("sbp", "sbp_lbl"), ("dbp", "dbp_lbl")):
        if not np.isfinite(meta[lbl]).all():
            raise ValueError(f"meta.npz has no {lbl}: this split was not written from a PulseDB subset file")
        worst = float(np.abs(info[key][rows] - meta[lbl]).max())
        if worst > tol:
            raise ValueError(f"{key.upper()} labels differ (largest difference {worst:.3f} mmHg): the row order does not match")
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--info", required=True)
    p.add_argument("--root", required=True)
    p.add_argument("--splits", nargs="+", required=True)
    a = p.parse_args()
    root = Path(a.root)
    table = json.loads((root / "subjects.json").read_text())
    info = read_info(a.info)
    print(f"Info file: {len(info['name'])} rows, {len(set(info['name'].tolist()))} patients", flush=True)
    failed = False
    for split in a.splits:
        meta = np.load(root / split / "meta.npz")
        try:
            rows = align(info, table, meta)
        except ValueError as e:
            print(f"[{split}] NOT WRITTEN: {e}")
            failed = True
            continue
        seg = info["seg"][rows].astype(np.int32)
        demo = np.stack([info[k][rows] for k in ("age", "male", "height", "weight", "bmi")], axis=1).astype(np.float32)
        np.save(root / split / "seg.npy", seg)
        np.save(root / split / "demo.npy", demo)
        # adjacent segments of a recording should have nearly the same pressure; a shuffled order would not
        bp, subj = meta["bp"][:, 2], meta["subj"]
        o = np.lexsort((seg, subj))
        same = (subj[o][1:] == subj[o][:-1]) & (np.diff(seg[o]) == 1)
        near = float(np.abs(np.diff(bp[o]))[same].mean()) if same.any() else float("nan")
        o2 = np.lexsort((np.random.default_rng(0).random(len(seg)), subj))      # each patient's rows in random order
        rnd = float(np.abs(np.diff(bp[o2]))[subj[o2][1:] == subj[o2][:-1]].mean())
        per = np.array([seg[subj == s].max() for s in np.unique(subj)])
        print(f"[{split}] written: {len(seg)} rows, {len(np.unique(subj))} patients; labels and patient codes match. "
              f"Mean |MAP difference|: {near:.2f} mmHg between neighbours in the recording, {rnd:.2f} between random "
              f"segments of a patient. Largest segment index per patient: median {int(np.median(per))}. "
              f"Patient data missing in {100 * np.isnan(demo).any(1).mean():.1f}% of rows.")
    print("ORDER_FAILED" if failed else "ORDER_OK")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
