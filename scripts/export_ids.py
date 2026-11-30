"""Copy what the tools on the Mac need from one split of the data folder, and check the patient names.

    python scripts/export_ids.py --root $DATA --split aami --out results/ids/aami

The data folder is only visible inside a job, so the analysis scripts (staleness_table.py,
steps_compare.py, refgen_table.py) read patient codes from results/ids/<split>/meta.npz. This copies
meta.npz and, when they exist, targets.npy, pool.npy and seg.npy. No waveforms are copied.

It also prints two checks:
  - every array of the split with its shape, so a merge that wrote too few rows shows up;
  - how the patient names of each split are written (digits shown as 9) and how many patients of
    --split share a NUMBER with a patient of train, val or test. scripts/merge_splits.py compares
    patient codes, which come from the names as written; if two files wrote the same patient as
    p000123 and p123, that comparison would miss it and this one would not.
Last line: IDS_OK.
"""
import argparse
import json
import re
import shutil
import sys
from collections import Counter
from pathlib import Path

import numpy as np


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True)
    p.add_argument("--split", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--others", nargs="+", default=["train", "val", "test"])
    a = p.parse_args()
    root, out = Path(a.root), Path(a.out)
    d = root / a.split
    out.mkdir(parents=True, exist_ok=True)

    meta = np.load(d / "meta.npz")
    n = len(meta["subj"])
    print(f"[{a.split}] {n} rows, {len(np.unique(meta['subj']))} patients; meta.npz holds {', '.join(meta.files)}")
    for f in sorted(d.glob("*.npy")):
        arr = np.load(f, mmap_mode="r")
        print(f"  {f.name}: shape {arr.shape}, {f.stat().st_size} bytes" + ("" if arr.shape[0] == n else "   ROWS DIFFER FROM meta.npz"))
        if arr.shape[0] != n:
            sys.exit("a file of the split has another number of rows than meta.npz")
    for name in ("meta.npz", "targets.npy", "pool.npy", "seg.npy"):
        if (d / name).exists():
            shutil.copyfile(d / name, out / name)
            print(f"  copied {name}")

    table = json.loads((root / "subjects.json").read_text())             # name -> code
    name_of = {code: name for name, code in table.items()}
    number = lambda name: int(re.sub(r"\D", "", name) or -1)
    shape = lambda name: re.sub(r"\d", "9", name)
    codes = meta["subj"]
    if (d / "targets.npy").exists():
        codes = codes[np.load(d / "targets.npy").astype(bool)]
    mine = [name_of[int(c)] for c in np.unique(codes)]
    print(f"  subjects.json: {len(table)} names. {a.split} target patients: {len(mine)}, written as {dict(Counter(shape(x) for x in mine))}")
    for other in a.others:
        f = root / other / "meta.npz"
        if not f.exists():
            continue
        theirs = [name_of[int(c)] for c in np.unique(np.load(f)["subj"])]
        same_name = len(set(mine) & set(theirs))
        same_number = len({number(x) for x in mine} & {number(x) for x in theirs})
        print(f"  split '{other}': {len(theirs)} patients, written as {dict(Counter(shape(x) for x in theirs))}; "
              f"shared with {a.split} by name {same_name}, by number {same_number}")
    print(f"IDS_OK {out}")


if __name__ == "__main__":
    main()
