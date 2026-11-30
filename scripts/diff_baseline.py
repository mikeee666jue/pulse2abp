"""A calibration baseline that needs no training: move the reading by how much a PPG-only model's
prediction changed between the reading and now.

    estimate = reading + f(PPG now) - f(PPG at the reading)

f is a model that sees the PPG alone (Stage 1: B1, or M1 with the mean of its draws). The reading fixes the
patient's level, the difference of the two predictions follows the change. It uses the same two inputs as
the Stage 3 pair model (the reading and the PPG recorded with it), so it is the baseline that model has
to beat; the Siamese networks in the calibration literature learn a version of this difference.

For every --like file (written by scripts/evaluate_ref.py) the script takes its segments, its references
and the readings the model was shown there (with their cuff error, if any), and writes a file of the same
name and format into results/refcal/<name>/, so scripts/steps_compare.py and
scripts/staleness_table.py --against <name> compare it with any Stage 3 run on the same segments.

    python scripts/diff_baseline.py --data $DATA --ckpt runs/b1_s15k/best.pt --name diff_b1 \\
        --like results/refcal/r1_ppg/fixed.npz results/refcal/p1_ppg/past_g*.npz

Files without a reading (those ending in _blind or _hold, or written with --cal none) are skipped.
With several references per segment the newest (first) one is used.
"""
import argparse
import json
import sys
from pathlib import Path as FsPath

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(FsPath(__file__).resolve().parents[1]))
from p2a.data import PulseDataset                                # noqa: E402
from p2a.evalcore import load_checkpoint, predict                # noqa: E402
from p2a.metrics import summarize                                # noqa: E402
from p2a.refcal import shown_reading                             # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--split", default="test")
    p.add_argument("--ckpt", required=True, help="a Stage 1 checkpoint that takes the PPG alone")
    p.add_argument("--like", nargs="+", required=True, help=".npz files written by scripts/evaluate_ref.py")
    p.add_argument("--name", required=True, help="output folder under --results")
    p.add_argument("--results", default="results/refcal")
    p.add_argument("--k", type=int, default=19)
    p.add_argument("--steps", type=int, default=50)
    p.add_argument("--bs", type=int, default=512)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    jobs = []
    for f in map(FsPath, a.like):
        if f.suffix != ".npz" or f.stem.endswith(("_blind", "_hold")):
            continue
        z = np.load(f)
        if "ref_idx" not in z.files or z["has_cal"].sum() == 0:
            continue
        if not (z["has_cal"] > 0).all():
            raise SystemExit(f"{f}: some segments have no reading; expected a file of segments that all have one")
        jobs.append((f, z))
    if not jobs:
        raise SystemExit("no usable --like file")
    rows = np.unique(np.concatenate([np.concatenate([z["idx"], z["ref_idx"][:, 0]]) for _, z in jobs]))
    assert rows.min() >= 0

    model, targs = load_checkpoint(a.ckpt, device)
    if targs.get("use_cal"):
        print("note: this checkpoint can take a reading; it is run without one here")
    ds = PulseDataset(a.data, a.split, pair="none")
    ds.index = rows
    res = predict(model, targs, DataLoader(ds, batch_size=a.bs, num_workers=a.workers), device,
                  k=a.k if targs["mode"] == "gen" else 1, steps=a.steps, with_cal=False, n_jobs=max(1, a.workers), seed=a.seed)
    assert np.array_equal(res["idx"], rows)
    f_of = res["samples"].mean(1).astype(np.float64)                 # (rows, 3): the PPG-only prediction
    pos = {int(r): j for j, r in enumerate(rows)}
    print(f"PPG-only model on {len(rows)} segments: MAE SBP/DBP/MAP "
          + " / ".join(f"{np.abs(f_of[:, q] - res['truth'][:, q]).mean():.2f}" for q in range(3)))

    out_dir = FsPath(a.results) / a.name
    out_dir.mkdir(parents=True, exist_ok=True)
    for f, z in jobs:
        now = np.array([pos[int(i)] for i in z["idx"]])
        ref = np.array([pos[int(i)] for i in z["ref_idx"][:, 0]])
        assert np.allclose(res["truth"][now], z["truth"], atol=1e-2), f"{f}: truth differs, wrong data folder?"
        assert np.allclose(res["truth"][ref], z["cal"], atol=1e-2), f"{f}: the reading is not the reference segment's pressure"
        est = shown_reading(z) + f_of[now] - f_of[ref]
        arrays = dict(samples=est[:, None, :].astype(np.float32), truth=z["truth"], cal=z["cal"], has_cal=z["has_cal"],
                      idx=z["idx"], ref_idx=z["ref_idx"][:, :1], f_now=f_of[now].astype(np.float32),
                      f_ref=f_of[ref].astype(np.float32))
        if "ref_age" in z.files:
            arrays["ref_age"] = z["ref_age"][:, :1]
        np.savez_compressed(out_dir / f.name, **arrays)
        result = dict(config=vars(a), like=str(f), n=int(len(est)), ppg_only_args=targs,
                      metrics=summarize(arrays["samples"], z["truth"], z["cal"], z["has_cal"]),
                      ppg_only=summarize(f_of[now][:, None, :].astype(np.float32), z["truth"]))
        (out_dir / (f.stem + ".json")).write_text(json.dumps(result, indent=1, default=float))
        print(f"{f.name}: n={len(est)}  difference baseline MAE SBP/DBP/MAP "
              + " / ".join(f"{result['metrics'][q]['mae']:.2f}" for q in ("sbp", "dbp", "map"))
              + "   PPG-only on these segments "
              + " / ".join(f"{result['ppg_only'][q]['mae']:.2f}" for q in ("sbp", "dbp", "map")))
    print(f"DIFF_OK {len(jobs)} files -> {out_dir}")


if __name__ == "__main__":
    main()
