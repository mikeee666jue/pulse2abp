"""Shape of the predicted ABP waveform, for a checkpoint of any stage (Stage 1 arms, the general model,
the reference-calibration models). SBP / DBP / MAP say where the waveform sits; this script asks whether
it has the right form (p2a/shape.py): the beat with level and height removed, the steepness of the
upstroke, the dicrotic notch, fine detail above 5 Hz, and the beat-to-beat swing of the pulse pressure.

    # Stage 1 (DATA = the Stage 1 folder)
    python scripts/evaluate_shape.py --data $DATA --ckpt runs/b1_s15k/best.pt --out results/shape/b1_s15k.json
    python scripts/evaluate_shape.py --data $DATA --ckpt runs/m1_s15k/best.pt --out results/shape/m1_s15k.json
    python scripts/evaluate_shape.py --data $DATA --ckpt runs/m3_s15k/best.pt --cal fixed --out results/shape/m3_s15k.json
    # the general model and its twin (DATA3 = the folder with the ECG)
    python scripts/evaluate_shape.py --data $DATA3 --ckpt runs/g1/best.pt --visible ppg --out results/shape/g1.json
    python scripts/evaluate_shape.py --data $DATA3 --ckpt runs/g1_twin/best.pt --visible ppg --out results/shape/g1_twin.json
    # Stage 3: a reading with its PPG, Stage 1 test and a 5-minute-old reading
    python scripts/evaluate_shape.py --data $DATA --ckpt runs/r1_ppg/best.pt --cal fixed --out results/shape/r1_ppg.json
    python scripts/evaluate_shape.py --data $DATA --ckpt runs/p1_ppg/best.pt --cal past --gap 30 --out results/shape/p1_ppg_g30.json

Segments: every --stride-th of the standard 7,200 test segments (default 3, so 2,400 segments of all
patients; with --cal past only those that have a reading of the wanted age).

Two views of a generator are scored, because they answer different questions:
    single   single draws (the first --draws of them, scores averaged): what one generated waveform looks like
    mean     the average of all K draws: the generator used as a point predictor
A regression model has one output, reported as `single`.

Each view is compared with the true waveforms (see p2a.shape.compare and p2a.shape.summary):
    tmpl_rmse, tmpl_corr     the mean beat with level and height removed
    upslope_ratio, hf_ratio  steepness and fine detail relative to the truth (below 1 = too smooth)
    pp_ratio                 pulse pressure relative to the truth (below 1 = damped)
    notch_rate, notch_kept   beats with a dicrotic notch; share of true-notch segments where it is predicted
    ppv_corr, ppv_mae        pulse pressure variation against the true one
    frechet                  distance between predicted and true beats as populations; `frechet_floor` is
                             the same distance between two random halves of the true beats
`truth` holds the same descriptive numbers for the true waveforms and `ppg` the amplitude variation of
the PPG itself against the true pulse pressure variation (what the raw signal gives without any model).
The .npz keeps the per-segment features, the mean beats and a few waveforms for figures.
"""
import argparse
import json
import sys
from pathlib import Path as FsPath

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(FsPath(__file__).resolve().parents[1]))
from p2a import shape                                                    # noqa: E402
from p2a.metrics import summarize                                        # noqa: E402


def family_of(args):
    return "ref" if "refs" in args else "general" if "p_hide" in args else "stage1"


def run_model(a, device):
    """-> (res with `waves` (N, 1 + K, L) in mmHg, truth first; raw PPG (N, L); family; training args)."""
    targs = torch.load(a.ckpt, map_location="cpu", weights_only=False)["args"]
    fam = family_of(targs)
    k = a.k if targs["mode"] == "gen" else 1
    if fam != "ref" and a.cal == "past":
        raise SystemExit("--cal past is for Stage 3 checkpoints")
    common = dict(k=k, steps=a.steps, n_jobs=max(1, a.workers), seed=a.seed)
    if fam == "stage1":
        from p2a.data import PulseDataset
        from p2a.evalcore import load_checkpoint, predict
        model, targs = load_checkpoint(a.ckpt, device)
        if a.cal != "none" and not targs["use_cal"]:
            raise SystemExit("this checkpoint takes no reading: leave --cal at none")
        ds = PulseDataset(a.data, a.split, pair=a.cal, seed=a.seed, subset=a.n)
        ds.index = ds.index[::a.stride]
        res = predict(model, targs, DataLoader(ds, batch_size=a.bs, num_workers=a.workers), device,
                      with_cal=a.cal != "none", keep_waves=len(ds), **common)
    elif fam == "general":
        from p2a.general import load_general, predict_abp
        from p2a.masks import parse_signals
        from p2a.tri import TriDataset
        model, targs = load_general(a.ckpt, device)
        ds = TriDataset(a.data, a.split, pair=a.cal, seed=a.seed, subset=a.n)
        ds.index = ds.index[::a.stride]
        res = predict_abp(model, targs, DataLoader(ds, batch_size=a.bs, num_workers=a.workers), device,
                          visible=parse_signals(a.visible), with_cal=a.cal != "none", keep_waves=len(ds), **common)
    else:
        from p2a.refcal import RefDataset, load_ref, predict_ref
        model, targs = load_ref(a.ckpt, device)
        if (a.cal == "past") != (a.gap is not None):
            raise SystemExit("--cal past and --gap go together")
        n_ref = targs["refs"] if a.refs is None else a.refs
        blind = a.blind or a.cal == "none"
        ds = RefDataset(a.data, a.split, pair="fixed" if a.cal == "none" else a.cal, seed=a.seed, subset=a.n,
                        k_ref=max(n_ref, targs["refs"]), gap=a.gap)
        ds.index = ds.index[::a.stride]
        res = predict_ref(model, targs, DataLoader(ds, batch_size=a.bs, num_workers=a.workers), device,
                          n_ref=n_ref, use_ref_ppg=not a.no_ref_ppg, with_cal=not blind, keep_waves=len(ds), **common)
        if a.cal == "past":
            keep = res["ref_avail"] > 0
            res = {key: v[keep] for key, v in res.items()}
    ppg = np.stack([np.asarray(ds.ppg[i], dtype=np.float32) for i in res["idx"]])
    return res, ppg, fam, targs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--split", default="test")
    p.add_argument("--ckpt", required=True)
    p.add_argument("--cal", choices=["none", "fixed", "far", "other", "past"], default="none",
                   help="the reading(s) given to a model that takes one, as in the evaluation scripts")
    p.add_argument("--gap", type=int, default=None, help="Stage 3, --cal past: age of the newest reading in segments")
    p.add_argument("--refs", type=int, default=None, help="Stage 3: how many references to give")
    p.add_argument("--no-ref-ppg", action="store_true", help="Stage 3: the readings without their PPG")
    p.add_argument("--blind", action="store_true", help="Stage 3: the segments --cal selects, no reference given")
    p.add_argument("--visible", default="ppg", help="general model: signals given, e.g. ppg or ppg,ecg")
    p.add_argument("--n", type=int, default=7200)
    p.add_argument("--stride", type=int, default=3, help="score every stride-th of the n segments")
    p.add_argument("--k", type=int, default=19)
    p.add_argument("--steps", type=int, default=50)
    p.add_argument("--draws", type=int, default=3, help="single draws scored one by one")
    p.add_argument("--keep", type=int, default=48, help="waveforms kept in the .npz for figures")
    p.add_argument("--bs", type=int, default=256)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = FsPath(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    res, ppg, fam, targs = run_model(a, device)
    waves = res.pop("waves")
    truth, draws = waves[:, 0], waves[:, 1:]
    n, k = draws.shape[:2]
    jobs = max(1, a.workers)
    tf, tt = shape.describe_many(truth, n_jobs=jobs)
    views, per_seg, save = {}, {}, {}

    # single draws: describe each of the first few, compare each with the truth, average the comparisons
    d = min(a.draws, k)
    feats = [shape.describe_many(draws[:, j], n_jobs=jobs) for j in range(d)]
    sums = [shape.summary(f, t, tf, tt) for f, t in feats]
    views["single"] = {key: float(np.nanmean([s[key] for s in sums])) for key in sums[0]}
    per_seg["single"] = {key: np.nanmean([shape.compare(f, t, tf, tt)[key] for f, t in feats], axis=0)
                         for key in shape.compare(*feats[0], tf, tt)}
    save.update(single_feat=feats[0][0], single_tmpl=feats[0][1].astype(np.float16))
    if k > 1:                                         # the average of the draws, as a point prediction
        mf, mt = shape.describe_many(draws.mean(1), n_jobs=jobs)
        views["mean"] = shape.summary(mf, mt, tf, tt)
        per_seg["mean"] = shape.compare(mf, mt, tf, tt)
        save.update(mean_feat=mf, mean_tmpl=mt.astype(np.float16))

    half = np.random.default_rng(0).permutation(n)
    truth_desc = {name: float(np.nanmedian(shape.col(tf, name))) for name in shape.SCALARS}
    truth_desc.update(notch_rate_mean=float(np.nanmean(shape.col(tf, "notch_rate"))),
                      no_beats=float(1.0 - np.isfinite(shape.col(tf, "hr")).mean()),
                      frechet_floor=shape.frechet(tt[half[:n // 2]], tt[half[n // 2:]]))
    # what the PPG itself says about the beat-to-beat swing, without any model
    gf, _ = shape.describe_many(ppg, min_prom=0.0, n_jobs=jobs)
    ppg_desc = dict(amp_variation_vs_true_ppv_corr=shape.rank_corr(shape.col(gf, "ppv"), shape.col(tf, "ppv")),
                    hr_mae=float(np.nanmean(np.abs(shape.col(gf, "hr") - shape.col(tf, "hr")))))

    numbers = summarize(res["samples"], res["truth"], res["cal"], res["has_cal"])
    result = dict(config=vars(a), family=fam, mode=targs["mode"], n=int(n), k=int(k), draws_scored=int(d),
                  views=views, truth=truth_desc, ppg=ppg_desc,
                  numbers={q: {m: numbers[q][m] for m in ("mae", "me", "sd")} for q in ("sbp", "dbp", "map")})
    out.write_text(json.dumps(result, indent=1, default=float))
    for view, cmp in per_seg.items():
        save.update({f"{view}_{key}": v for key, v in cmp.items()})
    np.savez_compressed(out.with_suffix(".npz"), idx=res["idx"], truth_feat=tf, truth_tmpl=tt.astype(np.float16),
                        scalars=np.array(shape.SCALARS), waves=waves[:a.keep, :1 + min(k, 4)].astype(np.float32),
                        waves_mean=draws[:a.keep].mean(1).astype(np.float32), ppg=ppg[:a.keep], **save)

    print(f"{fam} {targs['mode']}  n={n}  draws per segment={k}   MAE SBP/DBP/MAP "
          + " / ".join(f"{numbers[q]['mae']:.2f}" for q in ("sbp", "dbp", "map")))
    cols = ("tmpl_rmse", "tmpl_corr", "upslope_ratio", "hf_ratio", "pp_ratio", "notch_rate", "notch_kept", "ppv_corr", "frechet")
    print("view    " + "  ".join(f"{c:>13}" for c in cols))
    for view, s in views.items():
        print(f"{view:<7} " + "  ".join(f"{s[c]:13.3f}" for c in cols))
    print(f"truth: notch in {truth_desc['notch_rate_mean']:.2f} of beats, median PPV {truth_desc['ppv']:.1f}%, "
          f"share of power above 5 Hz {truth_desc['hf']:.3f}, Frechet floor {truth_desc['frechet_floor']:.4f}; "
          f"PPG amplitude variation vs true PPV, rank correlation {ppg_desc['amp_variation_vs_true_ppv_corr']:.2f}")


if __name__ == "__main__":
    main()
