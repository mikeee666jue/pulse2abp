"""Stage 3 evaluation: score a reference-calibration checkpoint on a split.

The defaults (7,200 test segments, seed 0, 19 draws, 50 steps) give the same segments as
results/n7200_k19_s50/ and results/general/, and with --cal fixed the FIRST reference is the reading
that M3 and the Stage 2 models were given for each segment. Output has the Stage 1 format
(scripts/steps_compare.py and scripts/reanalyze.py work on it), plus ref_idx and cal_given.

    R=runs/r1_ppg/best.pt ; O=results/refcal/r1_ppg
    # the model as trained: every reading with its PPG
    python scripts/evaluate_ref.py --data $DATA --ckpt $R --out $O/fixed.json
    # the same weights given the readings alone, and no reference at all
    python scripts/evaluate_ref.py --data $DATA --ckpt $R --no-ref-ppg --out $O/fixed_numbers.json
    python scripts/evaluate_ref.py --data $DATA --ckpt $R --cal none --out $O/none.json
    # readings that should not be trusted
    python scripts/evaluate_ref.py --data $DATA --ckpt $R --cal other --out $O/other.json      # another patient's reading and PPG
    python scripts/evaluate_ref.py --data $DATA --ckpt $R --cal far --out $O/far.json          # the most different reading of the same patient
    python scripts/evaluate_ref.py --data $DATA --ckpt $R --cal-noise 8 --out $O/noise8.json   # cuff error of 8 mmHg SD
    # a model trained with --refs 3, given 1, 2 or 3 of them
    python scripts/evaluate_ref.py --data $DATA --ckpt runs/r3_ppg/best.pt --refs 2 --out results/refcal/r3_ppg/fixed_n2.json
    # how fast a reading goes stale (needs seg.npy): the newest reading is --gap segments old
    python scripts/evaluate_ref.py --data $DATA --ckpt runs/p1_ppg/best.pt --cal past --gap 30 --out results/refcal/p1_ppg/past_g30.json
    # the same segments with no reading given (what the PPG alone gives on exactly those segments)
    python scripts/evaluate_ref.py --data $DATA --ckpt runs/p1_ppg/best.pt --cal past --gap 30 --blind --out results/refcal/p1_ppg/past_g30_blind.json

Next to every <out>.json/.npz the script writes <out>_hold.npz: the same segments "predicted" by holding
the newest reading (the pressure of the reference segment, with the same cuff error the model was shown
when --cal-noise is set). That is the baseline a monitor has without any model; compare with
scripts/steps_compare.py.

--cal   fixed (seeded same-patient references) | far | other | none | past (--gap; only segments that have
        a reference of that age are scored)
--blind choose the segments as --cal says, then give the model no reference (--cal none = --cal fixed --blind)
--refs  how many references to give (default: as many as the model was trained with)
--ppg   clean | <kind>:<severity>  corruption of the CURRENT PPG, as in scripts/evaluate.py
"""
import argparse
import json
import sys
from pathlib import Path as FsPath

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(FsPath(__file__).resolve().parents[1]))
sys.path.insert(0, str(FsPath(__file__).resolve().parent))
from p2a.metrics import summarize                                # noqa: E402
from p2a.refcal import RefDataset, load_ref, predict_ref, shown_reading   # noqa: E402
from evaluate import by_change                                   # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--split", default="test")
    p.add_argument("--ckpt", required=True)
    p.add_argument("--cal", choices=["none", "fixed", "far", "other", "past"], default="fixed")
    p.add_argument("--gap", type=int, default=None, help="--cal past: age of the newest reading in segments (6 = at least 1 min)")
    p.add_argument("--gap-tol", type=float, default=0.25, help="--cal past: accepted relative deviation from the wanted age")
    p.add_argument("--blind", action="store_true", help="same segments as --cal selects, but the model gets no reference")
    p.add_argument("--refs", type=int, default=None)
    p.add_argument("--no-ref-ppg", action="store_true", help="give the readings without their PPG")
    p.add_argument("--cal-noise", type=float, default=0.0, help="SD in mmHg of error added to the readings (seeded)")
    p.add_argument("--ppg", default="clean")
    p.add_argument("--n", type=int, default=7200)
    p.add_argument("--k", type=int, default=19)
    p.add_argument("--steps", type=int, default=50)
    p.add_argument("--bs", type=int, default=512)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-ema", action="store_true")
    p.add_argument("--out", required=True)
    a = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = FsPath(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    model, targs = load_ref(a.ckpt, device, ema=not a.no_ema)
    n_ref = targs["refs"] if a.refs is None else a.refs
    if n_ref < 1:
        raise SystemExit("--refs must be at least 1 (use --cal none for no reference)")
    if (a.cal == "past") != (a.gap is not None):
        raise SystemExit("--cal past and --gap go together")
    blind = a.blind or a.cal == "none"
    ds = RefDataset(a.data, a.split, pair="fixed" if a.cal == "none" else a.cal, seed=a.seed, subset=a.n,
                    k_ref=max(n_ref, targs["refs"]), cal_noise=a.cal_noise, gap=a.gap, gap_tol=a.gap_tol)
    loader = DataLoader(ds, batch_size=a.bs, num_workers=a.workers)
    kind, sev = (a.ppg.split(":") + ["0"])[:2] if a.ppg != "clean" else ("clean", "0")
    res = predict_ref(model, targs, loader, device, k=a.k if targs["mode"] == "gen" else 1, steps=a.steps,
                      n_ref=n_ref, use_ref_ppg=not a.no_ref_ppg, with_cal=not blind,
                      kind=kind, severity=float(sev), n_jobs=max(1, a.workers), seed=a.seed)

    if a.cal == "past":                 # score only the segments that have a reading of the wanted age
        keep = res["ref_avail"] > 0
        res = {key: v[keep] for key, v in res.items()}
    result = dict(config=vars(a), train_args=targs, n=int(len(res["idx"])), n_ref_given=float(res["n_ref"].mean()),
                  metrics=summarize(res["samples"], res["truth"], res["cal"], res["has_cal"]),
                  wave_mae=float(res["wave_mae"].mean()), flat_fraction=float(res["flat"].mean()))
    if not blind:
        result["by_change"] = by_change(res["samples"], res["truth"], res["cal"], res["has_cal"])
        result["age_min"] = dict(median=float(np.median(res["ref_age"][:, 0])), p10=float(np.percentile(res["ref_age"][:, 0], 10)),
                                 p90=float(np.percentile(res["ref_age"][:, 0], 90)))
    if not blind:      # the no-model baseline: keep showing the newest reading (with its cuff error, if any)
        hold = dict(samples=shown_reading(res)[:, None, :].astype(np.float32), truth=res["truth"], cal=res["cal"],
                    has_cal=res["has_cal"], idx=res["idx"])
        result["hold"] = summarize(hold["samples"], hold["truth"])
        np.savez_compressed(out.with_name(out.stem + "_hold.npz"), **hold)
    np.savez_compressed(out.with_suffix(".npz"), **res)
    out.write_text(json.dumps(result, indent=1, default=float))
    for name in ("sbp", "dbp", "map"):
        r = result["metrics"][name]
        print(f"{name}: MAE {r['mae']:.2f}  ME±SD {r['me']:+.2f}±{r['sd']:.2f}  CRPS {r['crps']:.2f}  cov90 {r['cov90']:.2f}")
    print("hypotension:", result["metrics"]["hypo"], " references given per segment:", result["n_ref_given"], " n:", result["n"])
    if "hold" in result:
        print("holding the newest reading: MAE", " / ".join(f"{result['hold'][q]['mae']:.2f}" for q in ("sbp", "dbp", "map")),
              " age of that reading (min, lower bound):", result["age_min"])


if __name__ == "__main__":
    main()
