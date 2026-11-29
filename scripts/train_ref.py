"""Stage 3: train a model that gets each cuff reading together with the PPG recorded at that time.

DATA is the Stage 1 root (PPG and ABP; the ECG is not used). Regression (--mode reg) is the default
because in Stages 1 and 2 it was as accurate as generation for whole signals, trains in about an hour
and evaluates in seconds; use --mode gen for the runs that need a distribution.

    # control: the reading alone, as M3 sees it, in this code and training setup
    python scripts/train_ref.py --data $DATA --no-ref-ppg --out runs/r1_num
    # the reading with its PPG
    python scripts/train_ref.py --data $DATA --out runs/r1_ppg
    # which part helps: without the attention path
    python scripts/train_ref.py --data $DATA --no-ref-attn --out runs/r1_ppg_noattn
    # up to three readings, without and with their PPGs
    python scripts/train_ref.py --data $DATA --refs 3 --no-ref-ppg --out runs/r3_num
    python scripts/train_ref.py --data $DATA --refs 3 --out runs/r3_ppg
    # readings that can be wrong: 15% from another patient, cuff error of 5 mmHg SD
    python scripts/train_ref.py --data $DATA --p-wrong 0.15 --cal-noise 5 --out runs/r1_ppg_robust
    # PaPaGei (LoRA) encodes the current and the reference PPG
    python scripts/train_ref.py --data $DATA --encoder lora --ref-enc shared --papagei-repo $PAPAGEI \\
        --papagei-weights $PAPAGEI/weights/papagei_s.pt --out runs/r1_ppg_lora

With the recording order in the data folder (seg.npy, from scripts/add_segment_order.py) the references
can come from the past of the target only, as in a real monitor, and the model can be told their age:
    python scripts/train_ref.py --data $DATA --pair past --ref-age --no-ref-ppg --out runs/p1_num
    python scripts/train_ref.py --data $DATA --pair past --ref-age --out runs/p1_ppg
    python scripts/train_ref.py --data $DATA --pair past --ref-age --refs 3 --out runs/p3_ppg

Model selection: best.pt has the lowest validation MAP CRPS (= MAE for regression) when the model is
given all of its references with their PPGs, clean readings. With --pair past the validation references
are a reading every --val-gap segments (30 = at least 5 minutes), and only segments that have one count.
The log also carries, for regression, the same score with the readings alone and with no reference.
"""
import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path as FsPath

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(FsPath(__file__).resolve().parents[1]))
sys.path.insert(0, str(FsPath(__file__).resolve().parent))
from p2a.diffusion import Path                                        # noqa: E402
from p2a.metrics import summarize                                     # noqa: E402
from p2a.refcal import RefDataset, build_ref, predict_ref, ref_loss   # noqa: E402
from train import load_resume, save_checkpoint                        # noqa: E402  (same checkpoint format as Stage 1)

SELECT = "val map crps, all references"


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--train-split", default="train")
    p.add_argument("--val-split", default="val")
    p.add_argument("--mode", choices=["reg", "gen"], default="reg")
    p.add_argument("--path", choices=["cosine", "linear"], default="cosine")
    p.add_argument("--refs", type=int, default=1, help="largest number of references (readings) an example can get")
    p.add_argument("--pair", choices=["random", "past"], default="random",
                   help="training references: any other segment of the patient, or only earlier ones (needs seg.npy)")
    p.add_argument("--max-gap", type=int, default=360, help="--pair past: oldest reference, in segments (360 = at least 1 h)")
    p.add_argument("--val-gap", type=int, default=30, help="--pair past: spacing of the validation references, in segments")
    p.add_argument("--ref-age", action="store_true", help="tell the model how old each reading is (needs seg.npy)")
    p.add_argument("--no-ref-ppg", action="store_true", help="control: readings only, without the PPG recorded with them")
    p.add_argument("--no-ref-attn", action="store_true", help="summary path only, no cross-attention to the reference PPGs")
    p.add_argument("--ref-enc", choices=["small", "shared"], default="small",
                   help="encoder of the reference PPG: a small CNN, or 'shared' = the --encoder (PaPaGei) used for the current PPG")
    p.add_argument("--p-drop-cal", type=float, default=0.3, help="probability of training an example with no reference")
    p.add_argument("--p-drop-refppg", type=float, default=0.2, help="probability of giving the readings without their PPG")
    p.add_argument("--p-wrong", type=float, default=0.0, help="probability that a training reference comes from another patient")
    p.add_argument("--cal-noise", type=float, default=0.0, help="SD in mmHg of error added to training readings")
    p.add_argument("--encoder", choices=["none", "frozen", "lora", "full", "scratch"], default="none")
    p.add_argument("--papagei-repo", default=None)
    p.add_argument("--papagei-weights", default=None)
    p.add_argument("--lora-rank", type=int, default=8)
    p.add_argument("--enc-lr-mult", type=float, default=1.0)
    p.add_argument("--base", type=int, default=64)
    p.add_argument("--steps", type=int, default=15_000)
    p.add_argument("--bs", type=int, default=256)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--warmup", type=int, default=1000)
    p.add_argument("--ema", type=float, default=0.999)
    p.add_argument("--val-every", type=int, default=1000)
    p.add_argument("--val-n", type=int, default=2048)
    p.add_argument("--val-k", type=int, default=19)
    p.add_argument("--val-steps", type=int, default=25)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--resume", action="store_true", help="continue from <out>/last.pt if it exists")
    a = p.parse_args()
    if a.ref_enc == "shared" and (a.encoder == "none" or a.no_ref_ppg):
        p.error("--ref-enc shared needs --encoder and reference PPGs")
    return a


def validate(model, a, loader, device):
    """MAP error on the validation split for the ways the model can be used."""
    k = a.val_k if a.mode == "gen" else 1
    modes = [("full", dict())]
    if a.mode == "reg":         # one forward pass each, so the extra modes are nearly free
        if not a.no_ref_ppg:
            modes.append(("readings_only", dict(use_ref_ppg=False)))
        if a.refs > 1:
            modes.append(("one_reference", dict(n_ref=1)))
        modes.append(("no_reference", dict(with_cal=False)))
    out = {}
    for name, kw in modes:
        res = predict_ref(model, a, loader, device, k=k, steps=a.val_steps, n_jobs=min(4, max(1, a.workers)), **kw)
        ok = res["ref_avail"] > 0           # the same segments in every mode: those that have a reference
        res = {key: v[ok] for key, v in res.items()}
        m = summarize(res["samples"], res["truth"])
        out[name] = dict(sbp=m["sbp"]["mae"], dbp=m["dbp"]["mae"], map=m["map"]["mae"], map_crps=m["map"]["crps"],
                         map_cov90=m["map"]["cov90"], wave_mae=float(res["wave_mae"].mean()), flat=float(res["flat"].mean()),
                         n=int(ok.sum()))
    return out


def main():
    a = get_args()
    torch.manual_seed(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = FsPath(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(a), indent=1))

    train = RefDataset(a.data, a.train_split, pair=a.pair, k_ref=a.refs, p_wrong=a.p_wrong, cal_noise=a.cal_noise,
                       max_gap=a.max_gap)
    val = RefDataset(a.data, a.val_split, pair="fixed" if a.pair == "random" else "past", subset=a.val_n, k_ref=a.refs,
                     gap=a.val_gap if a.pair == "past" else None)                              # clean, correct readings
    if a.ref_age and train.seg is None:
        raise SystemExit("--ref-age needs seg.npy in the data folder (scripts/add_segment_order.py)")
    loader = DataLoader(train, batch_size=a.bs, shuffle=True, drop_last=True, num_workers=a.workers,
                        persistent_workers=a.workers > 0, pin_memory=device.type == "cuda")
    val_loader = DataLoader(val, batch_size=a.bs, num_workers=min(2, a.workers))

    model = build_ref(a).to(device)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    enc = [p for n, p in model.named_parameters() if n.startswith("encoder.") and p.requires_grad]
    rest = [p for n, p in model.named_parameters() if not n.startswith("encoder.") and p.requires_grad]
    groups = [dict(params=rest, lr=a.lr)] + ([dict(params=enc, lr=a.lr * a.enc_lr_mult)] if enc else [])
    opt = torch.optim.AdamW(groups, weight_decay=0.0)
    base_lrs = [g["lr"] for g in groups]
    print(f"device={device}  train segments={len(train)}  trainable params="
          f"{(sum(p.numel() for p in rest) + sum(p.numel() for p in enc)) / 1e6:.2f}M "
          f"(PaPaGei encoder {sum(p.numel() for p in enc) / 1e6:.2f}M)", flush=True)

    step = 0
    if a.resume and (out / "last.pt").exists():
        step = load_resume(out / "last.pt", model, ema, opt, a)
        torch.manual_seed(a.seed + step)
        print(f"resumed from step {step}", flush=True)
    best = dict(step=0, value=float("inf"), metric=SELECT)
    if step and (out / "best.pt").exists():
        best = torch.load(out / "best.pt", map_location="cpu", weights_only=False)["select"]
        print(f"best so far: step {best['step']}  {SELECT} {best['value']:.3f}", flush=True)

    path = Path(a.path)
    amp = torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.type == "cuda")
    log = open(out / "log.jsonl", "a")
    if step:
        log.write(json.dumps(dict(resumed_from=step)) + "\n"); log.flush()
    t0, running, logged = time.time(), 0.0, step
    model.train()
    while step < a.steps:
        for batch in loader:
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items() if torch.is_tensor(v)}
            frac = step / max(1, a.steps)
            scale = min(1.0, (step + 1) / a.warmup) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * frac)))
            for g, lr in zip(opt.param_groups, base_lrs):
                g["lr"] = lr * scale
            with amp:
                loss = ref_loss(model, path, batch, a.p_drop_cal, a.p_drop_refppg)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(rest + enc, 1.0)
            opt.step()
            with torch.no_grad():
                decay = min(a.ema, (1 + step) / (10 + step))
                for pe, pm in zip(ema.parameters(), model.parameters()):
                    pe.lerp_(pm, 1 - decay)
                for be, bm in zip(ema.buffers(), model.buffers()):
                    be.copy_(bm)
            running += loss.item()
            step += 1
            if step % 100 == 0:
                rec = dict(step=step, loss=running / (step - logged), lr=opt.param_groups[0]["lr"], sec=time.time() - t0)
                print(json.dumps(rec), flush=True)
                log.write(json.dumps(rec) + "\n"); log.flush()
                running, logged = 0.0, step
            if step % a.val_every == 0 or step == a.steps:
                v = validate(ema, a, val_loader, device)
                if v["full"]["map_crps"] < best["value"]:
                    best = dict(step=step, value=float(v["full"]["map_crps"]), metric=SELECT)
                    save_checkpoint(out / "best.pt", model, ema, a, step, select=best)
                rec = dict(step=step, val=v, best_step=best["step"])
                print(json.dumps(rec), flush=True)
                log.write(json.dumps(rec) + "\n"); log.flush()
                save_checkpoint(out / "last.pt", model, ema, a, step, opt=opt if step < a.steps else None)
                model.train()
            if step >= a.steps:
                break
    print(f"done  best.pt is step {best['step']} ({SELECT} {best['value']:.3f})", flush=True)


if __name__ == "__main__":
    main()
