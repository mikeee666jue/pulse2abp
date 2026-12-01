"""Turn UniCardio's released weights into checkpoints the evaluation scripts of this project can read,
check that they are wired up correctly, and time the two samplers.

    python scripts/outside_setup.py --repo $OUTSIDE/UniCardio --weights $OUTSIDE/weights/no_compress799.pth \\
        --out $OUTSIDE/runs --data $DATA

Writes two checkpoints holding the SAME released weights, differing only in the sampler they are run with:

    <out>/unicardio/best.pt         the 50-step sampler of the authors' released test script
    <out>/unicardio_ddim6/best.pt   the authors' fast sampler with 6 steps (the setting of their paper)

Each is then used like any Stage 1 checkpoint (p2a/outside.py explains the wrapper):

    python scripts/evaluate.py       --data $DATA --ckpt <out>/unicardio_ddim6/best.pt --n 7200 --k 19 --out results/outside/unicardio_ddim6.json
    python scripts/evaluate_shape.py --data $DATA --ckpt <out>/unicardio/best.pt --out results/shape/unicardio.json
    python scripts/diff_baseline.py  --data $DATA --ckpt <out>/unicardio_ddim6/best.pt --name diff_unicardio --like ...

Nothing is trained. The weights file is read with weights_only=True and must fit the code in the clone
exactly, otherwise the script stops and prints what differs.

With --data the script also runs --check-n validation segments through both samplers and prints
  * whether the generated waveform beats in time with the true one (it must: the PPG is the input; if the
    two disagree the wiring is wrong and the script stops),
  * the error of SBP / DBP / MAP from the mean of --check-k draws (a first look, on few segments),
  * windows x steps per second, and from it how long the full evaluations would take on this GPU.
"""
import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path as FsPath

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(FsPath(__file__).resolve().parents[1]))
from p2a import z_to_abp                                                  # noqa: E402
from p2a.checker import derive_bp                                         # noqa: E402
from p2a.data import PulseDataset                                         # noqa: E402
from p2a.evalcore import load_checkpoint, predict                         # noqa: E402
from p2a.outside import UC_STARTS, UniCardio, load_unicardio_weights      # noqa: E402

VARIANTS = (("unicardio", "ddpm", 50), ("unicardio_ddim6", "ddim", 6))    # name, sampler, model evaluations per draw


def md5(path, block=1 << 20):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(block), b""):
            h.update(chunk)
    return h.hexdigest()


def commit_of(repo):
    try:
        return subprocess.run(["git", "-C", str(repo), "log", "-1", "--format=%H %cd"], capture_output=True, text=True).stdout.strip()
    except OSError:
        return ""


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--repo", required=True, help="clone of github.com/thu-ml/UniCardio")
    p.add_argument("--weights", required=True, help="no_compress799.pth from the link in that repository's README")
    p.add_argument("--out", required=True, help="folder that gets unicardio/ and unicardio_ddim6/")
    p.add_argument("--win-bs", type=int, default=32, help="4 s windows per forward pass (memory)")
    p.add_argument("--data", default=None, help="prepared dataset; if given, check and time on its validation split")
    p.add_argument("--split", default="val")
    p.add_argument("--check-n", type=int, default=48)
    p.add_argument("--check-k", type=int, default=3)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    repo, weights, out = FsPath(a.repo).resolve(), FsPath(a.weights).resolve(), FsPath(a.out)
    source = dict(repository="https://github.com/thu-ml/UniCardio", commit=commit_of(repo), weights=str(weights),
                  weights_md5=md5(weights), weights_bytes=weights.stat().st_size)
    print(f"UniCardio clone: {repo}  commit {source['commit'] or 'unknown'}")
    print(f"weights: {weights}  {source['weights_bytes']} bytes  md5 {source['weights_md5']}")

    paths = {}
    for name, sampler, steps in VARIANTS:
        model = UniCardio(str(repo), sampler=sampler, sample_steps=steps, win_bs=a.win_bs)
        extra = load_unicardio_weights(model, weights)
        args = dict(arch="unicardio", outside_repo=str(repo), mode="gen", use_cal=False, encoder="none", path="cosine",
                    uc_sampler=sampler, uc_steps=steps, uc_win_bs=a.win_bs)
        (out / name).mkdir(parents=True, exist_ok=True)
        torch.save(dict(model=model.state_dict(), args=args, step=0, source=source), out / name / "best.pt")
        (out / name / "args.json").write_text(json.dumps(dict(args, source=source), indent=1))
        paths[name] = out / name / "best.pt"
        n_par = sum(q.numel() for q in model.net.parameters())
        print(f"wrote {paths[name]}  ({n_par / 1e6:.2f}M weights, all found in the file; names in the file that the "
              f"code does not use: {extra if extra else 'none'})")

    if a.data is None:
        print("no --data: checkpoints written, nothing checked or timed")
        print("OUTSIDE_UNICARDIO_OK (unchecked)")
        return

    ds = PulseDataset(a.data, a.split, pair="none", seed=a.seed, subset=a.check_n)
    truth_wave = np.stack([np.asarray(ds.abp[i], dtype=np.float32) for i in ds.index])
    true_bp = derive_bp(truth_wave)
    print(f"\ncheck on {len(ds)} {a.split} segments, mean of {a.check_k} draws, {device}:")
    rate = {}
    for name, sampler, steps in VARIANTS:
        model, targs = load_checkpoint(paths[name], device)             # the same way every script loads it
        loader = DataLoader(ds, batch_size=len(ds))
        if device.type == "cuda":
            model.draw(next(iter(loader))["ppg"][:2].to(device))        # warm-up, not timed
            torch.cuda.synchronize()
        t0 = time.time()
        res = predict(model, targs, loader, device, k=a.check_k, seed=a.seed, keep_waves=len(ds))
        if device.type == "cuda":
            torch.cuda.synchronize()
        sec = time.time() - t0
        rate[name] = len(ds) * len(UC_STARTS) * a.check_k * steps / sec
        waves = res["waves"][:, 1:]                                     # (n, K, L) mmHg
        assert np.isfinite(waves).all(), "non-finite output"
        gen_bp = derive_bp(waves[:, 0])                                 # one single draw per segment
        ok = (gen_bp[:, 3] > 0) & (true_bp[:, 3] > 0)
        same_beats = float((np.abs(gen_bp[ok, 3] - true_bp[ok, 3]) <= 1).mean()) if ok.any() else 0.0
        mae = np.abs(res["samples"].mean(1) - res["truth"]).mean(0)
        print(f"  {name:16s} {sec:6.1f} s  ->  {rate[name]:8.0f} windows x steps / s   single draws without beats: "
              f"{float(res['flat'].mean()):.2f}   same number of beats as the truth (within 1): {same_beats:.2f}")
        print(f"  {'':16s} MAE SBP/DBP/MAP {mae[0]:.1f} / {mae[1]:.1f} / {mae[2]:.1f} mmHg   generated MAP "
              f"{res['samples'][..., 2].mean():.0f} +- {res['samples'][..., 2].mean(1).std():.0f}, true MAP "
              f"{res['truth'][:, 2].mean():.0f} +- {res['truth'][:, 2].std():.0f}   range of generated samples "
              f"{waves.min():.0f} to {waves.max():.0f} mmHg")
        if same_beats < 0.6:
            raise SystemExit(f"{name}: the generated waveform does not beat in time with the truth in most segments. "
                             "Either these are not the trained weights or the PPG is not reaching the model as its "
                             "condition; do not use these checkpoints.")
        del model
    print("\nhow long the evaluations would take on this GPU (sampling only; add a few minutes for the checker):")
    for name, _, steps in VARIANTS:
        for what, n in (("evaluate.py, 7,200 segments, 19 draws", 7200), ("evaluate_shape.py, 2,400 segments, 19 draws", 2400)):
            hours = n * len(UC_STARTS) * 19 * steps / rate[name] / 3600
            print(f"  {name:16s} {what:44s} {hours:5.1f} h")
    print("OUTSIDE_UNICARDIO_OK")


if __name__ == "__main__":
    main()
