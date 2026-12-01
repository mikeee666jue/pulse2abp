"""Does UniCardio, as we run it, reproduce its authors' own number on the authors' own data?

UniCardio's released weights score SBP/DBP/MAP errors of 18 / 10.5 / 12.2 mmHg on our test (no patient of
which it has seen), while its paper (arXiv 2505.22306, Table 1, PPG -> BP) reports a waveform error of
8.37 for the pre-trained model. This script separates "our wiring is wrong" from "it does not transfer":
it runs the same weights, through the same wrapper code (p2a.outside: same network call, same PPG scaling,
same pressure scaling), on

  A  the 256 windows the authors ship as their test batch (batch.pth in the download),
  B  windows of the test split their train_original.py makes (train_test_split, random_state=42),
  C  the first 4 s of our own test segments (the same subset scripts/evaluate.py uses),

and scores all three the same way: the waveform error of the mean of the draws, as their test script
computes it (and with up to 1 s of shift, their "Min-MAE"), and SBP / DBP / MAP of each 4 s window taken as
the maximum, minimum and mean of each draw, averaged over draws. A constant guess (the training windows'
average) is scored next to it. If A and B come out near the paper's 8.37 and C does not, the wrapper is
right and the gap is transfer; if A and B are far from 8.37 too, our way of calling the model is wrong.

Nothing of the authors' is copied here: the model comes from the clone, the data from their download.

    python scripts/outside_repro_unicardio.py --zip $OUTSIDE/weights/unicardio.zip \\
        --repo $OUTSIDE/UniCardio --weights $OUTSIDE/weights/no_compress799.pth --data $DATA \\
        --out results/outside_repro/unicardio_own_data.json
"""
import argparse
import json
import os
import sys
import tempfile
import time
import zipfile
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from p2a.outside import UC_BP_MEAN, UC_BP_STD, UC_WIN, UniCardio, load_unicardio_weights, uc_unit   # noqa: E402


def extract(zpath, names, into):
    out = {}
    with zipfile.ZipFile(zpath) as z:
        members = {Path(m).name: m for m in z.namelist()}
        for n in names:
            dst = Path(into) / n
            with z.open(members[n]) as src, open(dst, "wb") as f:
                while True:
                    buf = src.read(1 << 24)
                    if not buf:
                        break
                    f.write(buf)
            out[n] = dst
    return out


def their_split(n):
    """The test indices of base_model/train_original.py: 40,000 windows held out, half of them test."""
    from sklearn.model_selection import train_test_split
    idx = np.arange(n)
    tr, temp = train_test_split(idx, test_size=40000, random_state=42)
    va, te = train_test_split(temp, test_size=20000, random_state=42)
    return tr, va, te


@torch.no_grad()
def sample(model, ppg, draws, sampler, steps, borrow_mode, seed, bs):
    """ppg (M, 500) already in [-1, 1] -> pressure in mmHg (M, draws, 500). The network call is the one
    p2a.outside.UniCardio.draw makes, on single windows."""
    device = next(model.net.parameters()).device
    model._on(device)
    torch.manual_seed(seed)
    w = torch.as_tensor(np.asarray(ppg), dtype=torch.float32, device=device)
    out = torch.empty(len(w), draws, UC_WIN)
    for d in range(draws):
        for i in range(0, len(w), bs):
            chunk = w[i:i + bs]
            given = torch.zeros(len(chunk), 1, 4 * UC_WIN, device=device)
            given[:, :, :UC_WIN] = chunk[:, None]
            res = model.net(given, n_samples=1, model_flag="01", borrow_mode=borrow_mode, train_gen_flag=1,
                            DDIM_flag=int(sampler == "ddim"), sample_steps=steps)
            res = res[0] if isinstance(res, tuple) else res
            out[i:i + len(chunk), d] = res[:, 0, 0].float().cpu()
    return (out * UC_BP_STD + UC_BP_MEAN).numpy()


def min_shift_mae(pred, truth, max_shift=125):
    """Smallest mean absolute error over shifts of up to max_shift samples (their Min-MAE, 1 s at 125 Hz)."""
    best = np.full(len(pred), np.inf)
    for s in range(-max_shift, max_shift + 1):
        if s >= 0:
            e = np.abs(pred[:, s:] - truth[:, :truth.shape[1] - s]).mean(1)
        else:
            e = np.abs(pred[:, :s] - truth[:, -s:]).mean(1)
        best = np.minimum(best, e)
    return best


def window_bp(x):
    """(..., 500) -> (..., 3): max, min, mean of a 4 s window."""
    return np.stack([x.max(-1), x.min(-1), x.mean(-1)], -1)


def score(waves, truth, const_bp):
    """waves (M, D, 500) mmHg, truth (M, 500) mmHg, const_bp (3,) the constant guess."""
    mean_wave = waves.mean(1)
    wbp = window_bp(waves).mean(1)              # per-draw max/min/mean, averaged over draws
    tbp = window_bp(truth)
    err = wbp - tbp
    r = {
        "n": int(len(truth)), "draws": int(waves.shape[1]),
        "wave_mae": float(np.abs(mean_wave - truth).mean()),
        "wave_rmse": float(np.sqrt(((mean_wave - truth) ** 2).mean(1)).mean()),
        "wave_min_mae_1s": float(min_shift_mae(mean_wave, truth).mean()),
        "wave_mae_flat_const": float(np.abs(const_bp[2] - truth).mean()),
        "truth_sd_sbp_dbp_map": tbp.std(0).round(2).tolist(),
        "pred_sd_sbp_dbp_map": wbp.std(0).round(2).tolist(),
    }
    for q, name in enumerate(("sbp", "dbp", "map")):
        r[name] = {"mae": float(np.abs(err[:, q]).mean()), "me": float(err[:, q].mean()),
                   "r": float(np.corrcoef(wbp[:, q], tbp[:, q])[0, 1]),
                   "const_mae": float(np.abs(const_bp[q] - tbp[:, q]).mean())}
    return r


def line(tag, r):
    s = (f"{tag:44s} n={r['n']:5d} draws={r['draws']:2d}  wave MAE {r['wave_mae']:6.2f}  RMSE {r['wave_rmse']:6.2f}  "
         f"min-MAE(1 s) {r['wave_min_mae_1s']:6.2f}  (flat constant {r['wave_mae_flat_const']:6.2f})\n{'':44s} ")
    s += "   ".join(f"{q.upper()} MAE {r[q]['mae']:5.2f} ME {r[q]['me']:+6.2f} r {r[q]['r']:+.2f} (const {r[q]['const_mae']:5.2f})"
                   for q in ("sbp", "dbp", "map"))
    return s


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--zip", required=True, help="the authors' download (holds Final_sig_combined.npy and batch.pth)")
    p.add_argument("--repo", required=True, help="clone of github.com/thu-ml/UniCardio")
    p.add_argument("--weights", required=True, help="no_compress799.pth")
    p.add_argument("--data", default=None, help="our Stage 1 data root (for set C); skipped if not given")
    p.add_argument("--nb", type=int, default=1024, help="windows of their test split in set B")
    p.add_argument("--nc", type=int, default=1024, help="our test segments in set C")
    p.add_argument("--draws_full", type=int, default=50, help="draws in the 50-step run on set A (their script: 50)")
    p.add_argument("--draws", type=int, default=19, help="draws in the fast-sampler runs")
    p.add_argument("--bs", type=int, default=32)
    p.add_argument("--skip_ddpm", action="store_true")
    p.add_argument("--tmp", default=os.environ.get("TMPDIR", "/tmp"))
    p.add_argument("--out", required=True)
    a = p.parse_args()

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with tempfile.TemporaryDirectory(dir=a.tmp) as tmp:
        files = extract(a.zip, ["Final_sig_combined.npy", "batch.pth"], tmp)
        sig = np.load(files["Final_sig_combined.npy"], mmap_mode="r")
        batch = torch.load(files["batch.pth"], map_location="cpu", weights_only=True)
        n = sig.shape[0]
        print(f"their data {sig.shape}, batch.pth {tuple(batch[0].shape)}; extracted in {time.time() - t0:.0f} s", flush=True)
        tr, va, te = their_split(n)

        # where do the 256 shipped windows come from? match on the first 16 PPG samples
        key = lambda x: tuple(np.round(np.asarray(x, dtype=np.float64), 3))         # noqa: E731
        ppg_head = np.asarray(sig[:, 0, :16])
        lookup = {}
        for i in range(n):
            lookup.setdefault(key(ppg_head[i]), []).append(i)
        part = np.full(n, "train", dtype=object)
        part[va], part[te] = "val", "test"
        bA_ppg = batch[0][:, 0, :UC_WIN].numpy()
        bA_bp = batch[0][:, 0, UC_WIN:2 * UC_WIN].numpy() * UC_BP_STD + UC_BP_MEAN
        found = [lookup.get(key(bA_ppg[k, :16]), []) for k in range(len(bA_ppg))]
        where = {}
        for f in found:
            lab = "not found" if not f else ("several" if len(f) > 1 else part[f[0]])
            where[lab] = where.get(lab, 0) + 1
        bp_match = [float(np.abs(sig[f[0], 1] - bA_bp[k]).max()) for k, f in enumerate(found) if len(f) == 1]
        print("batch.pth windows in their split:", where,
              f"; largest pressure difference to the matched row {max(bp_match) if bp_match else float('nan'):.3f} mmHg", flush=True)

        # the constant guess: average window SBP/DBP/MAP over (a sample of) their training windows
        rs = np.random.default_rng(0)
        trs = np.sort(rs.choice(tr, 20000, replace=False))
        const_bp = window_bp(np.asarray(sig[trs, 1], dtype=np.float64)).mean(0)
        print(f"constant guess from 20,000 of their training windows: SBP/DBP/MAP {const_bp.round(1)}", flush=True)

        # the PPG of their file is already in [-1, 1] per window; uc_unit (what our wrapper does) must not change it
        teB = np.sort(te[:a.nb])
        B_ppg_raw = np.asarray(sig[teB, 0], dtype=np.float32)
        B_bp = np.asarray(sig[teB, 1], dtype=np.float64)
        B_ppg = uc_unit(torch.as_tensor(B_ppg_raw)).numpy()
        A_ppg = uc_unit(torch.as_tensor(bA_ppg)).numpy()
        print(f"largest change uc_unit makes to their PPG: set A {np.abs(A_ppg - bA_ppg).max():.2e}, "
              f"set B {np.abs(B_ppg - B_ppg_raw).max():.2e}", flush=True)

    model = UniCardio(a.repo, sampler="ddim", sample_steps=6, win_bs=a.bs)
    extra = load_unicardio_weights(model, a.weights)
    model.net.to(device).eval()
    print("weights loaded; names in the file beyond the network:", extra[:5], flush=True)

    res = {"config": vars(a), "batch_windows_in_split": where, "const_bp_their_train": const_bp.tolist(),
           "paper_table1_ppg_to_bp": {"UniCardio": {"rmse": 10.1538, "min_rmse": 8.8916, "mae": 8.3721, "min_mae": 7.5386},
                                       "UniCardio-F": {"mae": 4.5893}, "UniCardio-M (PPG+ECG)": {"mae": 5.4908}},
           "runs": {}}

    def run(tag, ppg, truth, draws, sampler, steps, borrow=0, const=const_bp):
        t = time.time()
        waves = sample(model, ppg, draws, sampler, steps, borrow, seed=0, bs=a.bs)
        r = score(waves, truth, const)
        r["seconds"] = round(time.time() - t, 1)
        res["runs"][tag] = r
        print(line(tag, r), f"  [{r['seconds']:.0f} s]", flush=True)
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(res, indent=1))

    run("A batch.pth, 6-step, borrow 0", A_ppg, bA_bp, a.draws, "ddim", 6)
    run("A batch.pth, 6-step, borrow 1", A_ppg, bA_bp, a.draws, "ddim", 6, borrow=1)
    run("B their test split, 6-step", B_ppg, B_bp, a.draws, "ddim", 6)

    if a.data:
        from p2a.data import PulseDataset
        ds = PulseDataset(a.data, "test", subset=7200, seed=0)
        idx = ds.index[:a.nc]
        C_ppg = uc_unit(torch.as_tensor(np.asarray(ds.ppg[idx, :UC_WIN], dtype=np.float32))).numpy()
        C_bp = np.asarray(ds.abp[idx, :UC_WIN], dtype=np.float64)
        ours_train = PulseDataset(a.data, "train", subset=20000, seed=0)
        const_ours = window_bp(np.asarray(ours_train.abp[ours_train.index, :UC_WIN], dtype=np.float64)).mean(0)
        res["const_bp_our_train"] = const_ours.tolist()
        print(f"our data: {len(idx)} test segments, first 4 s; constant guess from 20,000 of our training "
              f"segments {const_ours.round(1)}", flush=True)
        run("C our test, first 4 s, 6-step (their const)", C_ppg, C_bp, a.draws, "ddim", 6)
        res["runs"]["C our test, first 4 s, 6-step (their const)"]["const_mae_with_our_train_const"] = {
            q: float(np.abs(const_ours[i] - window_bp(C_bp)[:, i]).mean()) for i, q in enumerate(("sbp", "dbp", "map"))}
        Path(a.out).write_text(json.dumps(res, indent=1))

    if not a.skip_ddpm:
        run("A batch.pth, 50-step (their test script)", A_ppg, bA_bp, a.draws_full, "ddpm", 50)
    print(f"REPRO_DONE in {time.time() - t0:.0f} s -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
