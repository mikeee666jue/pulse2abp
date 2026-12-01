"""Models of other groups behind this project's interface (p2a/outside.py).

The window arithmetic and the training script's bookkeeping are tested always. The two wrappers need a
clone of the other group's repository and are skipped without one:

    UNICARDIO_REPO=/path/to/UniCardio MDVISCO_REPO=/path/to/MD-ViSCo python -m pytest tests/test_outside.py

They use random weights (nothing is downloaded) and run on the CPU. P2A_SLOW=1 adds a short training run.
"""
import copy
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from p2a import SEG_LEN, abp_to_z, z_to_abp                                              # noqa: E402
from p2a.data import PulseDataset, make_synthetic                                        # noqa: E402
from p2a.evalcore import build_model, load_checkpoint, predict                           # noqa: E402
from p2a.outside import (UC_OVERLAP, UC_STARTS, UC_WIN, uc_stitch, uc_unit, uc_windows)  # noqa: E402

UC = pytest.mark.skipif(not os.environ.get("UNICARDIO_REPO"), reason="set UNICARDIO_REPO to a clone of github.com/thu-ml/UniCardio")
MDV = pytest.mark.skipif(not os.environ.get("MDVISCO_REPO"), reason="set MDVISCO_REPO to a clone of github.com/fr-meyer/MD-ViSCo")
SLOW = pytest.mark.skipif(os.environ.get("P2A_SLOW") != "1", reason="trains a small model; set P2A_SLOW=1")


@pytest.fixture(scope="module")
def synth(tmp_path_factory):
    root = tmp_path_factory.mktemp("synth")
    make_synthetic(root, n_subj=(6, 2, 2), seg_per_subj=6, seed=0)
    return root


def script(name, *args, ok=True):
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / name), *map(str, args)], capture_output=True, text=True)
    assert (r.returncode == 0) == ok, r.stdout[-2000:] + r.stderr[-2000:]
    return r.stdout + r.stderr


# ---------------------------------------------------------------- the 4 s windows of UniCardio
def test_windows_cover_the_segment_and_join_back():
    x = torch.randn(3, 1, SEG_LEN)
    w = uc_windows(x)
    assert w.shape == (3 * len(UC_STARTS), 1, UC_WIN)
    for j, s in enumerate(UC_STARTS):                                   # segment 1, window j, in order
        assert torch.equal(w[len(UC_STARTS) + j, 0], x[1, 0, s:s + UC_WIN])
    back = uc_stitch(w.view(3, len(UC_STARTS), UC_WIN))
    assert back.shape == (3, SEG_LEN) and torch.allclose(back, x[:, 0], atol=1e-5)   # windows that agree come back unchanged


def test_joining_cross_fades_between_windows_that_disagree():
    levels = torch.tensor([80.0, 100.0, 90.0])
    w = levels[None, :, None].expand(1, 3, UC_WIN).clone()
    out = uc_stitch(w)[0]
    a, b = UC_STARTS[1], UC_STARTS[1] + UC_OVERLAP                      # the second shared by windows 0 and 1
    assert torch.all(out[:a] == 80) and torch.all(out[b:UC_STARTS[2]] == 100) and torch.all(out[UC_STARTS[2] + UC_OVERLAP:] == 90)
    ramp = out[a:b]
    assert torch.all(ramp[1:] > ramp[:-1]) and 80 < ramp[0] < 81 and 99 < ramp[-1] < 100     # no step at either end
    down = out[UC_STARTS[2]:UC_STARTS[2] + UC_OVERLAP]
    assert torch.all(down[1:] < down[:-1])


def test_window_scaling_is_the_authors_and_ignores_earlier_scaling():
    raw = torch.rand(4, 1, SEG_LEN) * 0.7 + 0.1                         # PPG as stored, 0..1
    z = (raw - raw.mean(-1, keepdim=True)) / raw.std(-1, keepdim=True)  # as the data loader hands it over
    u_raw, u_z = uc_unit(uc_windows(raw)), uc_unit(uc_windows(z))
    assert torch.allclose(u_raw, u_z, atol=1e-4)
    assert torch.allclose(u_raw.amin(-1), torch.full((12, 1), -1.0), atol=1e-4)
    assert torch.allclose(u_raw.amax(-1), torch.full((12, 1), 1.0), atol=1e-4)
    w0 = raw[0, 0, :UC_WIN]
    assert torch.allclose(u_raw[0, 0], -1 + 2 * (w0 - w0.min()) / (w0.max() - w0.min()), atol=1e-4)   # their formula


# ---------------------------------------------------------------- training script bookkeeping
def train_module():
    spec = importlib.util.spec_from_file_location("p2a_train_script", ROOT / "scripts" / "train.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_runs_made_before_the_arch_option_can_still_be_resumed():
    tr = train_module()
    now = dict(mode="reg", base=64, steps=15000, arch="unet", outside_repo=None, data="/a", out="runs/b1")
    old = dict(mode="reg", base=64, steps=15000, data="/elsewhere", out="runs/b1")           # no arch, no outside_repo
    assert tr.changed_settings(old, now) == {}
    assert tr.changed_settings(old, dict(now, arch="ppg2abp", outside_repo="/x")) == {"arch": ("unet", "ppg2abp")}
    assert tr.changed_settings(dict(now, outside_repo="/moved"), now) == {}                  # the clone may move
    assert "steps" in tr.changed_settings(old, dict(now, steps=20000))


def test_outside_arch_needs_regression_and_a_clone(synth, tmp_path):
    out = script("train.py", "--data", synth, "--out", tmp_path / "x", "--arch", "ppg2abp", "--mode", "gen", ok=False)
    assert "--arch ppg2abp" in out
    out = script("train.py", "--data", synth, "--out", tmp_path / "x", "--arch", "ppg2abp", "--mode", "reg", ok=False)
    assert "--outside-repo" in out
    out = script("train.py", "--data", synth, "--out", tmp_path / "x", "--arch", "ppg2abp", "--mode", "reg",
                 "--outside-repo", tmp_path / "nothing_here", "--steps", 1, ok=False)
    assert "no clone" in out


# ---------------------------------------------------------------- UniCardio (random weights)
def uc_model(**kw):
    from p2a.outside import UniCardio
    torch.manual_seed(0)
    return UniCardio(os.environ["UNICARDIO_REPO"], **kw).eval()


@UC
def test_unicardio_fast_sampler_draws_one_waveform_per_segment(synth):
    m = uc_model(sampler="ddim", sample_steps=2, win_bs=4)              # 2 "steps" = one pass through the network
    ds = PulseDataset(synth, "test", pair="none")
    ppg = torch.stack([ds[i]["ppg"] for i in range(2)])
    g = lambda s: torch.Generator().manual_seed(s)
    a, b, c = m.draw(ppg, g(1)), m.draw(ppg, g(1)), m.draw(ppg, g(2))
    assert a.shape == (2, 1, SEG_LEN) and torch.isfinite(a).all()
    assert torch.equal(a, b) and not torch.allclose(a, c)               # seeded from the generator handed in
    assert m.draw(ppg[:1], g(1)).shape == (1, 1, SEG_LEN)               # 3 windows, fewer than one chunk
    with pytest.raises(RuntimeError):
        m(None, None, ppg)                                              # sampled, never called like our network


@UC
def test_unicardio_released_test_sampler_runs():
    m = uc_model(sampler="ddpm", win_bs=8)
    m.net.num_steps = 2                                                 # 50 in the release; 2 keeps the CPU test short
    out = m.draw(torch.randn(1, 1, SEG_LEN), torch.Generator().manual_seed(0))
    assert out.shape == (1, 1, SEG_LEN) and torch.isfinite(out).all()


@UC
def test_unicardio_weights_file_must_fit_and_checkpoint_round_trip(synth, tmp_path):
    from p2a.outside import load_unicardio_weights
    src = uc_model(sampler="ddim", sample_steps=2, win_bs=4)
    released = {"module." + k: v.clone() for k, v in src.net.state_dict().items()}     # saved from DataParallel, as theirs
    torch.save(released, tmp_path / "w.pth")
    torch.manual_seed(1)
    from p2a.outside import UniCardio
    m = UniCardio(os.environ["UNICARDIO_REPO"], sampler="ddim", sample_steps=2, win_bs=4).eval()
    name = next(k for k, v in m.net.named_parameters() if v.ndim > 1)          # a weight, not a fixed table
    assert not torch.equal(m.net.state_dict()[name], src.net.state_dict()[name])
    assert load_unicardio_weights(m, tmp_path / "w.pth") == []
    assert all(torch.equal(v, src.net.state_dict()[k]) for k, v in m.net.state_dict().items())

    bad = dict(released)
    bad["module." + name] = torch.zeros(3, 3)
    torch.save(bad, tmp_path / "bad.pth")
    with pytest.raises(SystemExit, match="different shape"):
        load_unicardio_weights(m, tmp_path / "bad.pth")
    short = {k: v for k, v in released.items() if k != "module." + name}
    torch.save(short, tmp_path / "short.pth")
    with pytest.raises(SystemExit, match="missing in the file"):
        load_unicardio_weights(m, tmp_path / "short.pth")

    # the checkpoint scripts/outside_setup.py writes is read by the same loader as every Stage 1 checkpoint
    args = dict(arch="unicardio", outside_repo=os.environ["UNICARDIO_REPO"], mode="gen", use_cal=False, encoder="none",
                path="cosine", uc_sampler="ddim", uc_steps=2, uc_win_bs=4)
    torch.save(dict(model=m.state_dict(), args=args, step=0), tmp_path / "best.pt")
    loaded, targs = load_checkpoint(tmp_path / "best.pt", torch.device("cpu"))
    assert targs["arch"] == "unicardio" and loaded.sampler == "ddim" and loaded.sample_steps == 2
    assert all(torch.equal(v, m.state_dict()[k]) for k, v in loaded.state_dict().items())
    ds = PulseDataset(synth, "test", pair="none", subset=3)
    res = predict(loaded, targs, DataLoader(ds, batch_size=3), torch.device("cpu"), k=2, keep_waves=3)
    assert res["samples"].shape == (3, 2, 3) and res["waves"].shape == (3, 1 + 2, SEG_LEN)
    assert np.allclose(res["waves"][:, 0], np.stack([ds.abp[i] for i in ds.index]), atol=1e-3)      # truth first, in mmHg
    assert not np.allclose(res["waves"][:, 1], res["waves"][:, 2])                                  # two different draws


@UC
def test_setup_script_writes_both_checkpoints(synth, tmp_path):
    src = uc_model()
    torch.save({"module." + k: v for k, v in src.net.state_dict().items()}, tmp_path / "w.pth")
    out = script("outside_setup.py", "--repo", os.environ["UNICARDIO_REPO"], "--weights", tmp_path / "w.pth", "--out", tmp_path / "runs")
    assert "OUTSIDE_UNICARDIO_OK" in out
    for name, sampler, steps in (("unicardio", "ddpm", 50), ("unicardio_ddim6", "ddim", 6)):
        ck = torch.load(tmp_path / "runs" / name / "best.pt", map_location="cpu", weights_only=False)
        assert (ck["args"]["arch"], ck["args"]["uc_sampler"], ck["args"]["uc_steps"]) == ("unicardio", sampler, steps)
        assert len(ck["source"]["weights_md5"]) == 32 and ck["args"]["mode"] == "gen" and ck["args"]["use_cal"] is False
        assert json.loads((tmp_path / "runs" / name / "args.json").read_text())["source"]["weights_bytes"] > 0


# ---------------------------------------------------------------- PPG2ABP (MD-ViSCo's implementation)
PPG2ABP_ARGS = dict(arch="ppg2abp", mode="reg", use_cal=False, encoder="none")


@MDV
def test_ppg2abp_has_our_regression_interface(synth):
    torch.manual_seed(0)
    m = build_model(dict(PPG2ABP_ARGS, outside_repo=os.environ["MDVISCO_REPO"]))
    n = lambda net: sum(p.numel() for p in net.parameters()) / 1e6
    assert 9 < n(m.approx) < 12 and 9 < n(m.refine) < 12                # about 10M each, as published (19.4M together)
    ppg, abp = torch.randn(2, 1, SEG_LEN), torch.randn(2, 1, SEG_LEN)
    out = m(None, None, ppg, torch.ones(2), torch.zeros(2, 2), torch.zeros(2))
    assert out.shape == (2, 1, SEG_LEN)

    levels, refined = m._both(ppg)                                      # five scales, the finest at the padded length
    assert [o.shape[-1] for o in levels] == [1280, 640, 320, 160, 80] and refined.shape[-1] == 1280
    (refined ** 2).mean().backward()                                    # the refinement loss must not reach the first network
    assert all(p.grad is None for p in m.approx.parameters()) and any(p.grad is not None for p in m.refine.parameters())
    m.zero_grad()
    loss = m.training_loss(ppg, abp)
    loss.backward()
    assert torch.isfinite(loss) and all(p.grad is not None for p in m.approx.parameters())

    ema = copy.deepcopy(m).eval()                                       # the training loop keeps such a copy
    ds = PulseDataset(synth, "test", pair="none", subset=4)
    res = predict(ema, PPG2ABP_ARGS, DataLoader(ds, batch_size=4), torch.device("cpu"), k=1)
    assert res["samples"].shape == (4, 1, 3) and np.isfinite(res["samples"]).all()


@MDV
@SLOW
def test_ppg2abp_trains_resumes_and_is_scored_like_a_stage1_model(synth, tmp_path):
    repo, run = os.environ["MDVISCO_REPO"], tmp_path / "ppg2abp"
    common = ("--data", synth, "--out", run, "--mode", "reg", "--arch", "ppg2abp", "--outside-repo", repo,
              "--bs", 8, "--val-every", 20, "--val-n", 12, "--workers", 0, "--warmup", 5)
    script("train.py", *common, "--steps", 20)
    recs = [json.loads(x) for x in (run / "log.jsonl").read_text().splitlines()]
    assert any("val" in r for r in recs) and (run / "best.pt").exists()
    assert "resumed from step 20" in script("train.py", *common, "--steps", 20, "--resume")      # as the job file calls it
    out = script("train.py", *common, "--steps", 40, "--resume", ok=False)                      # another budget is another run
    assert "different settings" in out
    script("evaluate.py", "--data", synth, "--ckpt", run / "best.pt", "--n", 12, "--bs", 6, "--workers", 0, "--out", tmp_path / "ev.json")
    ev = json.loads((tmp_path / "ev.json").read_text())
    assert ev["train_args"]["arch"] == "ppg2abp" and np.isfinite(ev["metrics"]["map"]["mae"])
    script("evaluate_shape.py", "--data", synth, "--ckpt", run / "best.pt", "--n", 12, "--stride", 1, "--bs", 6, "--workers", 0,
           "--out", tmp_path / "shape.json")
    assert json.loads((tmp_path / "shape.json").read_text())["family"] == "stage1"
    os.environ["P2A_OUTSIDE_PPG2ABP"] = repo                             # the clone found through the environment
    try:
        ck = torch.load(run / "best.pt", map_location="cpu", weights_only=False)
        ck["args"]["outside_repo"] = "/moved/away"
        torch.save(ck, tmp_path / "moved.pt")
        load_checkpoint(tmp_path / "moved.pt", torch.device("cpu"))
    finally:
        del os.environ["P2A_OUTSIDE_PPG2ABP"]
