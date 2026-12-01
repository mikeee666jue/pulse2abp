"""Models from other groups, run inside this project's evaluation.

None of their code is copied into this repository. Each wrapper imports the model classes from a clone of
the other group's repository (the path is given at run time and stored in the checkpoint) and gives them
the interface of a Stage 1 model, so scripts/evaluate.py, scripts/evaluate_shape.py and
scripts/diff_baseline.py score them on the same segments with the same checker as every model of ours.

  unicardio   UniCardio (Chen, Miao et al. 2025; github.com/thu-ml/UniCardio, MIT licence): a diffusion
              transformer over PPG, ECG and blood pressure, pre-trained by its authors on the Cuffless BP
              (UCI) recordings. Used with the authors' released weights and the authors' own sampler.
              It is NOT trained or fine-tuned here: this is their model as released, on data it has not seen.
  ppg2abp     PPG2ABP (Ibtehaz et al. 2022): an approximation network (a deeply supervised U-Net) followed
              by a refinement network (a 1D MultiResUNet). The two network classes are the PyTorch
              implementation in the MD-ViSCo repository (Meyer et al. 2026; github.com/fr-meyer/MD-ViSCo,
              MIT licence), which its authors used as their PPG2ABP baseline on PulseDB. Trained here, on our
              training split, by scripts/train.py --arch ppg2abp (our optimiser, schedule and step budget,
              not the original 100-epoch recipe).

What each wrapper has to translate is written next to it. In short:
  * UniCardio works on 4 s windows (500 samples) with PPG scaled to [-1, 1] per window and pressure as
    (mmHg - 100) / 50. A 10 s segment is cut into three windows that share 1 s with their neighbour, each
    window is sampled on its own, and the three are joined with a linear cross-fade over the shared second.
  * PPG2ABP's networks halve the length four times, so the 1250 samples are extended to 1280 by mirroring
    15 samples at each end (1280 is the length MD-ViSCo uses for PulseDB) and cut back afterwards.
"""
import importlib
import os
import sys
import types
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import SEG_LEN, abp_to_z

ARCHS = ("unicardio", "ppg2abp")


def repo_of(a):
    """Where the other group's code is: the environment variable P2A_OUTSIDE_<ARCH> if set (a clone in
    another place than at training time), else the path stored in the arguments."""
    repo = os.environ.get(f"P2A_OUTSIDE_{a['arch'].upper()}") or a.get("outside_repo")
    if not repo or not Path(repo).is_dir():
        raise SystemExit(f"--arch {a['arch']}: no clone of its repository at {repo!r}. Pass --outside-repo, or set "
                         f"P2A_OUTSIDE_{a['arch'].upper()} (the README's section on models of other groups says where the clones go).")
    return str(Path(repo).resolve())


def build_outside(a):
    """a: dict of the arguments stored in a checkpoint (or given to scripts/train.py)."""
    if a["arch"] == "unicardio":
        return UniCardio(repo_of(a), sampler=a.get("uc_sampler", "ddpm"), sample_steps=a.get("uc_steps", 6),
                         win_bs=a.get("uc_win_bs", 32))
    if a["arch"] == "ppg2abp":
        return PPG2ABP(repo_of(a))
    raise SystemExit(f"unknown --arch {a['arch']!r}; known: unet (ours), " + ", ".join(ARCHS))


# ----------------------------------------------------------------------------------------------
# UniCardio
# ----------------------------------------------------------------------------------------------
UC_WIN = 500                              # 4 s at 125 Hz, the only length the released model accepts
UC_STARTS = (0, 375, 750)                 # three windows over the 10 s segment; neighbours share 125 samples
UC_OVERLAP = UC_WIN - (UC_STARTS[1] - UC_STARTS[0])
UC_BP_MEAN, UC_BP_STD = 100.0, 50.0       # the authors' scaling of pressure (base_model/train_original.py)
assert UC_STARTS[-1] + UC_WIN == SEG_LEN and UC_OVERLAP == 125


def uc_windows(x):
    """(B, 1, L) -> (B * 3, 1, 500): the three windows of every segment, in order."""
    return torch.stack([x[:, :, s:s + UC_WIN] for s in UC_STARTS], dim=1).reshape(-1, 1, UC_WIN)


def uc_unit(w, eps=1e-6):
    """Scale every window to [-1, 1] by its own minimum and maximum, as the authors do for PPG and ECG.
    The result does not depend on how the segment was scaled before (z-scored or 0..1)."""
    lo, hi = w.amin(-1, keepdim=True), w.amax(-1, keepdim=True)
    return -1 + 2 * (w - lo) / (hi - lo + eps)


def uc_stitch(w):
    """(B, 3, 500) -> (B, L): join the windows, cross-fading linearly over the second two neighbours share.
    The weights of the windows add up to 1 at every sample, so windows that agree are returned unchanged."""
    b = w.shape[0]
    ramp = (torch.arange(UC_OVERLAP, device=w.device, dtype=w.dtype) + 0.5) / UC_OVERLAP
    out = torch.zeros(b, SEG_LEN, device=w.device, dtype=w.dtype)
    for j, s in enumerate(UC_STARTS):
        weight = torch.ones(UC_WIN, device=w.device, dtype=w.dtype)
        if j > 0:
            weight[:UC_OVERLAP] = ramp
        if j < len(UC_STARTS) - 1:
            weight[-UC_OVERLAP:] = 1 - ramp
        out[:, s:s + UC_WIN] += w[:, j] * weight
    return out


def _import_unicardio(repo):
    """The authors' model file and its configuration, from the clone. The file imports a few packages at
    the top that the model itself never uses; any of those that is not installed is replaced by an empty
    stand-in so that importing does not fail."""
    import yaml
    base = Path(repo) / "base_model"
    if not (base / "diffusion_model_no_compress_final.py").exists():
        raise SystemExit(f"{repo} is not a clone of github.com/thu-ml/UniCardio (no base_model/diffusion_model_no_compress_final.py)")
    for name in ("mat73", "scipy.io", "sklearn.model_selection"):
        try:
            importlib.import_module(name)
        except Exception:                                   # noqa: BLE001  (unused by the model; see the docstring)
            stub = types.ModuleType(name)
            stub.train_test_split = None
            sys.modules[name] = stub
    if str(base) not in sys.path:
        sys.path.insert(0, str(base))
    mod = importlib.import_module("diffusion_model_no_compress_final")
    cfg = yaml.safe_load((base / "base_no_compress_original.yaml").read_text())
    return mod, cfg


class UniCardio(nn.Module):
    """The authors' network (`CSDI_base`) and sampler, called as their own test script calls them
    (task '01': PPG given, blood pressure generated), behind the two methods the evaluation needs.

    sampler   'ddpm': the 50-step sampler their released test script uses.
              'ddim': their fast sampler with `sample_steps` steps (6 in their paper).
    win_bs    windows per forward pass. The network attends over 2,000 positions (four signals of 500),
              which costs memory with the square of that; 32 windows fit a 48 GB card with room to spare.
              The environment variable P2A_UC_WIN_BS overrides it.
    """

    def __init__(self, repo, sampler="ddpm", sample_steps=6, win_bs=32):
        super().__init__()
        assert sampler in ("ddpm", "ddim"), sampler
        mod, cfg = _import_unicardio(repo)
        self.net = mod.CSDI_base(cfg, torch.device("cpu"), L=4 * UC_WIN)
        self.sampler, self.sample_steps = sampler, int(sample_steps)
        self.win_bs = int(os.environ.get("P2A_UC_WIN_BS", win_bs))

    def _on(self, device):
        """Their modules remember the device in a plain attribute set at construction, and keep the
        attention masks as plain tensors; point both at the device the input is on."""
        for m in self.net.modules():
            if hasattr(m, "device") and not isinstance(getattr(type(m), "device", None), property):
                m.device = device
        for name in ("mask1", "mask2", "mask3", "mask12", "mask23", "mask13", "mask123"):
            if hasattr(self.net, name):
                setattr(self.net, name, getattr(self.net, name).to(device))

    @torch.no_grad()
    def draw(self, ppg, gen=None):
        """One sampled arterial pressure waveform per segment.
        ppg (B, 1, L), any per-segment scaling. Returns (B, 1, L) in this project's units (p2a.abp_to_z).
        Their sampler draws its noise from PyTorch's global random state; it is seeded here from `gen`, so
        a run with the same seed gives the same draws."""
        device = ppg.device
        self._on(device)
        if gen is not None:
            torch.manual_seed(int(torch.randint(0, 2 ** 31 - 1, (1,), generator=gen, device=gen.device)))
        w = uc_unit(uc_windows(ppg.float()))
        out = []
        with torch.autocast(device_type=device.type, enabled=False):      # as released: single precision
            for i in range(0, len(w), self.win_bs):
                chunk = w[i:i + self.win_bs]
                given = torch.zeros(len(chunk), 1, 4 * UC_WIN, device=device)     # [PPG | BP | ECG | unused]
                given[:, :, :UC_WIN] = chunk
                res = self.net(given, n_samples=1, model_flag="01", borrow_mode=0, train_gen_flag=1,
                               DDIM_flag=int(self.sampler == "ddim"), sample_steps=self.sample_steps)
                res = res[0] if isinstance(res, tuple) else res            # the fast sampler also returns its path
                out.append(res[:, 0, 0].float())
        mmhg = torch.cat(out) * UC_BP_STD + UC_BP_MEAN
        return abp_to_z(uc_stitch(mmhg.view(-1, len(UC_STARTS), UC_WIN)))[:, None]

    def forward(self, *args, **kwargs):
        raise RuntimeError("UniCardio is sampled with .draw(); p2a.evalcore.predict does that")


def load_unicardio_weights(model, weights):
    """Load the authors' released file into the wrapper; every weight of the network must be in the file
    and fit. Returns the names the file has beyond that (expected: none). The file is read with
    weights_only=True, so a file from the internet cannot run code while it is loaded."""
    sd = torch.load(weights, map_location="cpu", weights_only=True)
    if isinstance(sd, dict) and "state_dict" in sd:
        sd = sd["state_dict"]
    sd = {(k[len("module."):] if k.startswith("module.") else k): v for k, v in sd.items()}
    own = model.net.state_dict()
    missing = [k for k in own if k not in sd]
    wrong = [f"{k}: file {tuple(sd[k].shape)}, code {tuple(own[k].shape)}" for k in own if k in sd and sd[k].shape != own[k].shape]
    if missing or wrong:
        raise SystemExit("the released weights do not fit the code in the clone.\n  missing in the file: "
                         + ", ".join(missing[:12]) + ("..." if len(missing) > 12 else "") + "\n  different shape: "
                         + "; ".join(wrong[:12]))
    model.net.load_state_dict({k: sd[k] for k in own})
    return sorted(k for k in sd if k not in own)


# ----------------------------------------------------------------------------------------------
# PPG2ABP (the networks as implemented in the MD-ViSCo repository)
# ----------------------------------------------------------------------------------------------
def _import_mdvisco(repo):
    if not (Path(repo) / "src" / "model" / "ppg2abp.py").exists():
        raise SystemExit(f"{repo} is not a clone of github.com/fr-meyer/MD-ViSCo (no src/model/ppg2abp.py)")
    if repo not in sys.path:
        sys.path.insert(0, repo)
    try:
        mod = importlib.import_module("src.model.ppg2abp")
    except ModuleNotFoundError as e:
        raise SystemExit(f"importing MD-ViSCo's PPG2ABP failed: {e}. It needs the packages hydra-core and omegaconf "
                         "(pip install hydra-core omegaconf).") from e
    return mod.UNetDS64, mod.MultiResUNet1D


class PPG2ABP(nn.Module):
    """Approximation network -> refinement network, with the interface of this project's regression model.

    Training follows the PPG2ABP scheme inside one optimiser: the approximation network is trained with
    the absolute error at its five output scales (weights 1.0, 0.9, 0.8, 0.7, 0.6; coarser outputs are
    stretched to full length, as MD-ViSCo's deep-supervision loss does), the refinement network with the
    squared error of its output. The refinement network's input is cut off from the gradient, so each
    network is trained by its own loss only, as when the two are trained one after the other.
    """
    PAD = 15                                   # 1250 -> 1280 samples
    DS_WEIGHTS = (1.0, 0.9, 0.8, 0.7, 0.6)

    def __init__(self, repo):
        super().__init__()
        unet_ds64, multires = _import_mdvisco(repo)
        n = SEG_LEN + 2 * self.PAD
        self.approx = unet_ds64(base_channels=64, in_channels=1, out_channels=1, input_length=n, model_name="UNetDS64")
        self.refine = multires(alpha=2.5, in_channels=1, out_channels=1, input_length=n, model_name="MultiResUNet1D")

    @staticmethod
    def _batch(x):
        """The batch dictionary MD-ViSCo's models read: one source channel, all of it used."""
        b = x.shape[0]
        return {"x": x, "src_idxs": torch.zeros(b, 1, dtype=torch.long, device=x.device),
                "src_mask": torch.ones(b, 1, dtype=torch.bool, device=x.device),
                "tgt_idxs": torch.zeros(b, dtype=torch.long, device=x.device)}

    def _both(self, ppg):
        x = F.pad(ppg, (self.PAD, self.PAD), mode="reflect")
        levels = self.approx(self._batch(x))["predictions"]              # five scales, finest first
        refined = self.refine(self._batch(levels[0].detach()))["predictions"]
        return levels, refined

    def forward(self, x_t, t, ppg, w_ppg=None, cal=None, has_cal=None):
        """Same call as P2ANet in regression mode; only the PPG is used. Returns (B, 1, L)."""
        return self._both(ppg)[1][..., self.PAD:-self.PAD]

    def training_loss(self, ppg, abp):
        levels, refined = self._both(ppg)
        target = F.pad(abp, (self.PAD, self.PAD), mode="reflect")
        approx = sum(w * (F.interpolate(o.float(), size=target.shape[-1], mode="linear", align_corners=False) - target).abs().mean()
                     for w, o in zip(self.DS_WEIGHTS, levels))
        return approx + ((refined.float() - target) ** 2).mean()
