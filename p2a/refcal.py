"""Stage 3: a cuff reading arrives together with the PPG that was recorded when it was taken.

In Stages 1 and 2 an earlier reading reaches the model as two numbers (SBP, DBP). A real monitor has
more than that: while the cuff inflates, the PPG keeps recording. Here every reading is a pair

    reference k = (PPG segment recorded with the reading,  SBP_k, DBP_k)

so the model can compare "PPG now" with "PPG when the pressure was known". The K references of an
example are a set: their order does not matter, and any of them can be absent.

    RefDataset   Stage 1 dataset + K reference segments of the same patient (PPG and reading each)
    RefEncoder   small CNN: reference PPG -> one vector and a feature map (PaPaGei can take its place)
    RefNet       the Stage 1 U-Net; the single calibration vector of M3 is replaced by
                   (1) a summary of the set of references, added to the embedding, and
                   (2) cross-attention at the bottleneck from the current segment to the reference PPGs
    --no-ref-ppg gives the control "readings only" (what M3 sees), in the same code and training setup

Time. If a split folder holds seg.npy (each segment's position in its patient's recording, written by
scripts/add_segment_order.py), references can be drawn from the PAST of the target only (pair='past'),
and the model can be told how old each reading is (--ref-age). One step of seg is one kept 10-s
segment, so "age" in minutes is a lower bound: PulseDB removed bad segments from each recording.

Nothing in Stage 1 or Stage 2 is changed by this file. Outputs have the Stage 1 format, so
scripts/reanalyze.py and scripts/steps_compare.py apply unchanged.
"""
import math
from pathlib import Path as FsPath

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import abp_to_z, z_to_abp
from .checker import derive_bp
from .corrupt import corrupt
from .data import PulseDataset, zscore
from .diffusion import Path, _b
from .unet1d import P2ANet, ResBlock, timestep_embedding


# ----------------------------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------------------------

class RefDataset(PulseDataset):
    """Each item has the Stage 1 fields plus K references:

        ref_ppg (K, L)   PPG of each reference segment, z-scored per segment (zeros where absent)
        ref_cal (K, 2)   the reading given to the model (SBP, DBP in z units; with --cal-noise, noisy)
        ref_bp  (K, 3)   the true SBP/DBP/MAP of each reference segment in mmHg
        ref_on  (K,)     1 = this reference exists
        ref_idx (K,)     row of each reference segment (-1 = none)
        ref_age (K,)     minutes between reference and target (> 0: the reference is older); 0 if unknown

    The first reference is the Stage 1 partner (PulseDataset._partner), so with pair='fixed' a model
    here is given exactly the reading that M3 was given for the same test segment. `cal`, `bp_cal`,
    `has_cal`, `cal_idx` describe that first reference.

    pair (as in Stage 1)   extra references k >= 2
        'random'           other random segments of the same patient, new on every call (training)
        'fixed'            seeded segments of the same patient
        'far'              the next most different segments of the same patient (by MAP)
        'other'            more segments of the same OTHER patient
    pair='past' (needs seg.npy): only segments recorded BEFORE the target.
        gap=None           training: K ages drawn log-uniformly between 1 and max_gap segments
        gap=G              evaluation: a reading every G segments, the newest G segments old; a reference
                           is given only if a segment within gap_tol * its wanted age exists
    p_wrong    each reference is, with this probability, replaced by a segment of another patient
               (its PPG and its reading), so that the model can learn not to trust every reference
    cal_noise  SD in mmHg of Gaussian error added to each reading the model is given

    A split may carry two optional files (written by scripts/merge_splits.py for a test set that comes
    with its own calibration set): targets.npy, True for the rows that are evaluated, and pool.npy, True
    for the rows a reference may be taken from. Without them every row is both.
    """

    def __init__(self, root, split, pair="random", seed=0, subset=None, k_ref=1, p_wrong=0.0, cal_noise=0.0,
                 gap=None, max_gap=360, gap_tol=0.25):
        super().__init__(root, split, pair=pair, seed=seed, subset=subset)
        assert k_ref >= 1 and pair in ("random", "fixed", "far", "other", "past")
        self.k_ref, self.p_wrong, self.cal_noise = int(k_ref), float(p_wrong), float(cal_noise)
        self.gap, self.max_gap, self.gap_tol = gap, int(max_gap), float(gap_tol)
        f = FsPath(root) / split / "seg.npy"
        self.seg = np.load(f).astype(np.int64) if f.exists() else None
        if self.seg is not None:
            assert self.seg.shape == self.subj.shape, (self.seg.shape, self.subj.shape)
        elif pair == "past":
            raise FileNotFoundError(f"{f} is missing: pair='past' needs the recording order "
                                    f"(scripts/add_segment_order.py)")
        self.fresh = pair == "random" or (pair == "past" and gap is None)     # new random references on every call
        d = FsPath(root) / split
        self.pool = np.load(d / "pool.npy").astype(bool) if (d / "pool.npy").exists() else None
        if (d / "targets.npy").exists():
            cand = np.flatnonzero(np.load(d / "targets.npy").astype(bool))
            self.index = cand if subset is None or subset >= len(cand) else \
                np.sort(np.random.default_rng(seed).choice(cand, subset, replace=False))
        assert self.pool is None or self.pool.shape == self.subj.shape

    def _members(self, anchor, i, also_not=-1):
        """Rows of the patient of `anchor` that may serve as a reference for target i."""
        g = self.group_of[anchor]
        m = self.order[self.start[g]:self.start[g + 1]]
        keep = (m != i) & (m != also_not)
        if self.pool is not None:
            keep &= self.pool[m]
        return m[keep]

    def _partner(self, i):
        """The first reference. Without a pool file this is exactly the Stage 1 partner."""
        if self.pool is None:
            return super()._partner(i)
        if self.pair == "other":
            rng = np.random.default_rng([self.seed, i])
            while True:
                j = int(rng.integers(len(self.subj)))
                if self.subj[j] != self.subj[i] and self.pool[j]:
                    return j
        m = self._members(i, i)
        if len(m) == 0:
            return -1
        if self.pair == "far":
            return int(m[int(np.abs(self.bp[m, 2] - self.bp[i, 2]).argmax())])
        rng = np.random.default_rng() if self.pair == "random" else np.random.default_rng([self.seed, i])
        return int(m[int(rng.integers(len(m)))])

    def _rng(self, i, salt):
        return np.random.default_rng() if self.fresh else np.random.default_rng([self.seed, i, salt])

    def _past(self, i):
        """References recorded before target i, nearest to the wanted ages (in segments)."""
        out = [-1] * self.k_ref
        members = self._members(i, i)
        earlier = members[self.seg[members] < self.seg[i]]
        if len(earlier) == 0:
            return out
        if self.gap is None:
            want = np.sort(np.exp(np.random.default_rng().uniform(0.0, np.log(self.max_gap), self.k_ref)))
        else:
            want = float(self.gap) * np.arange(1, self.k_ref + 1)
        age = (self.seg[i] - self.seg[earlier]).astype(np.float64)
        free = np.ones(len(earlier), dtype=bool)
        for k, w in enumerate(want):
            if not free.any():
                break
            d = np.where(free, np.abs(age - w), np.inf)
            j = int(d.argmin())
            if self.gap is not None and d[j] > max(1.0, self.gap_tol * w):
                continue                    # the recording has no segment close enough to this age
            out[k], free[j] = int(earlier[j]), False
        return out

    def _partners(self, i):
        """(rows of the K references, their ages in minutes). The ages are taken before a wrong reference
        is swapped in: a reading from the wrong patient still carries a plausible time stamp."""
        if self.pair == "past":
            out = self._past(i)
            if self.gap is not None and out[0] < 0:
                out = [-1] * self.k_ref     # without the newest reading the example has no reference at all
        else:
            out = [-1] * self.k_ref
            j0 = self._partner(i)
            if j0 >= 0:
                out[0] = j0
                if self.k_ref > 1:
                    anchor = j0 if self.pair == "other" else i       # the patient whose other segments are used
                    members = self._members(anchor, i, also_not=j0)
                    if self.pair == "far":
                        far = np.argsort(-np.abs(self.bp[members, 2] - self.bp[i, 2]), kind="stable")
                        extra = members[far][:self.k_ref - 1]
                    else:
                        extra = self._rng(i, 1).choice(members, size=min(self.k_ref - 1, len(members)), replace=False)
                    out[1:1 + len(extra)] = [int(j) for j in extra]
        age = np.zeros(self.k_ref, dtype=np.float32)
        if self.seg is not None:
            for k, j in enumerate(out):
                if j >= 0 and self.subj[j] == self.subj[i]:
                    age[k] = (self.seg[i] - self.seg[j]) * (10.0 / 60.0)
        if self.p_wrong > 0:
            rng = self._rng(i, 2)
            for k, j in enumerate(out):
                if j >= 0 and rng.random() < self.p_wrong:
                    while True:
                        j = int(rng.integers(len(self.subj)))
                        if self.subj[j] != self.subj[i]:
                            break
                    out[k] = j
        return out, age

    def __getitem__(self, k):
        i = int(self.index[k])
        js, ref_age = self._partners(i)
        ref_ppg = np.zeros((self.k_ref, self.ppg.shape[1]), dtype=np.float32)
        ref_bp = np.zeros((self.k_ref, 3), dtype=np.float32)
        ref_cal = np.zeros((self.k_ref, 2), dtype=np.float32)
        rng = self._rng(i, 3) if self.cal_noise > 0 else None
        for r, j in enumerate(js):
            if j < 0:
                continue
            ref_ppg[r] = zscore(np.asarray(self.ppg[j], dtype=np.float32))
            ref_bp[r] = self.bp[j, :3]
            given = ref_bp[r, :2] + (rng.normal(0.0, self.cal_noise, 2) if rng is not None else 0.0)
            ref_cal[r] = abp_to_z(given)
        on = np.array([j >= 0 for j in js], dtype=np.float32)
        return {
            "ppg": torch.from_numpy(zscore(np.asarray(self.ppg[i], dtype=np.float32)))[None],
            "abp": torch.from_numpy(abp_to_z(np.asarray(self.abp[i], dtype=np.float32)))[None],
            "bp": torch.from_numpy(np.asarray(self.bp[i, :3], dtype=np.float32)),
            "idx": i,
            "ref_ppg": torch.from_numpy(ref_ppg),
            "ref_cal": torch.from_numpy(ref_cal),
            "ref_bp": torch.from_numpy(ref_bp),
            "ref_on": torch.from_numpy(on),
            "ref_idx": torch.tensor(js, dtype=torch.long),
            "ref_age": torch.from_numpy(ref_age),
            "cal": torch.from_numpy(ref_cal[0].copy()),
            "bp_cal": torch.from_numpy(ref_bp[0].copy()),
            "has_cal": torch.tensor(float(on[0])),
            "cal_idx": js[0],
        }


def write_order(root, split, seg):
    """Save the recording order of a split (used by tests and synthetic data)."""
    np.save(FsPath(root) / split / "seg.npy", np.asarray(seg, dtype=np.int32))


# ----------------------------------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------------------------------

class RefEncoder(nn.Module):
    """PPG (N, 1, L) -> (vector (N, vec_dim), feature map (N, map_dim, ceil(L / 8))).
    Same interface as p2a.encoders.PPGEncoder, so PaPaGei can be used in its place."""

    def __init__(self, width=64, vec_dim=256):
        super().__init__()
        c = (width // 2, width, 2 * width)

        def block(cin, cout):
            return nn.Sequential(nn.Conv1d(cin, cout, 7, stride=2, padding=3), nn.GroupNorm(8, cout), nn.SiLU(),
                                 nn.Conv1d(cout, cout, 3, padding=1), nn.GroupNorm(8, cout), nn.SiLU())

        self.net = nn.Sequential(block(1, c[0]), block(c[0], c[1]), block(c[1], c[2]))
        self.head = nn.Linear(2 * c[2], vec_dim)
        self.vec_dim, self.map_dim = vec_dim, c[2]

    def forward(self, ppg):
        pad = (-ppg.shape[-1]) % 8
        h = self.net(F.pad(ppg, (0, pad), mode="reflect") if pad else ppg)
        return self.head(torch.cat([h.mean(-1), h.amax(-1)], dim=1)), h


class RefNet(P2ANet):
    """forward(x_t, t, ppg, ppg_on, ref_ppg, ref_cal, ref_on, ref_ppg_on) -> waveform or v-prediction.

    ref_ppg (B,K,L), ref_cal (B,K,2), ref_on (B,K): 1 = this reference is given,
    ref_ppg_on (B,K): 1 = its PPG is given too (0 = the reading alone, as in M3).

    Summary path.   u_k = phi([reading_k, enc(ref PPG_k), enc(PPG now)]);  r = rho(mean of u_k over the
                    references given, how many were given);  r is added to the embedding. With no
                    reference a learned vector takes its place.
    Attention path. The reference feature maps, each tagged with its reading, are the keys of one
                    cross-attention layer at the U-Net bottleneck; its output layer starts at zero.
    Neither path depends on the order of the references.
    """

    def __init__(self, generative=True, k_ref=1, ref_ppg=True, ref_attn=True, ref_enc="small", ref_age=False,
                 base=64, encoder=None, **kw):
        super().__init__(generative=generative, use_cal=False, base=base, encoder=encoder, **kw)
        assert ref_enc in ("small", "shared")
        self.k_ref, self.use_ref_ppg = int(k_ref), bool(ref_ppg)
        self.use_ref_attn = bool(ref_ppg and ref_attn)
        self.use_age = bool(ref_age)
        d = self.emb_dim
        self.ref_enc = None
        if self.use_ref_ppg:
            if ref_enc == "shared":
                assert encoder is not None, "--ref-enc shared needs --encoder (PaPaGei encodes current and reference PPG)"
                vec_dim, map_dim = encoder.vec_dim, encoder.map_dim
            else:
                self.ref_enc = RefEncoder()
                vec_dim, map_dim = self.ref_enc.vec_dim, self.ref_enc.map_dim
            self.ref_vec = nn.Linear(vec_dim, d)
        self.cal_in = nn.Linear(2, d)
        if self.use_age:
            self.age_in = nn.Linear(2, d)
        self.phi = nn.Sequential(nn.Linear(d * (3 if self.use_ref_ppg else 1) + 1, d), nn.SiLU(), nn.Linear(d, d))
        self.rho = nn.Sequential(nn.Linear(d + 1, d), nn.SiLU(), nn.Linear(d, d))
        self.ref_null = nn.Parameter(torch.zeros(d))
        if self.use_ref_attn:
            c = self.mid1.c1.out_channels
            self.tok_proj = nn.Conv1d(map_dim, c, 1)
            self.tok_cal = nn.Linear(2, c)
            if self.use_age:
                self.tok_age = nn.Linear(2, c)
            self.tok_null = nn.Parameter(torch.zeros(1, 1, c))      # always visible, so attention never has zero keys
            self.xattn_norm = nn.GroupNorm(8, c)
            self.xattn = nn.MultiheadAttention(c, 4, batch_first=True)
            self.xattn_out = nn.Linear(c, c)
            nn.init.zeros_(self.xattn_out.weight)                   # the attention path starts as a no-op
            nn.init.zeros_(self.xattn_out.bias)

    @staticmethod
    def age_features(ref_age):
        """(B,K) minutes, signed -> (B,K,2): [log-scaled size, sign]. 0 minutes = age unknown."""
        return torch.stack([torch.log1p(ref_age.abs()) / math.log1p(120.0), torch.sign(ref_age)], dim=-1)

    def forward(self, x_t, t, ppg, ppg_on, ref_ppg, ref_cal, ref_on, ref_ppg_on=None, ref_age=None):
        b, _, n = ppg.shape
        on = ppg_on.view(b, 1, 1).to(ppg.dtype)
        feats = [ppg * on, on.expand(b, 1, n)]
        if self.generative:
            feats.insert(0, x_t)
        x = torch.cat(feats, dim=1)
        pad = (-n) % self.down_factor
        if pad:
            x = F.pad(x, (0, pad), mode="reflect")

        if self.generative:
            emb = self.time_mlp(timestep_embedding(t, self.emb_dim))
        else:
            emb = torch.zeros(b, self.emb_dim, device=ppg.device, dtype=ppg.dtype)
        enc_map = vec_now = None
        if self.encoder is not None:                                 # PaPaGei on the current PPG, as in M2
            vec_now, enc_map = self.encoder(ppg)
            emb = emb + on.view(b, 1) * self.enc_vec(vec_now) + (1 - on.view(b, 1)) * self.enc_vec_null
            enc_map = enc_map * on

        # ---- references -------------------------------------------------------------------------
        k = ref_cal.shape[1]
        r_on = ref_on.to(ppg.dtype)
        parts = [self.cal_in(ref_cal)]
        age = None
        if self.use_age:
            age = self.age_features(torch.zeros_like(r_on) if ref_age is None else ref_age.to(ppg.dtype))
            parts[0] = parts[0] + self.age_in(age)
        tokens = mask = None
        if self.use_ref_ppg:
            rp_on = r_on if ref_ppg_on is None else r_on * ref_ppg_on.to(ppg.dtype)
            enc = self.ref_enc if self.ref_enc is not None else self.encoder
            v_ref, m_ref = enc(ref_ppg.reshape(b * k, 1, n))
            if self.ref_enc is not None:
                vec_now = enc(ppg)[0]
            gate = rp_on[..., None]
            v_now = (self.ref_vec(vec_now) * on.view(b, 1))[:, None]
            parts += [self.ref_vec(v_ref).view(b, k, -1) * gate, v_now * gate, gate]
            if self.use_ref_attn:
                tok = self.tok_proj(m_ref)                           # (B*K, C, T)
                steps = tok.shape[-1]
                tag = self.tok_cal(ref_cal) if age is None else self.tok_cal(ref_cal) + self.tok_age(age)
                tok = tok.view(b, k, -1, steps) + tag[..., None]
                tok = tok.permute(0, 1, 3, 2).reshape(b, k * steps, -1)
                tokens = torch.cat([self.tok_null.expand(b, -1, -1).to(tok.dtype), tok], dim=1)
                mask = torch.cat([torch.zeros(b, 1, dtype=torch.bool, device=ppg.device),
                                  (rp_on <= 0)[..., None].expand(b, k, steps).reshape(b, k * steps)], dim=1)
        else:
            parts.append(torch.zeros(b, k, 1, device=ppg.device, dtype=ppg.dtype))
        u = self.phi(torch.cat([p.float() for p in parts], dim=-1))
        cnt = r_on.sum(1, keepdim=True)
        pooled = (u * r_on[..., None]).sum(1) / cnt.clamp(min=1)
        r = self.rho(torch.cat([pooled.float(), cnt / self.k_ref], dim=-1))
        has = (cnt > 0).to(ppg.dtype)
        emb = emb + has * r + (1 - has) * self.ref_null

        # ---- U-Net ------------------------------------------------------------------------------
        h = self.inp(x)
        skips = [h]
        for m in self.down:
            h = m(h, emb) if isinstance(m, ResBlock) else m(h)
            skips.append(h)
        if enc_map is not None:
            h = h + self.enc_map(F.interpolate(enc_map, size=h.shape[-1], mode="linear", align_corners=False))
        h = self.mid_attn(self.mid1(h, emb))
        if tokens is not None:
            q = self.xattn_norm(h).transpose(1, 2)
            tokens = tokens.to(q.dtype)
            a, _ = self.xattn(q, tokens, tokens, key_padding_mask=mask, need_weights=False)
            h = h + self.xattn_out(a).transpose(1, 2)
        h = self.mid2(h, emb)
        for m in self.up:
            h = m(torch.cat([h, skips.pop()], dim=1), emb) if isinstance(m, ResBlock) else m(h)
        return self.out(h)[..., :n]


def build_ref(a, pretrained=True):
    """a: argparse namespace or dict of the training args (stored inside every checkpoint)."""
    a = a if isinstance(a, dict) else vars(a)
    encoder = None
    if a["encoder"] != "none":
        from .encoders import PPGEncoder
        encoder = PPGEncoder(a["papagei_repo"], a["papagei_weights"] if pretrained else None,
                             mode=a["encoder"], rank=a["lora_rank"], load=pretrained)
    return RefNet(generative=a["mode"] == "gen", k_ref=a["refs"], ref_ppg=not a["no_ref_ppg"],
                  ref_attn=not a["no_ref_attn"], ref_enc=a["ref_enc"], ref_age=a.get("ref_age", False),
                  base=a["base"], encoder=encoder)


def load_ref(path, device, ema=True):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = build_ref(ck["args"], pretrained=False)
    model.load_state_dict(ck["ema" if ema and "ema" in ck else "model"])
    return model.to(device).eval(), ck["args"]


# ----------------------------------------------------------------------------------------------
# Training
# ----------------------------------------------------------------------------------------------

def ref_dropout(ref_on, p_drop_cal=0.3, p_drop_refppg=0.2, generator=None):
    """Which references an example is trained with. ref_on (B,K) = references that exist.
        with probability p_drop_cal     no reference at all (the model must work from the PPG alone)
        otherwise                       the first n references, n uniform in 1..K
        with probability p_drop_refppg  the readings without their PPG (what M3 sees)
    Returns (ref_on, ref_ppg_on), both (B,K)."""
    b, k = ref_on.shape
    dev = ref_on.device
    rnd = lambda *s: torch.rand(*s, generator=generator, device=dev)
    n = torch.randint(1, k + 1, (b,), generator=generator, device=dev)
    keep = (torch.arange(k, device=dev)[None] < n[:, None]).float()
    some = (rnd(b) >= p_drop_cal).float()[:, None]
    on = ref_on * keep * some
    return on, on * (rnd(b) >= p_drop_refppg).float()[:, None]


def ref_loss(model, path, batch, p_drop_cal=0.3, p_drop_refppg=0.2):
    """Regression: mean absolute error of the waveform. Generation: squared error of the v-prediction.
    The current PPG is always given (Stage 3 asks about the references, not about hiding the PPG)."""
    x0, ppg = batch["abp"], batch["ppg"]
    b = x0.shape[0]
    one = torch.ones(b, device=x0.device)
    ref_on, rp_on = ref_dropout(batch["ref_on"], p_drop_cal, p_drop_refppg)
    if not model.generative:
        pred = model(None, None, ppg, one, batch["ref_ppg"], batch["ref_cal"], ref_on, rp_on, batch.get("ref_age"))
        return (pred.float() - x0).abs().mean()
    t = torch.rand(b, device=x0.device)
    eps = torch.randn_like(x0)
    a, s = path.alpha_sigma(_b(t, x0))
    out = model(a * x0 + s * eps, t, ppg, one, batch["ref_ppg"], batch["ref_cal"], ref_on, rp_on, batch.get("ref_age"))
    return ((out.float() - path.target(x0, eps, _b(t, x0))) ** 2).mean()


# ----------------------------------------------------------------------------------------------
# Generation and scoring
# ----------------------------------------------------------------------------------------------

def shown_reading(res):
    """(N,3) SBP, DBP, MAP of the newest reading as the model was shown it; `res` is the output of
    predict_ref or a file written by scripts/evaluate_ref.py. Without cuff error this is the true reading
    (`cal`). A cuff error on SBP and DBP (cal_given differs from cal) moves the MAP by
    (error_SBP + 2 * error_DBP) / 3, the usual cuff formula, since the model is never shown a MAP."""
    keys = res.files if hasattr(res, "files") else res
    cal = np.asarray(res["cal"], dtype=np.float64)
    if "cal_given" not in keys:
        return cal
    err = np.asarray(res["cal_given"][:, 0], dtype=np.float64) - cal[:, :2]
    if np.abs(err).max() < 1e-3:
        return cal
    return cal + np.stack([err[:, 0], err[:, 1], (err[:, 0] + 2 * err[:, 1]) / 3], axis=1)


@torch.no_grad()
def ref_sample(model, path, ppg, ref_ppg, ref_cal, ref_on, ref_ppg_on, ref_age=None, steps=50, generator=None):
    """One draw of the ABP waveform (same deterministic sampler as Stage 1, no guidance weights)."""
    x = torch.randn(ppg.shape, device=ppg.device, generator=generator)
    one = torch.ones(ppg.shape[0], device=ppg.device)
    ts = torch.linspace(1.0, 0.0, steps + 1, device=ppg.device)
    for i in range(steps):
        t = ts[i].expand(ppg.shape[0])
        out = model(x, t, ppg, one, ref_ppg, ref_cal, ref_on, ref_ppg_on, ref_age).float()
        x0, eps = path.to_x0_eps(x, out, _b(t, x))
        a, s = path.alpha_sigma(ts[i + 1])
        x = a * x0 + s * eps
    return x


@torch.no_grad()
def predict_ref(model, args, loader, device, k=19, steps=50, n_ref=None, use_ref_ppg=True, with_cal=True,
                kind="clean", severity=0.0, n_jobs=1, seed=0, max_n=None, keep_waves=0):
    """Run the model over a loader and read SBP/DBP/MAP off every output waveform with the checker.
    n_ref: give only the first n references (None = all the loader provides); use_ref_ppg=False gives
    the readings without their PPG; with_cal=False gives no reference at all.
    Returns the arrays of p2a.evalcore.predict plus ref_idx (N,K), cal_given (N,K,2) in mmHg, ref_age (N,K)
    in minutes, n_ref (N,) references given and ref_avail (N,) = the loader had a reference for the segment.
    keep_waves=n also returns `waves` (n, 1 + K, L) in mmHg for the first n segments: the truth, then the draws."""
    args = args if isinstance(args, dict) else vars(args)
    path = Path(args.get("path", "cosine"))
    gen = torch.Generator(device=device).manual_seed(seed)
    out = dict(samples=[], truth=[], cal=[], has_cal=[], wave_mae=[], flat=[], idx=[], ref_idx=[], cal_given=[],
               n_ref=[], ref_age=[], ref_avail=[], waves=[])
    amp = torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.type == "cuda")
    done = 0
    for batch in loader:
        ppg = corrupt(batch["ppg"].to(device), kind, severity, gen)
        ref_ppg, ref_cal, ref_on, ref_age = (batch[key].to(device) for key in ("ref_ppg", "ref_cal", "ref_on", "ref_age"))
        out["ref_avail"].append(batch["ref_on"][:, 0].numpy())
        if not with_cal:
            ref_on = torch.zeros_like(ref_on)
        elif n_ref is not None:
            ref_on = ref_on * (torch.arange(ref_on.shape[1], device=device)[None] < n_ref).float()
        rp_on = ref_on if use_ref_ppg else torch.zeros_like(ref_on)
        with amp:
            if args["mode"] == "gen":
                waves = torch.cat([ref_sample(model, path, ppg, ref_ppg, ref_cal, ref_on, rp_on, ref_age, steps, gen).float()
                                   for _ in range(k)], dim=1)                         # (B, K, L)
            else:
                waves = model(None, None, ppg, torch.ones(len(ppg), device=device), ref_ppg, ref_cal, ref_on, rp_on,
                              ref_age).float()
        waves = z_to_abp(waves).cpu().numpy()
        truth_wave = z_to_abp(batch["abp"][:, 0].numpy())
        bp = derive_bp(waves, n_jobs=n_jobs)
        out["samples"].append(bp[..., :3])
        out["flat"].append(bp[..., 3] == 0)
        out["wave_mae"].append(np.abs(waves.mean(1) - truth_wave).mean(-1))
        out["truth"].append(batch["bp"].numpy())
        out["cal"].append(batch["bp_cal"].numpy())
        out["has_cal"].append((ref_on.sum(1) > 0).float().cpu().numpy())
        out["n_ref"].append(ref_on.sum(1).cpu().numpy())
        out["idx"].append(np.asarray(batch["idx"]))
        out["ref_idx"].append(batch["ref_idx"].numpy())
        out["ref_age"].append(batch["ref_age"].numpy())
        out["cal_given"].append(z_to_abp(batch["ref_cal"].numpy()))
        if keep_waves and done < keep_waves:
            out["waves"].append(np.concatenate([truth_wave[:, None], waves], axis=1).astype(np.float32))
        done += len(ppg)
        if max_n and done >= max_n:
            break
    waves = out.pop("waves")
    res = {key: np.concatenate(v) for key, v in out.items()}
    if waves:
        res["waves"] = np.concatenate(waves)[:keep_waves]
    return res
