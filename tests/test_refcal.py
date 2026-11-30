"""Stage 3 checks (reference calibration). Run:  python -m pytest tests/test_refcal.py -q

The last two tests train small models with the real scripts (about 10 minutes on a CPU, a minute or two
on a GPU), so they only run when asked for:  P2A_SLOW=1 python -m pytest tests/test_refcal.py -q
They are the tests with a known answer: on synthetic data built so that the reference PPG reveals the
patient's pressure level, the model given the PPG must beat the model given the reading alone.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from p2a import SEG_LEN, abp_to_z                                                       # noqa: E402
from p2a.data import PulseDataset, make_synthetic, synth_segment, write_split           # noqa: E402
from p2a.diffusion import Path as GPath                                                 # noqa: E402
from p2a.refcal import (RefDataset, RefNet, predict_ref, ref_dropout, ref_loss,         # noqa: E402
                        ref_sample, write_order)


def ordered_synthetic(root, n_subj=(6, 3, 3), n_seg=60, rho=0.97, seed=0):
    """Synthetic recordings with a time order: each patient's pressure deviation is a slow random walk
    (correlation rho between neighbouring segments). Rows are shuffled within a patient, as in PulseDB,
    and seg.npy holds the true position of every row."""
    rng = np.random.default_rng(seed)
    sid = 0
    for split, ns in zip(("train", "val", "test"), n_subj):
        ppg, abp, subj, seg = [], [], [], []
        for _ in range(ns):
            level = np.clip(88 + 14 * rng.standard_normal(), 55, 130)
            pp, hr = np.clip(50 + 10 * rng.standard_normal(), 25, 90), np.clip(75 + 12 * rng.standard_normal(), 50, 110)
            delta = 9 * rng.standard_normal()
            rows = []
            for t in range(n_seg):
                rows.append(synth_segment(rng, level, pp, hr, delta) + (t,))
                delta = rho * delta + np.sqrt(1 - rho ** 2) * 9 * rng.standard_normal()
            for j in rng.permutation(n_seg):
                ppg.append(rows[j][0]); abp.append(rows[j][1]); seg.append(rows[j][2]); subj.append(sid)
            sid += 1
        write_split(root, split, np.array(ppg), np.array(abp), np.array(subj))
        write_order(root, split, seg)


def tiny(generative=False, **kw):
    """A small RefNet whose zero-initialised layers are perturbed, so that every input can show an effect."""
    torch.manual_seed(0)
    net = RefNet(generative=generative, base=8, mults=(1, 2), n_res=1, emb_dim=32, **kw).eval()
    with torch.no_grad():
        for p in net.parameters():
            p.add_(0.05 * torch.randn_like(p))
    return net


def inputs(b=3, k=3, n=256, seed=1):
    g = torch.Generator().manual_seed(seed)
    r = lambda *s: torch.randn(*s, generator=g)
    return dict(ppg=r(b, 1, n), ref_ppg=r(b, k, n), ref_cal=r(b, k, 2), ref_on=torch.ones(b, k),
                ref_age=10 * torch.rand(b, k, generator=g) + 0.2)


def run(net, d, **over):
    d = {**d, **over}
    b = d["ppg"].shape[0]
    with torch.no_grad():
        return net(None, None, d["ppg"], torch.ones(b), d["ref_ppg"], d["ref_cal"], d["ref_on"],
                   d.get("ref_ppg_on"), d.get("ref_age"))


@pytest.fixture(scope="module")
def synth(tmp_path_factory):
    root = tmp_path_factory.mktemp("synth")
    make_synthetic(root, n_subj=(6, 3, 3), seg_per_subj=12, seed=0)
    return root


@pytest.fixture(scope="module")
def ordered(tmp_path_factory):
    root = tmp_path_factory.mktemp("ordered")
    ordered_synthetic(root)
    return root


# ---------------------------------------------------------------------------------------------- data

def test_first_reference_is_the_stage1_reading(synth):
    """With pair='fixed' the first reference must be the segment whose reading M3 gets, so that results
    here and Stage 1 results are for the same test segments and the same readings."""
    old = PulseDataset(synth, "test", pair="fixed", seed=0, subset=20)
    new = RefDataset(synth, "test", pair="fixed", seed=0, subset=20, k_ref=3)
    again = RefDataset(synth, "test", pair="fixed", seed=0, subset=20, k_ref=3)
    for k in range(len(old)):
        a, b = old[k], new[k]
        assert a["idx"] == b["idx"] and a["cal_idx"] == b["cal_idx"] == int(b["ref_idx"][0])
        assert torch.equal(a["cal"], b["cal"]) and torch.equal(a["bp_cal"], b["bp_cal"])
        assert torch.equal(a["ppg"], b["ppg"]) and torch.equal(a["abp"], b["abp"]) and torch.equal(a["bp"], b["bp"])
        refs = b["ref_idx"].tolist()
        assert len(set(refs)) == 3 and b["idx"] not in refs and b["ref_on"].tolist() == [1, 1, 1]
        assert all(new.subj[j] == new.subj[b["idx"]] for j in refs)
        for r, j in enumerate(refs):            # every reference carries its own PPG and its own reading
            assert torch.allclose(b["ref_bp"][r], torch.from_numpy(new.bp[j, :3]))
            assert torch.allclose(b["ref_cal"][r], torch.from_numpy(abp_to_z(new.bp[j, :2])))
            assert torch.equal(b["ref_ppg"][r], new[list(new.index).index(j)]["ppg"][0]) if j in new.index else True
        assert torch.equal(b["ref_idx"], again[k]["ref_idx"]) and (b["ref_age"] == 0).all()   # no seg.npy: age unknown


def test_other_far_wrong_and_noisy_readings(synth):
    ds = RefDataset(synth, "test", pair="other", k_ref=3)
    for k in range(10):
        it = ds[k]
        s = {int(ds.subj[j]) for j in it["ref_idx"].tolist()}
        assert len(s) == 1 and s != {int(ds.subj[it["idx"]])}, "all references from one other patient"
    far = RefDataset(synth, "test", pair="far", k_ref=3)
    it = far[4]
    gap = np.abs(far.bp[it["ref_idx"].numpy(), 2] - far.bp[it["idx"], 2])
    same = np.where(far.subj == far.subj[it["idx"]])[0]
    all_gaps = np.sort(np.abs(far.bp[same, 2] - far.bp[it["idx"], 2]))[::-1]
    assert np.allclose(gap, all_gaps[:3]), "the three most different segments of the patient, most different first"

    wrong = RefDataset(synth, "train", pair="random", k_ref=2, p_wrong=1.0)
    assert all(wrong.subj[j] != wrong.subj[wrong[k]["idx"]] for k in range(8) for j in wrong[k]["ref_idx"].tolist())
    some = RefDataset(synth, "train", pair="fixed", k_ref=2, p_wrong=0.3)
    frac = np.mean([some.subj[j] != some.subj[i] for i in range(len(some)) for j in some[i]["ref_idx"].tolist()])
    assert 0.15 < frac < 0.45

    noisy = RefDataset(synth, "train", pair="fixed", k_ref=2, cal_noise=5.0)
    err = torch.stack([(noisy[k]["ref_cal"] - torch.from_numpy(abp_to_z(noisy[k]["ref_bp"][:, :2].numpy()))) * 30
                       for k in range(len(noisy))])
    assert 4.0 < float(err.std()) < 6.0 and abs(float(err.mean())) < 1.0, "the reading is off by about 5 mmHg"
    assert torch.equal(noisy[3]["ref_cal"], noisy[3]["ref_cal"]), "seeded when the references are fixed"
    assert torch.allclose(noisy[3]["bp_cal"], torch.from_numpy(noisy.bp[int(noisy[3]["ref_idx"][0]), :3]))


def test_references_from_the_past_only(ordered, synth):
    ds = RefDataset(ordered, "test", pair="past", gap=5, k_ref=3)       # a reading every 5 segments back
    n_none = 0
    for k in range(len(ds)):
        it = ds[k]
        i, refs, on = it["idx"], it["ref_idx"].tolist(), it["ref_on"].tolist()
        s = int(ds.seg[i])                                              # every earlier position 0..s-1 exists here
        for r, (j, want) in enumerate(zip(refs, (5, 10, 15))):
            if j >= 0:
                age = s - int(ds.seg[j])
                assert ds.subj[j] == ds.subj[i] and age >= 1, "same patient, recorded earlier"
                assert age == min(want, s) or r > 0, "the newest reading is the segment nearest to the wanted age"
                assert abs(age - want) <= max(1, 0.25 * want), "within the tolerance, else no reference"
                assert abs(float(it["ref_age"][r]) - age * 10 / 60) < 1e-5
        # wanted ages 5, 10, 15 with 25% tolerance: available from positions 4, 8 and 12 on
        assert on == [float(s >= 4), float(s >= 8), float(s >= 12)], (s, on)
        assert len({j for j in refs if j >= 0}) == sum(j >= 0 for j in refs)
        assert float(it["has_cal"]) == float(s >= 4)
        n_none += s < 4
    assert n_none == 3 * 4, "the first segments of a recording have no earlier reading"

    tr = RefDataset(ordered, "train", pair="past", k_ref=2, max_gap=30)
    ages, first = [], []
    for k in range(len(tr)):
        it = tr[k]
        for r, j in enumerate(it["ref_idx"].tolist()):
            if j >= 0:
                assert tr.seg[j] < tr.seg[it["idx"]]
                ages.append(int(tr.seg[it["idx"]] - tr.seg[j]))
        first.append(it["ref_idx"].tolist())
    assert 1 <= min(ages) and np.median(ages) < 15, "ages are log-uniform, so most references are recent"
    assert any(tr[k]["ref_idx"].tolist() != first[k] for k in range(30)), "new references on every call"
    with pytest.raises(FileNotFoundError):
        RefDataset(synth, "test", pair="past", gap=5)


def test_a_test_set_with_its_own_calibration_set(ordered, tmp_path):
    """scripts/merge_splits.py + RefDataset: only target rows are scored, references come from the pool only."""
    import shutil
    root = tmp_path / "root"
    shutil.copytree(ordered, root)
    d = root / "test"
    ppg, abp, meta, seg = np.load(d / "ppg.npy"), np.load(d / "abp.npy"), np.load(d / "meta.npz"), np.load(d / "seg.npy")
    rng = np.random.default_rng(0)
    is_t = np.zeros(len(seg), bool)
    for s in np.unique(meta["subj"]):
        is_t[rng.choice(np.flatnonzero(meta["subj"] == s), 6, replace=False)] = True
    t_rows, p_rows = np.flatnonzero(is_t), np.flatnonzero(~is_t)
    dup = t_rows[0]                                             # one target is also put into the pool
    p_rows = np.append(p_rows, dup)
    for name, rows in (("t", t_rows), ("c", p_rows)):
        write_split(root, name, ppg[rows], abp[rows], meta["subj"][rows])
        write_order(root, name, seg[rows])
    cmd = [sys.executable, str(ROOT / "scripts" / "merge_splits.py"), "--root", str(root), "--pool", "c", "--targets", "t", "--out", "m"]
    r = subprocess.run(cmd, capture_output=True, text=True)
    assert r.returncode == 0 and "MERGE_OK" in r.stdout, r.stdout + r.stderr
    assert "taken out of the pool): 1" in r.stdout and "also occur in split 'test': 3 of 3" in r.stdout
    assert "also occur in split 'train': 0 of 3" in r.stdout and "at least one earlier calibration row" in r.stdout
    assert subprocess.run(cmd, capture_output=True, text=True).returncode != 0          # no silent overwrite
    assert subprocess.run(cmd + ["--force"], capture_output=True, text=True).returncode == 0
    m = root / "m"
    targets, pool, mseg, msubj = np.load(m / "targets.npy"), np.load(m / "pool.npy"), np.load(m / "seg.npy"), np.load(m / "meta.npz")["subj"]
    n_p = len(p_rows)
    assert targets.sum() == len(t_rows) and pool.sum() == n_p - 1 and not (targets & pool).any()
    assert np.array_equal(np.load(m / "abp.npy"), np.concatenate([abp[p_rows], abp[t_rows]])) and np.array_equal(mseg, np.concatenate([seg[p_rows], seg[t_rows]]))

    ds = RefDataset(root, "m", pair="past", gap=4, k_ref=2)
    assert np.array_equal(ds.index, np.flatnonzero(targets))
    n_ref = 0
    for k in range(len(ds)):
        it = ds[k]
        i = it["idx"]
        cand = np.flatnonzero(pool & (msubj == msubj[i]) & (mseg < mseg[i]))      # brute force: earlier pool rows of the patient
        age = mseg[i] - mseg[cand]
        j = int(it["ref_idx"][0])
        if len(cand) and np.abs(age - 4).min() <= 1:
            assert j >= 0 and pool[j] and abs((mseg[i] - mseg[j]) - 4) == np.abs(age - 4).min()
            n_ref += 1
        else:
            assert j == -1 and it["ref_on"].sum() == 0
        assert all(pool[r] for r in it["ref_idx"].tolist() if r >= 0)
    assert n_ref > 5
    for pair in ("fixed", "far", "other"):
        ds = RefDataset(root, "m", pair=pair, k_ref=3)
        again = RefDataset(root, "m", pair=pair, k_ref=3)
        for k in range(len(ds)):
            it = ds[k]
            refs, i = it["ref_idx"].tolist(), it["idx"]
            assert len(set(refs)) == 3 and all(pool[r] for r in refs) and refs == again[k]["ref_idx"].tolist()
            assert all((msubj[r] == msubj[i]) == (pair != "other") for r in refs)
            assert len({int(msubj[r]) for r in refs}) == 1
            if pair == "far":
                own = np.flatnonzero(pool & (msubj == msubj[i]))
                gaps = np.sort(np.abs(ds.bp[own, 2] - ds.bp[i, 2]))[::-1]
                assert np.allclose(np.abs(ds.bp[refs, 2] - ds.bp[i, 2]), gaps[:3])
    few = RefDataset(root, "m", pair="fixed", subset=7)
    assert len(few) == 7 and targets[few.index].all() and np.array_equal(few.index, RefDataset(root, "m", pair="fixed", subset=7).index)


# ---------------------------------------------------------------------------------------------- model

@pytest.mark.parametrize("attn", [True, False])
def test_references_are_a_set(attn):
    net, d = tiny(k_ref=3, ref_attn=attn, ref_age=True), inputs()
    base = run(net, d)
    perm = [2, 0, 1]
    shuffled = run(net, {k: (v[:, perm] if k.startswith("ref_") else v) for k, v in d.items()})
    assert torch.allclose(base, shuffled, atol=1e-5), "the order of the references must not matter"

    on = torch.tensor([[1.0, 0, 1], [1, 1, 0], [0, 0, 1]])
    a = run(net, d, ref_on=on)
    junk = {k: torch.where(on.view(3, 3, *([1] * (v.dim() - 2))) > 0, v, v + 7.0) for k, v in d.items()
            if k in ("ref_ppg", "ref_cal", "ref_age")}
    assert torch.allclose(a, run(net, {**d, **junk}, ref_on=on), atol=1e-5), "an absent reference must not be read"
    assert not torch.allclose(a, base, atol=1e-3)

    none = torch.zeros(3, 3)
    assert torch.allclose(run(net, d, ref_on=none), run(net, inputs(seed=9), ppg=d["ppg"], ref_on=none), atol=1e-5)


def test_reading_without_its_ppg_and_age_input():
    net, d = tiny(k_ref=2, ref_age=True), inputs(k=2)
    off = torch.zeros(3, 2)
    a = run(net, d, ref_ppg_on=off)
    assert torch.allclose(a, run(net, d, ref_ppg_on=off, ref_ppg=d["ref_ppg"] + 3), atol=1e-5), "PPG off: its content is not read"
    assert not torch.allclose(a, run(net, d, ref_ppg_on=off, ref_cal=d["ref_cal"] + 1), atol=1e-3), "the reading still counts"
    assert not torch.allclose(a, run(net, d), atol=1e-3), "the reference PPG changes the output"
    assert not torch.allclose(run(net, d), run(net, d, ref_age=d["ref_age"] * 20), atol=1e-3), "the age is an input"
    no_age = tiny(k_ref=2)
    assert torch.allclose(run(no_age, d), run(no_age, d, ref_age=d["ref_age"] * 20)), "without --ref-age it is ignored"
    numbers = tiny(k_ref=2, ref_ppg=False)
    assert torch.allclose(run(numbers, d), run(numbers, d, ref_ppg=d["ref_ppg"] + 3)), "--no-ref-ppg never reads it"
    assert not hasattr(numbers, "xattn") and numbers.ref_enc is None


def test_shapes_mixed_precision_and_sampling():
    d = inputs(b=2, k=3, n=250)
    for gen in (False, True):
        net = tiny(generative=gen, k_ref=3, ref_age=True)
        x_t = torch.randn(2, 1, 250) if gen else None
        t = torch.rand(2) if gen else None
        with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
            out = net(x_t, t, d["ppg"], torch.ones(2), d["ref_ppg"], d["ref_cal"], d["ref_on"], None, d["ref_age"])
        assert out.shape == (2, 1, 250) and torch.isfinite(out.float()).all()
    net = tiny(generative=True, k_ref=3)
    g = torch.Generator().manual_seed(0)
    a = ref_sample(net, GPath("cosine"), d["ppg"], d["ref_ppg"], d["ref_cal"], d["ref_on"], d["ref_on"], steps=3, generator=g)
    b = ref_sample(net, GPath("linear"), d["ppg"], d["ref_ppg"], d["ref_cal"], d["ref_on"], d["ref_on"], steps=3, generator=g)
    assert a.shape == (2, 1, 250) and torch.isfinite(a).all() and torch.isfinite(b).all() and not torch.allclose(a, b)


def test_training_dropout_and_loss():
    g = torch.Generator().manual_seed(0)
    avail = torch.ones(20000, 3)
    avail[:, 2] = 0                                       # the data never had a third reference
    on, ppg_on = ref_dropout(avail, p_drop_cal=0.3, p_drop_refppg=0.2, generator=g)
    assert (on <= avail).all() and (ppg_on <= on).all()
    assert abs(float((on.sum(1) == 0).float().mean()) - 0.3) < 0.02
    some = on[on.sum(1) > 0]
    assert abs(float((some[:, 1] == 1).float().mean()) - 2 / 3) < 0.03, "n is uniform in 1..3; the first n are kept"
    assert (some[:, 0] == 1).all()
    assert abs(float((ppg_on.sum(1) == 0)[on.sum(1) > 0].float().mean()) - 0.2) < 0.02
    d = inputs(b=4, k=2, n=256)
    batch = dict(d, abp=torch.randn(4, 1, 256))
    for gen in (False, True):
        net = tiny(generative=gen, k_ref=2, ref_age=True).train()
        loss = ref_loss(net, GPath("cosine"), batch)
        loss.backward()
        assert torch.isfinite(loss) and all(p.grad is not None for n, p in net.named_parameters() if n.startswith("phi"))


def test_predict_gives_the_stage1_arrays(synth):
    ds = RefDataset(synth, "test", pair="fixed", subset=12, k_ref=2)
    loader = torch.utils.data.DataLoader(ds, batch_size=6)
    net = RefNet(generative=False, k_ref=2, base=8, mults=(1, 2), n_res=1, emb_dim=32).eval()
    args = dict(mode="reg", path="cosine")
    res = predict_ref(net, args, loader, torch.device("cpu"))
    assert set(res) >= {"samples", "truth", "cal", "has_cal", "wave_mae", "flat", "idx", "ref_idx", "cal_given", "ref_age"}
    assert res["samples"].shape == (12, 1, 3) and res["cal_given"].shape == (12, 2, 2)
    assert np.allclose(res["cal_given"][:, 0], res["cal"][:, :2], atol=1e-3), "no noise: the model is given the true reading"
    assert (res["has_cal"] == 1).all() and (res["n_ref"] == 2).all()
    one = predict_ref(net, args, loader, torch.device("cpu"), n_ref=1)
    off = predict_ref(net, args, loader, torch.device("cpu"), with_cal=False)
    assert (one["n_ref"] == 1).all() and (off["has_cal"] == 0).all() and (off["ref_avail"] == 1).all()
    gen = RefNet(generative=True, k_ref=2, base=8, mults=(1, 2), n_res=1, emb_dim=32).eval()
    res = predict_ref(gen, dict(mode="gen", path="cosine"), loader, torch.device("cpu"), k=3, steps=2)
    assert res["samples"].shape == (12, 3, 3)


@pytest.mark.skipif(not os.environ.get("PAPAGEI_REPO"), reason="set PAPAGEI_REPO to a clone of the PaPaGei repository")
def test_papagei_encodes_current_and_reference_ppg():
    from p2a.encoders import PPGEncoder
    enc = PPGEncoder(os.environ["PAPAGEI_REPO"], mode="scratch", load=False)
    net = RefNet(generative=False, k_ref=2, ref_enc="shared", encoder=enc, base=8, mults=(1, 2, 4, 4), n_res=1, emb_dim=32).eval()
    assert net.ref_enc is None
    d = inputs(b=2, k=2, n=1250)
    out = run(net, d)
    assert out.shape == (2, 1, 1250) and torch.isfinite(out).all()
    with pytest.raises(AssertionError):
        RefNet(generative=False, ref_enc="shared", base=8)


# ---------------------------------------------------------------------------------------------- recording order

def test_recording_order_from_a_pulsedb_info_file(tmp_path):
    """A subset file and its Info file laid out as PulseDB does (MATLAB v7.3). The subset holds patients in
    sorted order and each patient's rows in Info order; the Info file is not grouped by patient."""
    h5py = pytest.importorskip("h5py")
    rng = np.random.default_rng(0)
    names = ["p%03d_1" % s for s in (7, 2, 5, 9, 1, 4) for _ in range(8)]
    info_order = rng.permutation(len(names))
    names = [names[i] for i in info_order]                                   # Info rows: patients interleaved
    seg = rng.permutation(400)[:len(names)].astype(float)
    age = np.array([30 + int(nm[1:4]) for nm in names], float)
    male = np.array([int(nm[1:4]) % 2 for nm in names])
    t = np.arange(SEG_LEN) / 125
    sub = np.concatenate([[i for i, nm in enumerate(names) if nm == s] for s in sorted(set(names))])   # subset row -> Info row
    sig = np.empty((len(names), 3, SEG_LEN))
    for r, i in enumerate(sub):
        phi = (t * 1.2) % 1.0
        sig[r, 0] = np.exp(-0.5 * ((phi - 0.05) / 0.012) ** 2)
        sig[r, 1] = np.exp(-0.5 * ((phi - 0.25) / 0.08) ** 2)
        sig[r, 2] = 70 + 0.1 * seg[i] + 40 * np.exp(-0.5 * ((phi - 0.2) / 0.06) ** 2)
    sbp, dbp = sig[:, 2].max(1), sig[:, 2].min(1)

    def cells(f, group, name, values, text=False):
        ref = np.empty((1, len(values)), dtype=h5py.ref_dtype)
        for i, v in enumerate(values):
            data = np.array([[ord(ch)] for ch in v], dtype=np.uint16) if text else np.array([[v]], dtype=float)
            ref[0, i] = f["#refs#"].create_dataset(f"{name}{i}", data=data).ref
        group.create_dataset(name, data=ref)

    mat = tmp_path / "subset.mat"
    with h5py.File(mat, "w") as f:
        f.create_group("#refs#")
        g = f.create_group("Subset")
        g.create_dataset("Signals", data=np.transpose(sig, (2, 1, 0)))
        g.create_dataset("SBP", data=sbp[None]); g.create_dataset("DBP", data=dbp[None])
        cells(f, g, "Subject", [names[i] for i in sub], text=True)
    info = tmp_path / "info.mat"
    inv = np.empty(len(sub), int); inv[sub] = np.arange(len(sub))            # Info row -> subset row
    with h5py.File(info, "w") as f:
        f.create_group("#refs#")
        g = f.create_group("VitalDB_Train_Subset")
        cells(f, g, "Subj_Name", names, text=True)
        cells(f, g, "Subj_SegIDX", seg); cells(f, g, "Seg_SBP", sbp[inv]); cells(f, g, "Seg_DBP", dbp[inv])
        cells(f, g, "Subj_Age", age); cells(f, g, "Subj_Gender", [ord("M") if m else ord("F") for m in male])
        cells(f, g, "Subj_Height", age + 130); cells(f, g, "Subj_Weight", age + 30); cells(f, g, "Subj_BMI", age / 2)
    root = tmp_path / "root"
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "prep_pulsedb.py"), "--mat", str(mat), "--root", str(root),
                        "--split", "train", "--val-frac", "0.34", "--jobs", "1"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    cmd = [sys.executable, str(ROOT / "scripts" / "add_segment_order.py"), "--info", str(info), "--root", str(root),
           "--splits", "train", "val"]
    r = subprocess.run(cmd, capture_output=True, text=True)
    assert r.returncode == 0 and "ORDER_OK" in r.stdout, r.stdout + r.stderr[-2000:]
    table = json.loads((root / "subjects.json").read_text())
    for split in ("train", "val"):
        meta, got = np.load(root / split / "meta.npz"), np.load(root / split / "seg.npy")
        abp = np.load(root / split / "abp.npy")
        assert np.allclose(got, (abp.min(1) - 70) / 0.1, atol=1e-3), "the position is the one built into the signal"
        demo = np.load(root / split / "demo.npy")
        code_age = {table[nm]: 30 + int(nm[1:4]) for nm in set(names)}
        assert np.allclose(demo[:, 0], [code_age[c] for c in meta["subj"]]) and set(demo[:, 1]) <= {0.0, 1.0}
        assert np.allclose(demo[:, 2], demo[:, 0] + 130)
    assert len(np.load(root / "val" / "seg.npy")) == 16 and len(np.load(root / "train" / "seg.npy")) == 32

    # a split whose labels do not match the Info file must not get an order
    meta = dict(np.load(root / "val" / "meta.npz"))
    meta["sbp_lbl"] = meta["sbp_lbl"][::-1].copy()
    np.savez(root / "val" / "meta.npz", **meta)
    (root / "val" / "seg.npy").unlink()
    r = subprocess.run(cmd, capture_output=True, text=True)
    assert r.returncode == 1 and "[val] NOT WRITTEN" in r.stdout and "ORDER_FAILED" in r.stdout
    assert not (root / "val" / "seg.npy").exists() and (root / "train" / "seg.npy").exists()


# ---------------------------------------------------------------------------------------------- end to end

SLOW = pytest.mark.skipif(os.environ.get("P2A_SLOW") != "1", reason="trains small models; set P2A_SLOW=1")
TRAIN = ["--base", "16", "--bs", "32", "--lr", "1e-3", "--warmup", "30", "--val-n", "96", "--workers", "0"]


def script(name, *args):
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / name), *map(str, args)], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-1500:] + r.stderr[-2500:]
    return r.stdout


@SLOW
def test_reference_ppg_beats_the_reading_alone(tmp_path):
    """Known answer. In the synthetic data a patient's level leaves no trace in the PPG, and the deviation
    from that level does. A reading alone tells the level plus an unknown deviation (about 9 mmHg off);
    the reading WITH its PPG tells the level itself. So the reference-PPG model must be far better."""
    data = tmp_path / "synth"
    make_synthetic(data, n_subj=(40, 8, 12), seg_per_subj=24, seed=0)
    for name, extra in (("num", ["--no-ref-ppg"]), ("ppg", [])):
        script("train_ref.py", "--data", data, "--out", tmp_path / name, "--steps", 300, "--val-every", 150, *TRAIN, *extra)
    ev = lambda run, out, *extra: (script("evaluate_ref.py", "--data", data, "--ckpt", tmp_path / run / "best.pt", "--n", 200,
                                          "--bs", 100, "--workers", 0, "--out", tmp_path / out, *extra),
                                   json.loads((tmp_path / out).read_text()))[1]
    num, ppg = ev("num", "num.json"), ev("ppg", "ppg.json")
    ppg_numbers, ppg_none = ev("ppg", "ppg_numbers.json", "--no-ref-ppg"), ev("ppg", "ppg_none.json", "--cal", "none")
    mae = lambda r: r["metrics"]["map"]["mae"]
    assert mae(ppg) < 0.6 * mae(num), (mae(ppg), mae(num))
    assert mae(ppg) < 0.6 * mae(ppg_numbers) < mae(ppg_none), "same weights: PPG + reading < reading < nothing"
    assert mae(num) < 0.9 * ppg["hold"]["map"]["mae"] or mae(num) < mae(ppg_none)

    z, hold = np.load(tmp_path / "ppg.npz"), np.load(tmp_path / "ppg_hold.npz")
    old = PulseDataset(data, "test", pair="fixed", seed=0, subset=200)
    assert np.array_equal(z["idx"], old.index) and np.array_equal(hold["idx"], z["idx"])
    assert np.array_equal(z["ref_idx"][:, 0], [old._partner(int(i)) for i in old.index]), "the reading M3 would get"
    assert z["samples"].shape == (200, 1, 3) and hold["samples"].shape == (200, 1, 3)
    assert np.allclose(hold["samples"][:, 0], z["cal"]) and not (tmp_path / "ppg_none_hold.npz").exists()
    out = script("train_ref.py", "--data", data, "--out", tmp_path / "ppg", "--steps", 300, "--val-every", 150, *TRAIN, "--resume")
    assert "resumed from step 300" in out


@SLOW
def test_past_references_and_staleness(tmp_path):
    """Known answer with a time order. The pressure drifts, so a reading alone goes stale; the PPG recorded
    with the reading tells how far the patient was from their level at that time, so the pair stays useful.
    Checks the whole path for --pair past / --ref-age / --cal past / --blind, and the hold baseline."""
    data = tmp_path / "ordered"
    ordered_synthetic(data, n_subj=(30, 6, 8), n_seg=60)
    script("train_ref.py", "--data", data, "--out", tmp_path / "p", "--pair", "past", "--ref-age", "--refs", 2,
           "--max-gap", 40, "--val-gap", 5, "--steps", 300, "--val-every", 150, *TRAIN)
    res = {}
    for gap in (1, 25):
        for name, extra in (("pair", []), ("numbers", ["--no-ref-ppg"]), ("blind", ["--blind"])):
            f = tmp_path / f"{name}_g{gap}.json"
            script("evaluate_ref.py", "--data", data, "--ckpt", tmp_path / "p" / "best.pt", "--cal", "past", "--gap", gap,
                   "--refs", 1, "--n", 480, "--bs", 120, "--workers", 0, "--out", f, *extra)
            res[name, gap] = json.loads(f.read_text())
        z, zb = np.load(tmp_path / f"pair_g{gap}.npz"), np.load(tmp_path / f"blind_g{gap}.npz")
        assert (z["ref_age"][:, 0] > 0).all() and len(z["idx"]) == res["pair", gap]["n"]
        assert np.array_equal(z["idx"], zb["idx"]) and (zb["has_cal"] == 0).all(), "blind: the same segments, no reading"
        assert "hold" not in res["blind", gap] and not (tmp_path / f"blind_g{gap}_hold.npz").exists()
    assert res["pair", 1]["n"] > res["pair", 25]["n"] > 0, "old readings exist for fewer segments"
    age = {g: res["pair", g]["age_min"]["median"] for g in (1, 25)}
    assert abs(age[1] - 10 / 60) < 1e-3 and abs(age[25] - 250 / 60) < 0.2
    mae = {key: r["metrics"]["map"]["mae"] for key, r in res.items()}
    hold = {g: res["pair", g]["hold"]["map"]["mae"] for g in (1, 25)}
    assert hold[1] < 0.5 * hold[25], hold                                    # the data: pressure drifts
    assert mae["numbers", 1] < 0.6 * mae["numbers", 25], mae                 # a reading alone goes stale with it
    assert mae["pair", 25] < 0.6 * min(mae["numbers", 25], hold[25]), mae    # with its PPG an old reading stays useful
    assert max(mae["pair", 1], mae["pair", 25]) < 0.5 * min(mae["blind", 1], mae["blind", 25]), mae
    recs = [json.loads(x) for x in (tmp_path / "p" / "log.jsonl").read_text().splitlines() if '"val"' in x]
    assert {"full", "readings_only", "one_reference", "no_reference"} <= set(recs[-1]["val"])
    assert recs[-1]["val"]["full"]["n"] == recs[-1]["val"]["no_reference"]["n"] < 96
