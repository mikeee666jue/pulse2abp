"""Checks for the waveform shape evaluation, the difference baseline and the hold baseline with cuff error.
Run:  python -m pytest tests/test_shape.py -q
The last test runs the scripts on small checkpoints of every model family (a few minutes on a CPU):
P2A_SLOW=1 python -m pytest tests/test_shape.py -q
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from p2a import FS, SEG_LEN, shape                                   # noqa: E402
from p2a.refcal import shown_reading                                 # noqa: E402


def wave(hr=75.0, pp=40.0, dbp=70.0, notch=True, swing=0.0, n=SEG_LEN, fs=FS):
    """An ABP-like trace with known properties: beats of period 60/hr, a systolic bump, optionally a second
    (dicrotic) bump that leaves a dip before it, and a beat height that swings by +-swing over 5 seconds."""
    t = np.arange(n) / fs
    period = 60.0 / hr
    beat, phase = np.floor(t / period), (t % period) / period
    amp = pp * (1.0 + swing * np.sin(2 * np.pi * beat * period / 5.0))
    form = np.exp(-0.5 * ((phase - 0.30) / 0.10) ** 2)
    if notch:
        form = form + 0.3 * np.exp(-0.5 * ((phase - 0.58) / 0.05) ** 2)
    return dbp + amp * form, amp[np.searchsorted(beat, np.unique(beat))]


def smooth(x, w):
    return np.convolve(np.pad(x, w, mode="edge"), np.ones(w) / w, mode="same")[w:-w]


def one(x, **kw):
    f, t = shape.describe_many(x[None], **kw)
    return {k: float(f[0, i]) for i, k in enumerate(shape.SCALARS)}, t[0]


def test_features_of_a_known_waveform():
    x, _ = wave(hr=75, pp=40, notch=True)
    f, tmpl = one(x)
    assert abs(f["hr"] - 75) < 1.0 and abs(f["pp"] - 40) < 1.0 and f["n_beats"] >= 10
    assert f["notch_rate"] == 1.0 and 0.15 < f["notch_h"] < 0.3 and 0.3 < f["notch_t"] < 0.7, f   # dip at 0.22 of the height
    assert f["ppv"] < 2.0 and 0.05 < f["rise"] < 0.35 and f["upslope"] > 0
    assert tmpl.shape == (shape.T,) and abs(tmpl.max() - 1) < 0.02 and abs(tmpl.min()) < 0.02 and abs(f["rise"] - 0.24) < 0.03
    g, _ = one(wave(hr=60, pp=55, notch=False)[0])
    assert abs(g["hr"] - 60) < 1.0 and abs(g["pp"] - 55) < 1.5 and g["notch_rate"] == 0.0 and np.isnan(g["notch_h"])


def test_pulse_pressure_variation():
    x, amps = wave(hr=80, pp=40, swing=0.10)
    f, _ = one(x)
    whole = amps[1:-1]                                            # the first and last beats are cut by the window
    want = 100 * (whole.max() - whole.min()) / (0.5 * (whole.max() + whole.min()))
    assert want > 15 and abs(f["ppv"] - want) < 3.0, (f["ppv"], want)
    assert one(wave(hr=80, pp=40, swing=0.0)[0])[0]["ppv"] < 2.0


def test_level_and_height_do_not_change_the_shape_scores():
    x, _ = wave(hr=70, pp=40, swing=0.05)
    tf, tt = shape.describe_many(x[None])
    pf, pt = shape.describe_many((1.3 * x + 12.0)[None])
    c = {k: float(v[0]) for k, v in shape.compare(pf, pt, tf, tt).items()}
    assert c["tmpl_rmse"] < 1e-4 and c["tmpl_corr"] > 0.9999
    assert abs(c["upslope_ratio"] - 1) < 1e-3 and abs(c["pp_ratio"] - 1.3) < 1e-3 and abs(c["hr_diff"]) < 1e-6
    assert abs(c["hf_ratio"] - 1) < 0.02
    same = {k: float(v[0]) for k, v in shape.compare(tf, tt, tf, tt).items()}
    assert same["tmpl_rmse"] == 0 and same["upslope_ratio"] == 1 and same["hf_ratio"] == 1 and same["rise_diff"] == 0


def test_smoothing_is_detected():
    """What an averaged, too-smooth prediction looks like in these scores."""
    rng = np.random.default_rng(0)
    truth = np.stack([wave(hr=rng.uniform(55, 100), pp=rng.uniform(30, 60), swing=rng.uniform(0, 0.1))[0] for _ in range(40)])
    tf, tt = shape.describe_many(truth)
    mild = shape.summary(*shape.describe_many(np.stack([smooth(x, 9) for x in truth])), tf, tt)
    hard = shape.summary(*shape.describe_many(np.stack([smooth(x, 31) for x in truth])), tf, tt)
    exact = shape.summary(tf, tt, tf, tt)
    assert exact["tmpl_rmse"] == 0 and exact["hf_ratio"] == 1 and exact["notch_kept"] == 1 and exact["frechet"] < 1e-9
    assert 0 < mild["tmpl_rmse"] < hard["tmpl_rmse"] and hard["tmpl_rmse"] > 0.03
    assert hard["hf_ratio"] < mild["hf_ratio"] < 0.9 and hard["upslope_ratio"] < mild["upslope_ratio"] < 1.0
    assert hard["pp_ratio"] < 0.95 and hard["notch_kept"] < 0.5 <= mild["notch_kept"], (mild["notch_kept"], hard["notch_kept"])
    assert hard["frechet"] > 10 * max(mild["frechet"], 1e-6) or hard["frechet"] > mild["frechet"] > 0
    assert abs(mild["hr_mae"]) < 1.0 and exact["ppv_corr"] > 0.999 and mild["ppv_corr"] > 0.8


def test_frechet_distance():
    rng = np.random.default_rng(0)
    a = rng.normal(size=(20000, 3)) * np.array([1.0, 2.0, 0.5])
    b = rng.normal(size=(20000, 3)) * np.array([1.0, 2.0, 0.5]) + np.array([0.5, 0.0, 0.0])
    assert shape.frechet(a, a) < 1e-9
    assert abs(shape.frechet(a, b) - 0.25) < 0.03                 # same covariance: the squared shift of the mean
    c = rng.normal(size=(20000, 3)) * np.array([2.0, 2.0, 0.5])   # first SD 1 -> 2: (2 - 1)^2 = 1
    assert abs(shape.frechet(a, c) - 1.0) < 0.06
    a[:5] = np.nan
    assert np.isfinite(shape.frechet(a, b)) and np.isnan(shape.frechet(a[:1], b))


def test_traces_without_beats_and_parallel_runs():
    rng = np.random.default_rng(1)
    waves = np.stack([wave(hr=rng.uniform(55, 100))[0] for _ in range(12)] + [np.full(SEG_LEN, 80.0), 80 + 0.01 * rng.normal(size=SEG_LEN)])
    f1, t1 = shape.describe_many(waves, chunk=4)
    f2, t2 = shape.describe_many(waves, n_jobs=2, chunk=4)
    assert np.array_equal(f1, f2, equal_nan=True) and np.array_equal(t1, t2, equal_nan=True)
    assert f1.shape == (14, len(shape.SCALARS)) and t1.shape == (14, shape.T)
    assert (shape.col(f1, "n_beats")[-2:] == 0).all() and np.isnan(shape.col(f1, "hr")[-2:]).all() and np.isnan(t1[-2:]).all()
    s = shape.summary(f1, t1, f1, t1)
    assert abs(s["no_beats"] - 2 / 14) < 1e-6 and s["tmpl_rmse"] == 0
    # a PPG is unitless: with min_prom=0 its beats are found too
    ppg = (waves[0] - waves[0].mean()) / waves[0].std()
    assert one(ppg, min_prom=0.0)[0]["n_beats"] >= 8 and shape.describe_many(np.zeros((0, SEG_LEN)))[0].shape == (0, len(shape.SCALARS))


def test_rank_correlation_and_shown_reading():
    x = np.array([1.0, 2.0, 3.0, np.nan, 5.0])
    assert abs(shape.rank_corr(x, x ** 3) - 1) < 1e-9 and abs(shape.rank_corr(x, -x) + 1) < 1e-9
    assert np.isnan(shape.rank_corr(x[:2], x[:2]))
    cal = np.array([[120.0, 70.0, 88.0], [100.0, 60.0, 75.0]], dtype=np.float32)
    clean = dict(cal=cal, cal_given=cal[:, None, :2].copy())
    assert np.array_equal(shown_reading(clean), cal) and np.array_equal(shown_reading(dict(cal=cal)), cal)
    noisy = dict(cal=cal, cal_given=cal[:, None, :2] + np.array([[[6.0, -3.0]], [[0.0, 9.0]]], dtype=np.float32))
    assert np.allclose(shown_reading(noisy), [[126, 67, 88 + (6 - 6) / 3], [100, 69, 75 + 18 / 3]], atol=1e-4)


# ---------------------------------------------------------------------------------------------- scripts

SLOW = pytest.mark.skipif(os.environ.get("P2A_SLOW") != "1", reason="runs the scripts on small checkpoints; set P2A_SLOW=1")
TINY = ["--base", "16", "--bs", "16", "--lr", "1e-3", "--warmup", "5", "--steps", "30", "--val-every", "30",
        "--val-n", "32", "--val-k", "3", "--val-steps", "4", "--workers", "0"]


def script(name, *args):
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / name), *map(str, args)], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-1500:] + r.stderr[-2500:]
    return r.stdout


@SLOW
def test_scripts_on_every_model_family(tmp_path):
    sys.path.insert(0, str(ROOT / "tests"))
    from test_refcal import ordered_synthetic
    from p2a.tri import make_synthetic3
    d1, d3 = tmp_path / "d1", tmp_path / "d3"
    ordered_synthetic(d1, n_subj=(8, 3, 4), n_seg=40)
    make_synthetic3(d3, n_subj=(8, 3, 4), seg_per_subj=30, seed=0)
    runs = tmp_path / "runs"
    script("train.py", "--data", d1, "--out", runs / "b1", "--mode", "reg", *TINY)
    script("train.py", "--data", d1, "--out", runs / "m3", "--mode", "gen", "--use-cal", *TINY)
    script("train_general.py", "--data", d3, "--out", runs / "g1", "--mode", "gen", *TINY)
    script("train_ref.py", "--data", d1, "--out", runs / "p1", "--pair", "past", "--ref-age", "--val-gap", "3", *TINY)
    script("train_ref.py", "--data", d1, "--out", runs / "pg", "--mode", "gen", "--pair", "past", "--ref-age", "--val-gap", "3", *TINY)

    ev = ["--n", 90, "--stride", 3, "--k", 4, "--steps", 3, "--bs", 15, "--workers", 0, "--keep", 5]
    cases = dict(b1=(d1, []), m3=(d1, ["--cal", "fixed"]), g1=(d3, ["--visible", "ppg"]),
                 p1=(d1, ["--cal", "past", "--gap", 3]), pg=(d1, ["--cal", "past", "--gap", 3]))
    for name, (data, extra) in cases.items():
        out = tmp_path / "shape" / f"{name}.json"
        text = script("evaluate_shape.py", "--data", data, "--ckpt", runs / name / "best.pt", "--out", out, *ev, *extra)
        r, z = json.loads(out.read_text()), np.load(out.with_suffix(".npz"))
        gen = name in ("m3", "g1", "pg")
        assert set(r["views"]) == ({"single", "mean"} if gen else {"single"}), name
        assert r["family"] == dict(b1="stage1", m3="stage1", g1="general", p1="ref", pg="ref")[name]
        assert r["k"] == (4 if gen else 1) and (r["n"] == 30 or name in ("p1", "pg") and 0 < r["n"] <= 30)
        n = r["n"]
        assert z["truth_feat"].shape == (n, len(shape.SCALARS)) and z["truth_tmpl"].shape == (n, shape.T)
        assert z["single_tmpl_rmse"].shape == (n,) and z["waves"].shape == (5, 1 + r["k"], SEG_LEN) and len(z["idx"]) == n
        assert ("mean_feat" in z.files) == gen and z["waves_mean"].shape == (5, SEG_LEN)
        assert r["truth"]["notch_rate_mean"] > 0.5 and abs(r["truth"]["hr"] - 75) < 25, r["truth"]   # the synthetic ABP has a notch
        assert np.isfinite(r["truth"]["frechet_floor"]) and "view" in text and "truth:" in text
        assert np.isfinite(r["numbers"]["map"]["mae"])
    with pytest.raises(AssertionError):
        script("evaluate_shape.py", "--data", d1, "--ckpt", runs / "b1" / "best.pt", "--cal", "past", "--gap", 3, "--out", tmp_path / "x.json", *ev)

    # hold and the difference baseline, without and with cuff error, on readings from the past
    res = tmp_path / "refcal"
    for name, extra in (("past_g3", []), ("past_g3_noise8", ["--cal-noise", 8])):
        script("evaluate_ref.py", "--data", d1, "--ckpt", runs / "p1" / "best.pt", "--cal", "past", "--gap", 3, "--n", 120,
               "--bs", 40, "--workers", 0, "--out", res / "p1" / f"{name}.json", *extra)
    script("evaluate_ref.py", "--data", d1, "--ckpt", runs / "p1" / "best.pt", "--cal", "past", "--gap", 3, "--n", 120, "--bs", 40,
           "--workers", 0, "--blind", "--out", res / "p1" / "past_g3_blind.json")
    z, zn = np.load(res / "p1" / "past_g3.npz"), np.load(res / "p1" / "past_g3_noise8.npz")
    h, hn = np.load(res / "p1" / "past_g3_hold.npz"), np.load(res / "p1" / "past_g3_noise8_hold.npz")
    assert np.array_equal(h["samples"][:, 0], z["cal"]) and np.array_equal(z["idx"], zn["idx"])
    err = hn["samples"][:, 0] - zn["cal"]
    assert np.allclose(err[:, :2], zn["cal_given"][:, 0] - zn["cal"][:, :2], atol=1e-3)
    assert np.allclose(err[:, 2], (err[:, 0] + 2 * err[:, 1]) / 3, atol=1e-3) and 5 < err[:, :2].std() < 11
    jn = json.loads((res / "p1" / "past_g3_noise8.json").read_text())
    assert jn["hold"]["sbp"]["mae"] > json.loads((res / "p1" / "past_g3.json").read_text())["hold"]["sbp"]["mae"]

    text = script("diff_baseline.py", "--data", d1, "--ckpt", runs / "b1" / "best.pt", "--name", "diff_b1", "--results", res,
                  "--bs", 40, "--workers", 0, "--like", *sorted((res / "p1").glob("past_g3*.npz")))
    assert "DIFF_OK 2 files" in text and not (res / "diff_b1" / "past_g3_blind.npz").exists()
    d, dn = np.load(res / "diff_b1" / "past_g3.npz"), np.load(res / "diff_b1" / "past_g3_noise8.npz")
    assert np.array_equal(d["idx"], z["idx"]) and np.array_equal(d["ref_idx"][:, 0], z["ref_idx"][:, 0])
    assert np.allclose(d["samples"][:, 0], z["cal"] + d["f_now"] - d["f_ref"], atol=1e-3)
    assert np.allclose(dn["samples"][:, 0], hn["samples"][:, 0] + dn["f_now"] - dn["f_ref"], atol=1e-3)
    # f is the PPG-only model itself: the same numbers as a direct evaluation of that checkpoint
    script("evaluate.py", "--data", d1, "--ckpt", runs / "b1" / "best.pt", "--n", 100000, "--bs", 40, "--workers", 0,
           "--out", tmp_path / "b1_all.json")
    full = np.load(tmp_path / "b1_all.npz")
    pred = dict(zip(full["idx"].tolist(), full["samples"].mean(1)))
    assert np.allclose(d["f_now"], [pred[i] for i in d["idx"].tolist()], atol=1e-3)
    assert np.allclose(d["f_ref"], [pred[i] for i in d["ref_idx"][:, 0].tolist()], atol=1e-3)
    out = script("staleness_table.py", "--data", d1, "--results", res, "--runs", "p1", "--against", "diff_b1")
    assert "minus diff_b1" in out
