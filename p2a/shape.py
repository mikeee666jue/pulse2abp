"""Shape of an arterial pressure waveform, beyond SBP / DBP / MAP.

The checker (p2a/checker.py) reads three numbers off a waveform. This module describes what is left:
the form of a beat once its level and height are removed, how steep the upstroke is, whether the dicrotic
notch is there, how much fine detail the trace has, and how much the pulse pressure swings from beat to
beat. The same functions are applied to the true and to every predicted waveform.

Why it matters here: a regression model returns one average waveform, and an average of many possible
waveforms can be smoother than any real one. A generative model returns single draws. Whether that
difference shows in the shape is an empirical question; compare() gives the numbers.

    describe(wave)            features of one waveform (dict of floats, plus the mean normalised beat)
    describe_many(waves)      the same for an array (N, L), in parallel
    compare(pred, truth)      per-segment differences between two feature sets
    frechet(a, b)             distance between two sets of normalised beats (0 = same distribution)
"""
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.signal import find_peaks

from . import FS

T = 64                                  # points of a normalised beat
SCALARS = ("n_beats", "hr", "pp", "ppv", "upslope", "upslope_n", "rise", "notch_rate", "notch_h", "notch_t", "hf")
HF_BAND, ALL_BAND = (5.0, 20.0), (0.5, 20.0)


def find_beats(x, fs=FS, min_prom=4.0):
    """Systolic peaks and beat onsets (the troughs before each upstroke), found as the checker finds them:
    by prominence, 40% of the segment's range. min_prom is in the signal's units (4 mmHg for ABP; 0 for a PPG)."""
    lo, hi = np.percentile(x, [2, 98])
    prom = max(min_prom, 0.4 * (hi - lo))
    if prom <= 0:
        return np.array([], int), np.array([], int)
    dist = int(0.3 * fs)
    peaks, _ = find_peaks(x, distance=dist, prominence=prom)
    onsets, _ = find_peaks(-x, distance=dist, prominence=prom)
    return peaks, onsets


def describe(x, fs=FS, min_prom=4.0):
    """Features of one waveform. Returns (scalars dict, template (T,)).

    n_beats     whole beats found (onset to onset, exactly one systolic peak inside)
    hr          beats per minute, from the median onset-to-onset time
    pp          mean pulse pressure of the beats (peak minus onset), in the signal's units
    ppv         pulse pressure variation in percent: 100 * (PPmax - PPmin) / mean(PPmax, PPmin) over the
                beats of the segment (needs 5 beats). Ten seconds hold about two breaths of a ventilated patient.
    upslope     steepest rise of the upstroke, units per second (mean over beats)
    upslope_n   the same divided by the beat's pulse pressure (1/s): steepness with the height removed
    rise        seconds from onset to systolic peak
    notch_rate  share of beats with a dicrotic notch: after the peak, a dip followed by a rise of at least
                max(0.5 units, 2% of the pulse pressure)
    notch_h     height of the notch above the onset, as a fraction of the pulse pressure (beats that have one)
    notch_t     time of the notch as a fraction of the beat (beats that have one)
    hf          share of the power between 0.5 and 20 Hz that lies above 5 Hz (fine detail)
    template    the mean beat: every beat resampled to T points and scaled to run from 0 to 1
    """
    x = np.asarray(x, dtype=np.float64)
    out = dict.fromkeys(SCALARS, np.nan)
    out["n_beats"] = 0.0
    tmpl = np.full(T, np.nan)
    spec = np.abs(np.fft.rfft((x - x.mean()) * np.hanning(len(x)))) ** 2
    f = np.fft.rfftfreq(len(x), 1.0 / fs)
    total = spec[(f >= ALL_BAND[0]) & (f <= ALL_BAND[1])].sum()
    if total > 0:
        out["hf"] = float(spec[(f >= HF_BAND[0]) & (f <= HF_BAND[1])].sum() / total)

    peaks, onsets = find_beats(x, fs, min_prom)
    beats = []
    for a, b in zip(onsets[:-1], onsets[1:]):
        inside = peaks[(peaks > a) & (peaks < b)]
        if len(inside) == 1:
            beats.append((int(a), int(inside[0]), int(b)))
    if len(beats) < 3:
        return out, tmpl
    pps, slopes, slopes_n, rises, notch, notch_h, notch_t, shapes = [], [], [], [], [], [], [], []
    grid = np.linspace(0.0, 1.0, T)
    for a, p, b in beats:
        seg = x[a:b + 1]
        pp = x[p] - x[a]
        if pp <= 0:
            continue
        pps.append(pp)
        s = float(np.diff(x[a:p + 1]).max() * fs)
        slopes.append(s)
        slopes_n.append(s / pp)
        rises.append((p - a) / fs)
        lo, hi = seg.min(), seg.max()
        shapes.append(np.interp(grid, np.linspace(0.0, 1.0, len(seg)), (seg - lo) / max(hi - lo, 1e-9)))
        # dicrotic notch: a local maximum after the systolic peak that rises from the dip before it
        tail = x[p:b + 1]
        thr = max(0.5 if min_prom > 0 else 0.0, 0.02 * pp)
        bumps, _ = find_peaks(tail, prominence=thr)
        bumps = bumps[bumps >= int(0.04 * fs)]
        found = False
        for q in bumps:
            m = int(np.argmin(tail[:q + 1]))
            if 0 < m < q and tail[q] - tail[m] >= thr:
                found = True
                notch_h.append((tail[m] - x[a]) / pp)
                notch_t.append((p + m - a) / (b - a))
                break
        notch.append(found)
    if len(pps) < 3:
        return out, tmpl
    pps = np.array(pps)
    out.update(n_beats=float(len(pps)), hr=float(60.0 * fs / np.median(np.diff(onsets))), pp=float(pps.mean()),
               upslope=float(np.mean(slopes)), upslope_n=float(np.mean(slopes_n)), rise=float(np.mean(rises)),
               notch_rate=float(np.mean(notch)))
    if len(pps) >= 5:
        out["ppv"] = float(100.0 * (pps.max() - pps.min()) / (0.5 * (pps.max() + pps.min())))
    if notch_h:
        out["notch_h"], out["notch_t"] = float(np.mean(notch_h)), float(np.mean(notch_t))
    return out, np.mean(shapes, axis=0)


def _chunk(job):
    arr, fs, min_prom = job
    sc, tm = zip(*(describe(x, fs, min_prom) for x in arr)) if len(arr) else ((), ())
    return np.array([[s[k] for k in SCALARS] for s in sc], dtype=np.float32).reshape(-1, len(SCALARS)), \
        np.array(tm, dtype=np.float32).reshape(-1, T)


def describe_many(waves, fs=FS, min_prom=4.0, n_jobs=1, chunk=500):
    """waves (N, L) -> (features (N, len(SCALARS)) in the order of SCALARS, templates (N, T)). NaN = not found."""
    waves = np.asarray(waves)
    parts = [(waves[i:i + chunk], fs, min_prom) for i in range(0, len(waves), chunk)]
    if n_jobs <= 1 or len(parts) <= 1:
        res = [_chunk(p) for p in parts]
    else:
        with ProcessPoolExecutor(max_workers=n_jobs) as ex:
            res = list(ex.map(_chunk, parts))
    if not res:
        return np.zeros((0, len(SCALARS)), np.float32), np.zeros((0, T), np.float32)
    return np.concatenate([r[0] for r in res]), np.concatenate([r[1] for r in res])


def col(feats, name):
    return feats[..., SCALARS.index(name)]


def compare(pf, pt, tf, tt):
    """Per-segment comparison of predicted (features pf, templates pt) with true (tf, tt) waveforms.
    Returns a dict of arrays (N,); NaN where either waveform has no beats.

    tmpl_rmse      root mean squared difference of the normalised mean beats (fraction of the beat's height)
    tmpl_corr      their correlation
    upslope_ratio  predicted / true steepness with the height removed (< 1: the upstroke is too gentle)
    hf_ratio       predicted / true share of power above 5 Hz (< 1: the trace is too smooth)
    pp_ratio       predicted / true pulse pressure (< 1: the pulse is damped)
    rise_diff      predicted minus true rise time, in ms
    hr_diff        predicted minus true heart rate, beats per minute
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        d = pt.astype(np.float64) - tt
        a, b = pt - pt.mean(1, keepdims=True), tt - tt.mean(1, keepdims=True)
        out = dict(
            tmpl_rmse=np.sqrt((d ** 2).mean(1)),
            tmpl_corr=(a * b).sum(1) / np.sqrt((a ** 2).sum(1) * (b ** 2).sum(1)),
            upslope_ratio=col(pf, "upslope_n") / col(tf, "upslope_n"),
            hf_ratio=col(pf, "hf") / col(tf, "hf"),
            pp_ratio=col(pf, "pp") / col(tf, "pp"),
            rise_diff=1000.0 * (col(pf, "rise") - col(tf, "rise")),
            hr_diff=col(pf, "hr") - col(tf, "hr"),
        )
    return {k: v.astype(np.float32) for k, v in out.items()}


def _sqrt_psd(m):
    w, v = np.linalg.eigh((m + m.T) / 2)
    return (v * np.sqrt(np.clip(w, 0, None))) @ v.T


def frechet(a, b):
    """Frechet distance between Gaussians fitted to two sets of vectors (rows; rows with NaN are dropped).
    0 when the two sets have the same mean and covariance. Used on normalised beats: do the predicted beats,
    as a population, look like real beats?"""
    a, b = (np.asarray(v, dtype=np.float64) for v in (a, b))
    a, b = a[np.isfinite(a).all(1)], b[np.isfinite(b).all(1)]
    if len(a) < 2 or len(b) < 2:
        return float("nan")
    ca, cb = np.cov(a, rowvar=False), np.cov(b, rowvar=False)
    ra = _sqrt_psd(ca)
    cross = np.trace(_sqrt_psd(ra @ cb @ ra))
    return float(max(0.0, ((a.mean(0) - b.mean(0)) ** 2).sum() + np.trace(ca) + np.trace(cb) - 2.0 * cross))


def rank_corr(x, y):
    """Spearman correlation over the pairs where both are finite."""
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3:
        return float("nan")
    rx, ry = (np.argsort(np.argsort(v[ok])).astype(np.float64) for v in (x, y))
    return float(np.corrcoef(rx, ry)[0, 1])


def summary(pf, pt, tf, tt):
    """Numbers for one set of predictions against the truth (all segments pooled)."""
    c = compare(pf, pt, tf, tt)
    med = lambda v: float(np.nanmedian(v)) if np.isfinite(v).any() else float("nan")
    has_p, has_t = col(pf, "notch_rate") >= 0.5, col(tf, "notch_rate") >= 0.5
    both = np.isfinite(col(pf, "notch_rate")) & np.isfinite(col(tf, "notch_rate"))
    ppv_p, ppv_t = col(pf, "ppv"), col(tf, "ppv")
    okv = np.isfinite(ppv_p) & np.isfinite(ppv_t)
    out = {k: med(v) for k, v in c.items()}
    out.update(
        tmpl_rmse_mean=float(np.nanmean(c["tmpl_rmse"])),
        no_beats=float(1.0 - np.isfinite(col(pf, "hr")).mean()),
        notch_rate=float(np.nanmean(col(pf, "notch_rate"))), notch_rate_true=float(np.nanmean(col(tf, "notch_rate"))),
        notch_kept=float(has_p[both & has_t].mean()) if (both & has_t).any() else float("nan"),
        notch_invented=float(has_p[both & ~has_t].mean()) if (both & ~has_t).any() else float("nan"),
        ppv_corr=rank_corr(ppv_p, ppv_t), ppv_mae=float(np.abs(ppv_p - ppv_t)[okv].mean()) if okv.any() else float("nan"),
        ppv_median=med(ppv_p), ppv_median_true=med(ppv_t),
        hr_mae=float(np.nanmean(np.abs(c["hr_diff"]))),
        frechet=frechet(pt, tt),
    )
    return out
