"""Helpers for the multi-series SI raster panels (Fig. S9, S10, S12 of the Lin et al. SI).

Every series is a chain of open-circle markers (S9, S10) or a thick band of dense markers (S12), each in one legend
colour, drawn over white. Pixels are classified by colour with a "mixing-segment" rule: a pixel is assigned to the
series whose colour-to-white mixing segment passes closest to it (anti-aliased edges of a dark colour are mixtures of
that colour with white, so they are not mistaken for a pale series). alpha = position on the segment (1 = full colour).

Calibration: major ticks (longest tick class) from si_common.frame_and_ticks; the tick values are assigned from the
first printed value and the printed step, using the median spacing to infer the index (handles a missing tick).
"""
import os
import sys

import numpy as np
from scipy import ndimage as ndi

sys.path.insert(0, os.path.dirname(__file__))
import si_common as sc  # noqa: E402
from digi_common import Axis  # noqa: E402


def major_axis(ticks, v_first, v_step, name, frac=0.6):
    """ticks: list of (centre, length) from frame_and_ticks; keep the long (major) ticks and give each the value
    v_first + k*v_step, k = round((c - c0)/median spacing). Returns an Axis."""
    mx = max(n for c, n in ticks)
    c = np.array(sorted(cc for cc, n in ticks if n >= frac * mx))
    sp = np.median(np.diff(c))
    k = np.round((c - c[0]) / sp).astype(int)
    return Axis(c, v_first + k * v_step, name)


def classify(img, palette, tol):
    """Assign each pixel to the nearest colour-to-white mixing segment.
    Returns (label, alpha, dist): label = series index or -1 (white/unclassified), alpha in [0, 1]."""
    a = img.astype(float)
    W = np.array([255.0, 255.0, 255.0])
    P = a - W
    best_d = np.full(a.shape[:2], np.inf)
    lab = np.full(a.shape[:2], -1, int)
    alp = np.zeros(a.shape[:2])
    for k, c in enumerate(palette):
        v = np.asarray(c, float) - W
        t = np.clip((P @ v) / (v @ v), 0.0, 1.0)
        d = np.linalg.norm(P - t[..., None] * v, axis=-1)
        sel = d < best_d
        best_d[sel], lab[sel], alp[sel] = d[sel], k, t[sel]
    lab[best_d > tol] = -1
    return lab, alp, best_d


def classify_nearest(img, palette, tol):
    """Plain nearest-colour rule over palette + white (no mixing segments): a pixel belongs to series k if pal[k] is
    its nearest reference colour and closer than tol. Used where a pale series looks like a diluted dark one
    (S10: 3 T blue ~ 0.5 T navy at 70% intensity), which defeats the mixing-segment rule."""
    a = img.astype(float)
    refs = list(palette) + [(255.0, 255.0, 255.0)]
    D = np.stack([np.linalg.norm(a - np.asarray(c, float), axis=-1) for c in refs])
    lab = D.argmin(0)
    d = D.min(0)
    lab[(lab == len(palette)) | (d > tol)] = -1
    return lab, np.ones(lab.shape), d


def series_masks(img, palette, tol, amin, region, mode="segment"):
    """Binary mask per series (alpha >= amin[k], inside region) and soft weights (alpha * (1 - d/tol))."""
    lab, alp, d = classify(img, palette, tol) if mode == "segment" else classify_nearest(img, palette, tol)
    masks, weights = [], []
    for k in range(len(palette)):
        m = (lab == k) & (alp >= amin[k]) & region
        masks.append(m)
        weights.append(np.where(m, alp * np.clip(1 - d / tol, 0, 1), 0.0))
    return masks, weights, lab, alp


def guide(mask, x0, x1, monotone=None, smooth=15, med=9, min_px=1):
    """Smoothed column median of a mask between columns x0..x1 (only picks runs / scan direction)."""
    xs, ys = [], []
    for x in range(x0, x1):
        yy = np.nonzero(mask[:, x])[0]
        if len(yy) >= min_px:
            xs.append(x); ys.append(np.median(yy))
    xs, ys = np.array(xs, float), np.array(ys, float)
    ys = ndi.median_filter(ys, med, mode="nearest")
    if monotone == "dec":
        ys = np.minimum.accumulate(ys)
    elif monotone == "inc":
        ys = np.maximum.accumulate(ys)
    gx = np.arange(xs.min(), xs.max() + 1)
    gy = ndi.uniform_filter1d(np.interp(gx, xs, ys), smooth, mode="nearest")
    return gx, gy


def marker_diameter(mask, cx, cy, half):
    """Outer vertical extent of a legend marker (own-colour pixels within +/-1 column of its centre)."""
    x0, x1 = int(cx - 1), int(cx + 2)
    y0, y1 = int(cy - half), int(cy + half + 1)
    yy = np.nonzero(mask[y0:y1, x0:x1].any(axis=1))[0]
    return float(yy.max() - yy.min() + 1)


def trace_series(mask, weight, later, gx, gy, tol, D, gap, look, mode_switch=1.0):
    """Band-centre tracer (same scan / run-selection rules as si_common.trace). The partly-hidden rule differs only
    in the look-ahead: a run shorter than 0.9 of a clean band (D perpendicular) is 'hidden' on a side if pixels of a
    series drawn LATER (on top) lie within 'look' px beyond that end (a ring arc can be followed by its own white
    interior before the covering series starts). Hidden on one side -> centre = free edge +/- half a clean band;
    hidden on both sides -> dropped. A complete band (L >= 0.9 D) is never moved."""
    occ = later & ~mask
    H, W = mask.shape
    gx, gy = np.asarray(gx, float), np.asarray(gy, float)
    k_of_x = np.gradient(gy, gx)
    out = []

    def centre(s, e, fixed, k, mode):
        L = e - s
        if mode == "col":
            Deff = D * np.sqrt(1 + k * k)
            o = lambda a, b: occ[max(a, 0):max(b, 0), fixed]
            w = weight[s:e, fixed] if weight is not None else None
        else:
            Deff = D * np.sqrt(1 + 1.0 / (k * k))
            o = lambda a, b: occ[fixed, max(a, 0):max(b, 0)]
            w = weight[fixed, s:e] if weight is not None else None
        if L > 1.7 * Deff:
            return None
        c = s + (np.arange(L) * w).sum() / max(w.sum(), 1e-9) if w is not None else 0.5 * (s + e - 1)
        hidden = False
        if L < 0.9 * Deff:
            lo, hi = o(s - look, s).any(), o(e, e + look).any()
            if lo and hi:
                return None
            if lo:
                c = (e - 1) - 0.5 * (Deff - 1); hidden = True
            elif hi:
                c = s + 0.5 * (Deff - 1); hidden = True
        return (float(fixed), float(c), 0, hidden) if mode == "col" else (float(c), float(fixed), 1, hidden)

    for x in range(int(np.ceil(gx.min())), int(np.floor(gx.max())) + 1):
        k = np.interp(x, gx, k_of_x)
        if abs(k) > mode_switch:
            continue
        yg = np.interp(x, gx, gy)
        lo_, hi_ = int(max(0, yg - tol - 30)), int(min(H, yg + tol + 30))
        rr = [(lo_ + a, lo_ + b) for a, b in sc._merged(mask[lo_:hi_, x], gap)]
        if not rr:
            continue
        a, b = min(rr, key=lambda r: abs(0.5 * (r[0] + r[1] - 1) - yg))
        if abs(0.5 * (a + b - 1) - yg) > tol:
            continue
        r = centre(a, b, x, k, "col")
        if r is not None:
            out.append(r)
    ks = np.abs(k_of_x) > mode_switch
    for s0, e0 in sc.runs(ks):                     # each contiguous steep piece separately (monotone in y)
        if e0 - s0 < 2:
            continue
        seg_x, seg_y = gx[s0:e0], gy[s0:e0]
        o = np.argsort(seg_y)
        for y in range(int(np.ceil(seg_y.min())), int(np.floor(seg_y.max())) + 1):
            xg = np.interp(y, seg_y[o], seg_x[o])
            k = np.interp(xg, gx, k_of_x)
            if abs(k) <= mode_switch:
                continue
            lo_, hi_ = int(max(0, xg - tol - 30)), int(min(W, xg + tol + 30))
            rr = [(lo_ + a, lo_ + b) for a, b in sc._merged(mask[y, lo_:hi_], gap)]
            if not rr:
                continue
            a, b = min(rr, key=lambda r: abs(0.5 * (r[0] + r[1] - 1) - xg))
            if abs(0.5 * (a + b - 1) - xg) > tol:
                continue
            r = centre(a, b, y, k, "row")
            if r is not None:
                out.append(r)
    return out


def clean_samples(x, y, hw, k=3.0, floor=0.0):
    """Drop band-centre samples that deviate from a local linear fit (window +/- hw, the sample itself excluded) by
    more than max(k * MAD of all residuals, floor). Returns a boolean keep-mask."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    res = np.full(len(x), np.nan)
    for i in range(len(x)):
        sel = (np.abs(x - x[i]) <= hw)
        sel[i] = False
        if sel.sum() < 3 or np.ptp(x[sel]) < 1e-9:
            continue
        p = np.polyfit(x[sel] - x[i], y[sel], 1)
        res[i] = y[i] - p[-1]
    ok = np.isfinite(res)
    if ok.sum() < 5:
        return np.ones(len(x), bool)
    mad = 1.4826 * np.median(np.abs(res[ok] - np.median(res[ok])))
    thr = max(k * mad, floor)
    return ~(np.abs(res) > thr)


def ring_centres(own, anyc, r_mid, min_own, min_any, nms, dr_tol=0.5):
    """Fixed-radius open-circle detector. own: series weight/mask (float, 0..1); anyc: own OR pixels of series
    drawn later (which may hide part of the ring). For each pixel, the fraction of 48 ring angles (radius r_mid,
    +/- dr_tol px) covered by own (s_own) and by anyc (s_any). Centres = local maxima of s_own + 0.5 s_any
    within a (2 nms + 1) window with s_own >= min_own and s_any >= min_any; sub-pixel by a 3x3 score centroid.
    Returns array (x, y, s_own, s_any)."""
    H, W = own.shape
    ang = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    so = np.zeros((H, W)); sa = np.zeros((H, W))
    pad = int(np.ceil(r_mid + 2))
    O = np.pad(own.astype(float), pad); A = np.pad(anyc.astype(float), pad)
    for t in ang:
        hit_o = np.zeros((H, W)); hit_a = np.zeros((H, W))
        for dr in (-dr_tol, 0.0, dr_tol):
            dx = int(round((r_mid + dr) * np.cos(t))); dy = int(round((r_mid + dr) * np.sin(t)))
            hit_o = np.maximum(hit_o, O[pad + dy: pad + dy + H, pad + dx: pad + dx + W])
            hit_a = np.maximum(hit_a, A[pad + dy: pad + dy + H, pad + dx: pad + dx + W])
        so += hit_o; sa += hit_a
    so /= len(ang); sa /= len(ang)
    sc_ = so + 0.5 * sa
    mx = ndi.maximum_filter(sc_, size=2 * nms + 1)
    cand = (sc_ == mx) & (so >= min_own) & (sa >= min_any)
    ys, xs = np.nonzero(cand)
    out = []
    for y, x in zip(ys, xs):
        y0, y1, x0, x1 = max(y - 1, 0), min(y + 2, H), max(x - 1, 0), min(x + 2, W)
        w = sc_[y0:y1, x0:x1] - sc_[y0:y1, x0:x1].min() + 1e-9
        yy, xx = np.mgrid[y0:y1, x0:x1]
        out.append(((xx * w).sum() / w.sum(), (yy * w).sum() / w.sum(), so[y, x], sa[y, x]))
    out = np.array(out) if out else np.zeros((0, 4))
    # merge duplicates closer than nms (keep the higher own score)
    if len(out):
        o = np.argsort(-out[:, 2])
        keep = []
        for i in o:
            if all(np.hypot(out[i, 0] - out[j, 0], out[i, 1] - out[j, 1]) > nms for j in keep):
                keep.append(i)
        out = out[sorted(keep, key=lambda i: out[i, 0])]
    return out, so, sa


def clean_knn(x, y, nb=3, k=3.0, floor=0.0, iters=2):
    """Like clean_samples but the local linear fit uses the nb nearest kept samples on each side in x (adapts to
    sparse markers). Iterated; returns a boolean keep-mask (x must be sorted)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    keep = np.ones(len(x), bool)
    for _ in range(iters):
        idx = np.nonzero(keep)[0]
        res = np.full(len(x), np.nan)
        for i in range(len(x)):
            left = idx[idx < i][-nb:]
            right = idx[idx > i][:nb]
            nbh = np.concatenate([left, right])
            if len(nbh) < 3 or np.ptp(x[nbh]) < 1e-9:
                continue
            p = np.polyfit(x[nbh] - x[i], y[nbh], 1)
            res[i] = y[i] - p[-1]
        ok = np.isfinite(res)
        if ok.sum() < 5:
            break
        mad = 1.4826 * np.median(np.abs(res[ok] - np.median(res[ok])))
        keep = ~(np.abs(res) > max(k * mad, floor))
    return keep
