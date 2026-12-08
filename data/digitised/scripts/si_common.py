"""Raster helpers for the SI figures (S6, S7), which are embedded bitmaps (~200-220 ppi) in the SI PDF.

Two image sources per panel:
  * native: the embedded image extracted losslessly (pdfimages -png / fitz.extract_image);
  * render: the SI page rendered by MuPDF at 600 dpi (resampled), clipped to the image rectangle.
Each source is calibrated independently from its own tick marks.
"""
import os
import sys

import fitz
import numpy as np
from scipy import ndimage as ndi

sys.path.insert(0, os.path.dirname(__file__))
from digi_common import SI, WORK, Axis, runs  # noqa: E402


def native_image(xref):
    d = fitz.open(SI)
    info = d.extract_image(xref)
    path = os.path.join(WORK, f"SI_xref{xref}.{info['ext']}")
    with open(path, "wb") as f:
        f.write(info["image"])
    pix = fitz.Pixmap(d, xref)
    if pix.n > 3:
        pix = fitz.Pixmap(fitz.csRGB, pix)
    a = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, pix.n)[:, :, :3].copy()
    return a, path


def rendered_image(pno, xref, dpi):
    d = fitz.open(SI)
    page = d[pno]
    rect = page.get_image_rects(xref)[0]
    pix = page.get_pixmap(dpi=dpi, clip=rect, alpha=False)
    a = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, pix.n)[:, :, :3].copy()
    return a, rect


def frame_and_ticks(img, thr=150, min_frac=0.5):
    """Find the plot frame (two long horizontal + two long vertical dark lines) and the outward tick marks.
    Returns dict with frame lines (pixel index ranges) and tick centres/lengths on bottom, left, right."""
    dk = img.astype(int).max(axis=2) < thr
    H, W = dk.shape
    rr = runs(dk.mean(axis=1) > min_frac)
    cc = runs(dk.mean(axis=0) > 0.35)
    if len(cc) < 2:  # vertical lines may be lighter / shorter: use coverage between the two horizontal lines
        y0, y1 = rr[0][1], rr[-1][0]
        cc = runs(dk[y0:y1].mean(axis=0) > 0.8)
    top, bot = rr[0], rr[-1]
    left, right = cc[0], cc[-1]
    out = dict(top=top, bot=bot, left_line=left, right_line=right, dk=dk)
    # bottom ticks: dark pixels in the rows just below the bottom frame line
    L = max(4, int(0.03 * H))
    below = dk[bot[1]: bot[1] + L, :]
    t = []
    for s, e in runs(below[1]):
        if e - s > 6:
            continue
        c = 0.5 * (s + e - 1)
        n = 0
        for cc in range(s, e):           # longest dark column within the tick
            m = 0
            while m < L and below[m, cc]:
                m += 1
            n = max(n, m)
        if left[0] - 2 <= c <= right[1] + 1:
            t.append((c, n))
    out["bottom"] = t
    for side, sl in (("left", slice(left[0] - L, left[0])), ("right", slice(right[1], right[1] + L))):
        strip = dk[:, sl]
        col = strip[:, -2] if side == "left" else strip[:, 1]
        tt = []
        for s, e in runs(col):
            if e - s > 6:
                continue
            c = 0.5 * (s + e - 1)
            n = 0
            for rr_ in range(s, e):
                row = strip[rr_]
                n = max(n, int(row[::-1].cumprod().sum()) if side == "left" else int(row.cumprod().sum()))
            if top[0] - 2 <= c <= bot[1] + 1:
                tt.append((c, n))
        out[side] = tt
    return out


def axis_from_ticks(ticks, values, name, unit="px"):
    """ticks: list of (centre, length); values: data values of these ticks in order of increasing pixel coordinate."""
    c = [t[0] for t in ticks]
    assert len(c) == len(values), (name, ticks, values)
    return Axis(c, values, name)


# ----------------------------------------------------------------------------- tracing
def trace(mask, guide_x, guide_y, tol, D=None, occ=None, gap=2, mode_switch=1.0, weight=None):
    """Follow one band (a curve drawn as a chain of markers / a thick line) in a boolean mask.

    guide_x, guide_y: dense guide polyline in pixel coordinates (monotonic in x), only used to pick which run
    belongs to the curve (tolerance 'tol' px) and to choose the scan direction (columns where |dy/dx| <= mode_switch,
    rows elsewhere). If occ (occluder mask) is given, a run that touches occluder pixels at one end is treated
    as partly hidden: its centre is the free edge +/- half the clean band thickness (D perpendicular).
    weight: optional float image (soft colour membership); if given, the centre is the weighted centroid of the
    run instead of its mid-point. Returns array of samples (x, y, mode, hidden_flag)."""
    H, W = mask.shape
    gx, gy = np.asarray(guide_x, float), np.asarray(guide_y, float)
    k_of_x = np.gradient(gy, gx)
    samples = []
    # column scan
    for x in range(int(np.ceil(gx.min())), int(np.floor(gx.max())) + 1):
        k = np.interp(x, gx, k_of_x)
        if abs(k) > mode_switch:
            continue
        yg = np.interp(x, gx, gy)
        lo, hi = int(max(0, yg - tol - 30)), int(min(H, yg + tol + 30))
        rr = [(lo + s, lo + e) for s, e in _merged(mask[lo:hi, x], gap)]
        if not rr:
            continue
        s, e = min(rr, key=lambda r: abs(0.5 * (r[0] + r[1] - 1) - yg))
        c = 0.5 * (s + e - 1)
        if abs(c - yg) > tol:
            continue
        samples.append(_centre(s, e, x, k, "col", D, occ, mask, weight))
    # row scan
    for y in range(int(np.ceil(min(gy.min(), gy.max()))), int(np.floor(max(gy.min(), gy.max()))) + 1):
        # guide x at this row (guide assumed monotonic in y on the steep part)
        ks = np.abs(k_of_x) > mode_switch
        if not ks.any():
            break
        seg_x, seg_y = gx[ks], gy[ks]
        if not (min(seg_y) <= y <= max(seg_y)):
            continue
        o = np.argsort(seg_y)
        xg = np.interp(y, seg_y[o], seg_x[o])
        k = np.interp(xg, gx, k_of_x)
        if abs(k) <= mode_switch:
            continue
        lo, hi = int(max(0, xg - tol - 30)), int(min(W, xg + tol + 30))
        rr = [(lo + s, lo + e) for s, e in _merged(mask[y, lo:hi], gap)]
        if not rr:
            continue
        s, e = min(rr, key=lambda r: abs(0.5 * (r[0] + r[1] - 1) - xg))
        c = 0.5 * (s + e - 1)
        if abs(c - xg) > tol:
            continue
        samples.append(_centre(s, e, y, k, "row", D, occ, mask, weight))
    return [s for s in samples if s is not None]


def _merged(col, gap):
    out = []
    for s, e in runs(col):
        if out and s - out[-1][1] <= gap:
            out[-1] = (out[-1][0], e)
        else:
            out.append((s, e))
    return out


def _centre(s, e, fixed, k, mode, D, occ, mask, weight):
    L = e - s
    if mode == "col":
        Deff = None if D is None else D * np.sqrt(1 + k * k)
        get_occ = (lambda a, b: occ[a:b, fixed]) if occ is not None else None
        line_w = (lambda: weight[s:e, fixed]) if weight is not None else None
    else:
        Deff = None if D is None else D * np.sqrt(1 + 1.0 / (k * k))
        get_occ = (lambda a, b: occ[fixed, a:b]) if occ is not None else None
        line_w = (lambda: weight[fixed, s:e]) if weight is not None else None
    hidden = False
    if line_w is not None:
        w = line_w()
        c = s + (np.arange(L) * w).sum() / max(w.sum(), 1e-9)
    else:
        c = 0.5 * (s + e - 1)
    if Deff is not None:
        if L > 1.7 * Deff:
            return None                         # merged with something else
        if occ is not None and L < 0.9 * Deff:
            lo_occ = get_occ(max(s - 3, 0), s).any()
            hi_occ = get_occ(e, e + 3).any()
            if lo_occ and hi_occ:
                return None
            if lo_occ:        # hidden on the low-index side: anchor on the high-index edge
                c = (e - 1) - 0.5 * (Deff - 1); hidden = True
            elif hi_occ:
                c = s + 0.5 * (Deff - 1); hidden = True
    if mode == "col":
        return (float(fixed), float(c), 0, hidden)
    return (float(c), float(fixed), 1, hidden)


def on_grid(xd, yd, grid, half_window, min_pts=3):
    """Local polynomial regression (quadratic if >= 8 samples, else linear) of samples (xd, yd) evaluated at the
    grid points (window +/- half_window, scalar or array). NaN where the window holds < min_pts samples or the
    samples do not straddle the grid point."""
    xd, yd = np.asarray(xd), np.asarray(yd)
    o = np.argsort(xd)
    xd, yd = xd[o], yd[o]
    hw = np.broadcast_to(np.asarray(half_window, float), np.shape(grid))
    out = np.full(len(grid), np.nan)
    for i, (g, h) in enumerate(zip(grid, hw)):
        a, b = np.searchsorted(xd, g - h), np.searchsorted(xd, g + h)
        if b - a < min_pts:
            continue
        xs, ys = xd[a:b], yd[a:b]
        if xs.min() > g or xs.max() < g:
            continue
        if np.ptp(xs) < 1e-9:
            out[i] = ys.mean()
            continue
        deg = 2 if (b - a) >= 8 and len(np.unique(np.round(xs, 6))) >= 4 else 1
        p = np.polyfit(xs - g, ys, deg)
        out[i] = p[-1]
    return out


def local_mean(xd, yd, grid, half_window):
    """Plain mean of yd over samples within +/- half_window of each grid point (NaN if none)."""
    xd, yd = np.asarray(xd, float), np.asarray(yd, float)
    o = np.argsort(xd)
    xd, yd = xd[o], yd[o]
    hw = np.broadcast_to(np.asarray(half_window, float), np.shape(grid))
    out = np.full(len(grid), np.nan)
    for i, (g, h) in enumerate(zip(grid, hw)):
        a, b = np.searchsorted(xd, g - h), np.searchsorted(xd, g + h)
        if b > a:
            out[i] = yd[a:b].mean()
    return out
