"""Shared code for the VoR Fig. 4 panels (Lin et al., The Innovation 7, 101254 (2026), PDF page 6, index 5).

The figure is an Origin vector export. Every data marker is a separate filled path in page.get_drawings().

Pass A (vector): marker centres = bbox centres of the marker paths; axis calibration from the vector major-tick
rectangles. Series = runs of consecutive markers in drawing order (a new series starts where the field jumps
back by more than 2 pt against the sweep direction).

Pass B (raster, independent): page rendered by MuPDF at 600 dpi; axes calibrated from the outward tick marks
found in the raster (major ticks = the long ones); band centres traced in a colour mask, columns where the
local slope is shallow and rows where it is steep. The pass-A curve, mapped into pass-B pixels with the pass-B
calibration, is used only to pick which band belongs to which curve and to choose the scan direction; a run is
accepted only if its length matches one clean band (so touching / merged curves give no pass-B value) and it
does not touch an occluder (black arrows / text, red stars).
"""
import json
import os
import sys

import fitz
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from digi_common import VOR, WORK, Axis, runs  # noqa: E402

PNO = 5          # 0-based page index; printed page 5 of the article = PDF page 6
DPI_B = 600
S600 = DPI_B / 72.0
STATS4 = os.path.join(os.path.dirname(__file__), "_stats_fig4.json")


_DR = None


def drawings():
    """page.get_drawings() of PDF page 6 (~137k paths; kept in memory only, ~20 s to extract)."""
    global _DR
    if _DR is None:
        _DR = fitz.open(VOR)[PNO].get_drawings()
    return _DR


def rcol(c):
    return tuple(round(v, 3) for v in c) if c else None


def black_rects(dr, region):
    out = []
    for g in dr:
        if g["type"] != "f" or not g.get("fill") or max(g["fill"]) > 0.05 or len(g["items"]) != 1:
            continue
        if g["items"][0][0] != "re" or not region.contains(g["rect"]):
            continue
        out.append(g["rect"])
    return out


def vector_axes(dr, region, xlabels, ylabels, left_side=True):
    """Frame + major-tick calibration from the vector rectangles inside 'region'.
    x majors: 0.51 pt wide, ~2.1 pt tall rectangles hanging below the bottom frame line;
    y majors: ~2.1 pt wide, 0.51 pt tall rectangles left of the left frame line (or right of the right one)."""
    rr = black_rects(dr, region)
    hl = [r for r in rr if r.width > 60 and r.height < 0.6]
    vl = [r for r in rr if r.height > 60 and r.width < 0.6]
    bottom = max(hl, key=lambda r: r.y0)
    top = min(hl, key=lambda r: r.y0)
    left = min(vl, key=lambda r: r.x0)
    right = max(vl, key=lambda r: r.x0)
    xt = sorted((r.x0 + r.x1) / 2 for r in rr if abs(r.width - 0.513) < 0.03 and 1.9 < r.height < 2.4
                and abs(r.y0 - (bottom.y0 + bottom.y1) / 2) < 0.4)
    if left_side:
        yt = sorted(((r.y0 + r.y1) / 2 for r in rr if abs(r.height - 0.513) < 0.03 and 1.9 < r.width < 2.4
                     and abs(r.x1 - (left.x0 + left.x1) / 2) < 0.4), reverse=True)
    else:
        yt = sorted(((r.y0 + r.y1) / 2 for r in rr if abs(r.height - 0.513) < 0.03 and 1.9 < r.width < 2.4
                     and abs(r.x0 - (right.x0 + right.x1) / 2) < 0.4), reverse=True)
    assert len(xt) == len(xlabels) and len(yt) == len(ylabels), (xt, yt)
    ax = Axis(xt, xlabels, "x [pt]")
    ay = Axis(yt, ylabels, "y [pt]")
    frame = fitz.Rect((left.x0 + left.x1) / 2, (top.y0 + top.y1) / 2, (right.x0 + right.x1) / 2,
                      (bottom.y0 + bottom.y1) / 2)
    return ax, ay, frame


def markers(dr, colour, nitems, frame, width=None):
    """(drawing index, cx, cy, w, h) of filled marker paths of the given colour whose centre is inside the frame."""
    out = []
    for i, g in enumerate(dr):
        if g["type"] != "f" or rcol(g.get("fill")) != colour or len(g["items"]) != nitems:
            continue
        r = g["rect"]
        cx, cy = (r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2
        if not (frame.x0 < cx < frame.x1 and frame.y0 < cy < frame.y1):
            continue
        if width is not None and not (width[0] <= r.width <= width[1]):
            continue
        out.append((i, cx, cy, r.width, r.height))
    return np.array(out)


def split_series(m, direction, jump=2.0):
    """Split markers (drawing order) into series where x moves against the sweep direction by > jump pt."""
    dx = np.diff(m[:, 1]) * direction
    br = np.where(dx < -jump)[0] + 1
    return np.split(np.arange(len(m)), br)


# ----------------------------------------------------------------------------- raster
def render(clip):
    pix = fitz.open(VOR)[PNO].get_pixmap(dpi=DPI_B, clip=clip, alpha=False)
    return np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, pix.n)[:, :, :3].copy()


def raster_axes(img, xlabels, ylabels, thr=110, major_min=12, right_side=False):
    """Frame lines and outward ticks from the raster. Returns Axis x, Axis y (pixel -> data), frame (x0,y0,x1,y1)."""
    dk = img.astype(int).max(axis=2) < thr
    H, W = dk.shape
    rows = runs(dk[:, int(0.3 * W):int(0.7 * W)].mean(axis=1) > 0.9)
    cols = runs(dk[int(0.3 * H):int(0.7 * H), :].mean(axis=0) > 0.9)
    # frame: the long lines; bottom = last row run, left = first column run
    top, bot = rows[0], rows[-1]
    left, right = cols[0], cols[-1]
    # x ticks: contiguous dark length below the bottom frame line, per column
    xt = []
    y_start = bot[1]
    for x in range(left[0] - 2, right[1] + 2):
        n = 0
        while y_start + n < H and dk[y_start + n, x]:
            n += 1
        xt.append(n)
    xt = np.array(xt)
    xmaj = [left[0] - 2 + 0.5 * (s + e - 1) for s, e in runs(xt >= major_min) if e - s < 10]
    # y ticks: contiguous dark length left of the left frame line (or right of the right line)
    yt = []
    for y in range(H):
        n = 0
        if right_side:
            while right[1] + n < W and dk[y, right[1] + n]:
                n += 1
        else:
            while left[0] - 1 - n >= 0 and dk[y, left[0] - 1 - n]:
                n += 1
        yt.append(n)
    yt = np.array(yt)
    ymaj = sorted([0.5 * (s + e - 1) for s, e in runs(yt >= major_min) if e - s < 10
                   and top[0] - 3 <= 0.5 * (s + e - 1) <= bot[1] + 3], reverse=True)
    assert len(xmaj) == len(xlabels) and len(ymaj) == len(ylabels), (xmaj, ymaj)
    ax = Axis(xmaj, xlabels, "x [px@600dpi]")
    ay = Axis(ymaj, ylabels, "y [px@600dpi]")
    frame = (left[1], top[1], right[0] - 1, bot[0] - 1)   # first/last pixel strictly inside the frame lines
    return ax, ay, frame


def colour_mask(img, kind):
    a = img.astype(int)
    r, g, b = a[:, :, 0], a[:, :, 1], a[:, :, 2]
    white = (r >= 254) & (g >= 254) & (b >= 254)
    if kind == "blue":
        return ((b - r) > 25) | white, (a.max(axis=2) < 120) | ((r - b) > 40)
    if kind == "red":
        return ((r - b) > 40) & ((r - g) > 40), a.max(axis=2) < 120
    raise ValueError(kind)


def _row_runs(v, gap=1):
    out = []
    for s, e in runs(v):
        if out and s - out[-1][1] <= gap:
            out[-1] = (out[-1][0], e)
        else:
            out.append((s, e))
    return out


def trace_band(mask, occ, gx, gy, D, tol=None, lo=0.75, hi=1.15, frame=None):
    """Band-centre samples (x_px, y_px) along one curve.
    gx, gy: the curve in this image's pixels (sorted by x); D: clean band thickness perpendicular to the curve (px).
    Shallow parts (|dy/dx| <= 1): column scan; steep parts: row scan, separately for each contiguous steep section."""
    from scipy.ndimage import uniform_filter1d
    H, W = mask.shape
    tol = 0.35 * D if tol is None else tol
    o = np.argsort(gx)
    gx, gy = np.asarray(gx, float)[o], np.asarray(gy, float)[o]
    X = np.arange(int(np.ceil(gx.min())), int(np.floor(gx.max())) + 1)
    if len(X) < 5:
        return np.zeros((0, 2))
    Y = np.interp(X, gx, gy)
    Ys = uniform_filter1d(Y, 9, mode="nearest")
    K = np.gradient(Ys)
    fx0, fy0, fx1, fy1 = frame if frame is not None else (0, 0, W - 1, H - 1)
    out = []

    def continuous(px, py, k):
        """Band continues on both sides along the curve direction (rejects isolated, non-overlapping markers)."""
        u = np.array([1.0, k]) / np.sqrt(1 + k * k)
        for sgn in (-1, 1):
            qx, qy = int(round(px + sgn * 0.6 * D * u[0])), int(round(py + sgn * 0.6 * D * u[1]))
            if not (0 <= qx < W and 0 <= qy < H) or not mask[max(qy - 1, 0):qy + 2, max(qx - 1, 0):qx + 2].any():
                return False
        return True

    def accept(line, oline, c0, L_eff):
        rr = _row_runs(line, gap=1)
        if not rr:
            return None
        s, e = min(rr, key=lambda t: abs(0.5 * (t[0] + t[1] - 1) - c0))
        c = 0.5 * (s + e - 1)
        L = e - s
        if abs(c - c0) > tol or not (lo * L_eff <= L <= hi * L_eff + 1):
            return None
        if oline[max(s - 2, 0):s].any() or oline[e:e + 2].any():
            return None
        return c

    for x, yg, k in zip(X, Y, K):
        if abs(k) > 1 or not (fx0 + 2 <= x <= fx1 - 2):
            continue
        Le = D * np.sqrt(1 + k * k)
        a, b = int(max(fy0 + 1, yg - 3 * Le)), int(min(fy1, yg + 3 * Le))
        if b - a < 3:
            continue
        c = accept(mask[a:b, x], occ[a:b, x], yg - a, Le)
        if c is not None and fy0 + 2 < a + c < fy1 - 2 and continuous(x, a + c, k):
            out.append((float(x), a + c))
    steep = np.abs(K) > 1
    for s, e in runs(steep):
        if e - s < 2:
            continue
        sx, sy, sk = X[s:e], Ys[s:e], K[s:e]
        oo = np.argsort(sy)
        for y in range(int(np.ceil(sy.min())), int(np.floor(sy.max())) + 1):
            if not (fy0 + 2 <= y <= fy1 - 2):
                continue
            xg = np.interp(y, sy[oo], sx[oo])
            k = np.interp(y, sy[oo], sk[oo])
            Le = D * np.sqrt(1 + 1.0 / (k * k))
            a, b = int(max(fx0 + 1, xg - 3 * Le)), int(min(fx1, xg + 3 * Le))
            if b - a < 3:
                continue
            c = accept(mask[y, a:b], occ[y, a:b], xg - a, Le)
            if c is not None and fx0 + 2 < a + c < fx1 - 2 and continuous(a + c, y, k):
                out.append((a + c, float(y)))
    return np.array(out) if out else np.zeros((0, 2))


def adaptive_window(xm, grid, hw, fac=1.6):
    """Per-grid-point half window: max(hw, fac x local spacing of the markers xm) so sparse stretches still get
    >= 3 markers."""
    xs = np.sort(np.asarray(xm, float))
    sp = np.diff(xs)
    if len(sp) == 0:
        return np.full(len(grid), hw)
    mid = 0.5 * (xs[1:] + xs[:-1])
    out = []
    for g in grid:
        j = np.argsort(np.abs(mid - g))[:4]
        out.append(max(hw, fac * float(np.max(sp[j]))))
    return np.array(out)


def on_grid(xd, yd, grid, half_window, min_pts=3):
    """Local quadratic (>= 8 samples) or linear regression evaluated at each grid point; NaN where the window holds
    fewer than min_pts samples or the samples do not straddle the grid point."""
    xd, yd = np.asarray(xd, float), np.asarray(yd, float)
    o = np.argsort(xd)
    xd, yd = xd[o], yd[o]
    out = np.full(len(grid), np.nan)
    hws = np.broadcast_to(np.asarray(half_window, float), np.shape(grid))
    for i, (g, h) in enumerate(zip(grid, hws)):
        a, b = np.searchsorted(xd, g - h), np.searchsorted(xd, g + h)
        if b - a < min_pts:
            continue
        xs, ys = xd[a:b], yd[a:b]
        if xs.min() > g or xs.max() < g or np.ptp(xs) < 1e-9:
            continue
        deg = 2 if (b - a) >= 8 and len(np.unique(np.round(xs, 6))) >= 4 else 1
        out[i] = np.polyfit(xs - g, ys, deg)[-1]
    return out


def save_stats4(panel, entry):
    allst = {}
    if os.path.exists(STATS4):
        with open(STATS4) as f:
            allst = json.load(f)
    allst[panel] = entry
    with open(STATS4, "w") as f:
        json.dump(allst, f, indent=1)


def fmt_num(v, nd=2):
    return (f"{v:.{nd}f}").replace(".", "p").replace("-", "m")
