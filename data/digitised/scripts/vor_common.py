"""Helpers for the vector VoR panels digitised in the second round (Fig. 2A, 2B, 2D, 3C-F).

Pass A works on page.get_drawings(): Origin exports every marker as one filled path (ring markers: an outer and an
inner circle in one path, so the bbox centre is the marker centre) and every tick as a filled rectangle.
Pass B works on a 600-dpi MuPDF render of the page: independent tick calibration from dark runs in the raster, and
marker centres from a fixed-size template correlation on a soft colour-membership map of the series colour.
"""
import os
import sys

import fitz
import numpy as np
from scipy import ndimage as ndi

sys.path.insert(0, os.path.dirname(__file__))
from digi_common import VOR, Axis, runs  # noqa: E402


def rnd(c, n=3):
    return tuple(round(float(v), n) for v in c)


def drawings_in(pno, clip):
    page = fitz.open(VOR)[pno]
    dr = page.get_drawings()
    return [(i, g) for i, g in enumerate(dr) if g.get("fill") is not None and clip.contains(g["rect"])]


def centre(r):
    return 0.5 * (r.x0 + r.x1), 0.5 * (r.y0 + r.y1)


def black_rects(inside):
    """Filled single-rectangle black paths (Origin ticks and frame lines): list of (idx, rect)."""
    return [(i, g["rect"]) for i, g in inside if max(g["fill"]) < 0.05 and len(g["items"]) == 1]


def black_polys(inside, nitems=3):
    """Ticks drawn as small black polygons (used by the insets)."""
    return [(i, g["rect"]) for i, g in inside if max(g["fill"]) < 0.05 and len(g["items"]) == nitems]


def markers(inside, colour, nitems=(12,), size=None, tol=0.05, region=None, exclude=None):
    """Centres (bbox) of filled marker paths of a given fill colour. region/exclude: fitz.Rect or callables."""
    out = []
    for i, g in inside:
        if rnd(g["fill"]) != rnd(colour) or len(g["items"]) not in nitems:
            continue
        r = g["rect"]
        if size is not None and abs(r.width - size) > tol:
            continue
        cx, cy = centre(r)
        if region is not None and not region(cx, cy):
            continue
        if exclude is not None and exclude(cx, cy):
            continue
        out.append((i, cx, cy, r.width, r.height))
    return out


# ----------------------------------------------------------------------------- raster pass B
def render(pno, clip, dpi=600):
    pix = fitz.open(VOR)[pno].get_pixmap(dpi=dpi, clip=clip, alpha=False)
    img = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, pix.n)[:, :, :3].copy()
    s = dpi / 72.0
    return img, s


def membership(img, colour255, tol):
    """Soft membership of every pixel to an RGB colour: 1 at the colour, falling linearly to 0 at distance tol."""
    d = np.sqrt(((img.astype(float) - np.asarray(colour255, float)[None, None, :]) ** 2).sum(-1))
    return np.clip(1.0 - d / tol, 0.0, 1.0)


def ring_template(r_in, r_out, pad=2):
    R = int(np.ceil(r_out)) + pad
    yy, xx = np.mgrid[-R:R + 1, -R:R + 1]
    rr = np.hypot(xx, yy)
    t = ((rr >= r_in) & (rr <= r_out)).astype(float)
    return t


def square_template(h_in, h_out, pad=2):
    R = int(np.ceil(h_out)) + pad
    yy, xx = np.mgrid[-R:R + 1, -R:R + 1]
    m = np.maximum(np.abs(xx), np.abs(yy))
    return ((m >= h_in) & (m <= h_out)).astype(float)


def template_peaks(w, tmpl, score_min, min_sep, inner_penalty=None):
    """Normalised correlation of membership map w with a 0/1 template; local maxima with score >= score_min.
    Score = fraction of the template's pixels covered by the colour. Sub-pixel refinement by a 3x3 quadratic.
    inner_penalty: optional 0/1 template of the marker's interior; pixels of the colour there reduce the score
    (separates ring markers from solid line crossings)."""
    sc = ndi.correlate(w, tmpl / tmpl.sum(), mode="constant")
    if inner_penalty is not None:
        sc = sc - 0.5 * ndi.correlate(w, inner_penalty / inner_penalty.sum(), mode="constant")
    mx = ndi.maximum_filter(sc, size=2 * int(min_sep) + 1)
    pk = np.argwhere((sc == mx) & (sc >= score_min))
    out = []
    H, W = sc.shape
    for y, x in pk:
        if 1 <= y < H - 1 and 1 <= x < W - 1:
            z = sc[y - 1:y + 2, x - 1:x + 2]
            dx = 0.5 * (z[1, 0] - z[1, 2]) / (z[1, 0] - 2 * z[1, 1] + z[1, 2] + 1e-12)
            dy = 0.5 * (z[0, 1] - z[2, 1]) / (z[0, 1] - 2 * z[1, 1] + z[2, 1] + 1e-12)
            dx, dy = np.clip(dx, -0.5, 0.5), np.clip(dy, -0.5, 0.5)
        else:
            dx = dy = 0.0
        out.append((x + dx, y + dy, float(sc[y, x])))
    return out, sc


def raster_ticks(img, s, axis_line_pt, side, span_pt, maj_len_pt, min_len_pt=0.3, thr=110, clip_origin=(0, 0),
                 line_tol_pt=0.6):
    """Tick centres along one axis line in the raster.

    axis_line_pt: rough position (pt, page coordinates) of the axis line (y for bottom, x for left);
    side: 'below' or 'left' (ticks outside the frame) or 'above'/'right';
    span_pt: (lo, hi) page-pt extent along the axis to search;
    maj_len_pt: ticks whose dark length >= 0.8*maj_len_pt are major.
    Returns (major_centres_px, all_centres_px, line_edges_px). Everything is located in the raster itself; the
    rough positions only bound the search."""
    dk = img.astype(int).max(axis=2) < thr
    ox, oy = clip_origin
    H, W = dk.shape
    lo, hi = [int(round((v - (ox if side in ("below", "above") else oy)) * s)) for v in span_pt]
    if side in ("below", "above"):
        y0 = int(round((axis_line_pt - oy - line_tol_pt) * s)); y1 = int(round((axis_line_pt - oy + line_tol_pt) * s))
        cov = dk[y0:y1, lo:hi].mean(axis=1)
        rr = runs(cov > 0.8)
        a, b = max(rr, key=lambda r: r[1] - r[0])
        top, bot = y0 + a, y0 + b          # line rows [top, bot)
        L = int(np.ceil(1.6 * maj_len_pt * s))
        strip = dk[bot: bot + L, :] if side == "below" else dk[top - L: top, :][::-1]
        prof = strip[1]
        cand = []
        for a_, b_ in runs(prof):
            if b_ - a_ > 0.8 * s or not (lo - 3 <= a_ <= hi + 3):
                continue
            n = 0
            for c in range(a_, b_):
                m = 0
                while m < L and strip[m, c]:
                    m += 1
                n = max(n, m)
            if n >= min_len_pt * s:
                cand.append((0.5 * (a_ + b_ - 1), n))
        maj = [c for c, n in cand if n >= 0.8 * maj_len_pt * s]
        return maj, cand, (top, bot)
    else:
        x0 = int(round((axis_line_pt - ox - line_tol_pt) * s)); x1 = int(round((axis_line_pt - ox + line_tol_pt) * s))
        cov = dk[lo:hi, x0:x1].mean(axis=0)
        rr = runs(cov > 0.8)
        a, b = max(rr, key=lambda r: r[1] - r[0])
        lft, rgt = x0 + a, x0 + b
        L = int(np.ceil(1.6 * maj_len_pt * s))
        strip = dk[:, lft - L: lft][:, ::-1] if side == "left" else dk[:, rgt: rgt + L]
        prof = strip[:, 1]
        cand = []
        for a_, b_ in runs(prof):
            if b_ - a_ > 0.8 * s or not (lo - 3 <= a_ <= hi + 3):
                continue
            n = 0
            for r_ in range(a_, b_):
                m = 0
                while m < L and strip[r_, m]:
                    m += 1
                n = max(n, m)
            if n >= min_len_pt * s:
                cand.append((0.5 * (a_ + b_ - 1), n))
        maj = [c for c, n in cand if n >= 0.8 * maj_len_pt * s]
        return maj, cand, (lft, rgt)


def pair(xa, ya, xb, yb, tol):
    """For every pass-A point, the nearest pass-B point within tol (same units); returns index array (-1 = none).
    Each pass-B point is used at most once (greedy by distance)."""
    xa, ya, xb, yb = map(lambda v: np.asarray(v, float), (xa, ya, xb, yb))
    idx = -np.ones(len(xa), int)
    if len(xb) == 0:
        return idx
    d = np.hypot(xa[:, None] - xb[None, :], ya[:, None] - yb[None, :])
    used = set()
    for flat in np.argsort(d, axis=None):
        i, j = np.unravel_index(flat, d.shape)
        if d[i, j] > tol:
            break
        if idx[i] >= 0 or j in used:
            continue
        idx[i] = j
        used.add(j)
    return idx
