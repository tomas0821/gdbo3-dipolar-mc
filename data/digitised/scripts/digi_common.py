"""Shared helpers for the GdBO3 figure digitisation (Lin et al., The Innovation 7, 101254 (2026)).

Paths, axis calibration, raster helpers, CSV writing and pass-A/pass-B comparison.
Everything here is deterministic; re-running the panel scripts reproduces the CSVs exactly.
"""
import json
import os

import numpy as np

PROJ = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
REFS = os.path.join(PROJ, "refs")
OUT = os.path.join(PROJ, "data", "digitised")
CHECK = os.path.join(OUT, "check")
WORK = os.path.join(OUT, "scripts", "_work")  # intermediate renders (re-creatable)
VOR = os.path.join(REFS, "Lin2026_Innovation_VoR_CC-BY.pdf")
SI = os.path.join(REFS, "Lin2026_Innovation_SI_CC-BY.pdf")
STATS = os.path.join(OUT, "scripts", "pass_stats.json")

for _d in (CHECK, WORK):
    os.makedirs(_d, exist_ok=True)


# ----------------------------------------------------------------------------- calibration
class Axis:
    """Linear map between a pixel/pt coordinate and a data value, fitted to tick positions."""

    def __init__(self, coords, values, name):
        coords = np.asarray(coords, float)
        values = np.asarray(values, float)
        A = np.vstack([coords, np.ones_like(coords)]).T
        (self.a, self.b), *_ = np.linalg.lstsq(A, values, rcond=None)
        self.coords, self.values, self.name = coords, values, name
        self.resid = values - (self.a * coords + self.b)

    def __call__(self, c):
        return self.a * np.asarray(c, float) + self.b

    def inv(self, v):
        return (np.asarray(v, float) - self.b) / self.a

    def describe(self, unit="px"):
        pts = "; ".join(f"{c:.3f}{unit}->{v:g}" for c, v in zip(self.coords, self.values))
        return f"{self.name}: {pts} (max tick residual {np.abs(self.resid).max():.2e} data units)"


def runs(mask1d):
    """Return list of (start, stop_exclusive) of True runs in a 1-D boolean array."""
    m = np.concatenate([[False], np.asarray(mask1d, bool), [False]])
    d = np.diff(m.astype(int))
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


def dark(img, thr=110):
    """Boolean mask of near-black pixels (axis lines, ticks, text) in an RGB uint8 array."""
    return (img.astype(int).max(axis=2) < thr)


def find_hline(dk, x0, x1, y0, y1, min_frac=0.8):
    """Rows (in [y0,y1)) whose dark coverage over [x0,x1) exceeds min_frac -> (top,bottom) of thickest line."""
    cov = dk[y0:y1, x0:x1].mean(axis=1)
    rr = runs(cov > min_frac)
    if not rr:
        raise RuntimeError("no horizontal axis line found")
    s, e = max(rr, key=lambda r: r[1] - r[0])
    return y0 + s, y0 + e  # exclusive end


def find_vline(dk, x0, x1, y0, y1, min_frac=0.8):
    cov = dk[y0:y1, x0:x1].mean(axis=0)
    rr = runs(cov > min_frac)
    if not rr:
        raise RuntimeError("no vertical axis line found")
    s, e = max(rr, key=lambda r: r[1] - r[0])
    return x0 + s, x0 + e


def tick_centres_1d(profile, min_len=1):
    """Centres of runs of True in a 1-D boolean profile with length >= min_len."""
    return [0.5 * (s + e - 1) for s, e in runs(profile) if e - s >= min_len]


# ----------------------------------------------------------------------------- comparison
def compare(yA, yB, full_scale, label):
    """Max / RMS |A-B| as % of the full-scale y range, over points where both passes exist."""
    yA, yB = np.asarray(yA, float), np.asarray(yB, float)
    ok = np.isfinite(yA) & np.isfinite(yB)
    if ok.sum() == 0:
        return {"curve": label, "n_both": 0, "max_pct_FS": None, "rms_pct_FS": None}
    d = (yA[ok] - yB[ok]) / full_scale * 100.0
    return {
        "curve": label,
        "n_A": int(np.isfinite(yA).sum()),
        "n_B": int(np.isfinite(yB).sum()),
        "n_both": int(ok.sum()),
        "max_pct_FS": float(np.abs(d).max()),
        "rms_pct_FS": float(np.sqrt(np.mean(d ** 2))),
        "mean_A_minus_B_pct_FS": float(d.mean()),
        "flag_gt_3pct": bool(np.abs(d).max() > 3.0),
    }


def save_stats(panel, entries):
    allst = {}
    if os.path.exists(STATS):
        with open(STATS) as f:
            allst = json.load(f)
    allst[panel] = entries
    with open(STATS, "w") as f:
        json.dump(allst, f, indent=1)


# ----------------------------------------------------------------------------- CSV
def write_csv(path, header_lines, colnames, cols, fmt="%.6g"):
    cols = [np.asarray(c, float) for c in cols]
    n = len(cols[0])
    with open(path, "w") as f:
        for h in header_lines:
            f.write("# " + h + "\n")
        f.write(",".join(colnames) + "\n")
        for i in range(n):
            vals = []
            for c in cols:
                v = c[i]
                vals.append("" if not np.isfinite(v) else (fmt % v))
            f.write(",".join(vals) + "\n")


def mean_ab(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    out = np.where(np.isfinite(a) & np.isfinite(b), 0.5 * (a + b), np.where(np.isfinite(a), a, b))
    return out


# ----------------------------------------------------------------------------- vector helpers
def replay_paths(page_rect, drawings, clip, dpi, bg=(1, 1, 1)):
    """Re-render only the given vector drawings (fills) on a blank page; returns RGB array and the
    pt->px transform (x_px = (x_pt-clip.x0)*s, y_px = (y_pt-clip.y0)*s)."""
    import fitz

    doc = fitz.open()
    pg = doc.new_page(width=page_rect.width, height=page_rect.height)
    sh = pg.new_shape()
    sh.draw_rect(page_rect)
    sh.finish(fill=bg, color=None)
    for g in drawings:
        for it in g["items"]:
            if it[0] == "l":
                sh.draw_line(it[1], it[2])
            elif it[0] == "c":
                sh.draw_bezier(it[1], it[2], it[3], it[4])
            elif it[0] == "re":
                sh.draw_rect(it[1])
            elif it[0] == "qu":
                sh.draw_quad(it[1])
        sh.finish(fill=g["fill"], color=None, even_odd=bool(g.get("even_odd")),
                  closePath=bool(g.get("closePath")))
    sh.commit()
    pix = pg.get_pixmap(dpi=dpi, clip=clip, alpha=False)
    arr = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, pix.n)[:, :, :3].copy()
    return arr, dpi / 72.0


def render_page(pdf, pno, dpi, clip=None):
    import fitz

    d = fitz.open(pdf)
    pix = d[pno].get_pixmap(dpi=dpi, clip=clip, alpha=False)
    return np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, pix.n)[:, :, :3].copy()
