"""Fig. S6 of the Lin et al. SI (SI PDF page 4, embedded bitmap xref 12, 771x583 px, 221 ppi on the page):
chi(T) (left axis) and (chi-chi0)^-1 (right axis), 1.8-300 K, B = 0.2 T, B|| (pink) and B_perp (blue); white dashed
Curie-Weiss fits (100-250 K) are not digitised.

Pass A: native embedded bitmap (lossless extraction); calibration from its tick marks; binary colour masks;
        band centre = run mid-point, scanned by columns where the curve is shallow and by rows where it is steep.
Pass B: SI page rendered by MuPDF at 600 dpi (resampled); calibration from its own tick marks; soft colour
        membership; band centre = membership-weighted centroid of the run.
Both: the blue (B_perp) markers are drawn on top of the pink (B||) ones. Where a pink run touches blue pixels at
one end it is treated as partly hidden and its centre is put half a clean band width from its free edge.
A rough Curie-Weiss guide (printed Theta, C ~ 8) is used only to choose which run belongs to which curve
(chi vs its inverse share a colour) and to pick the scan direction; the values come from the pixels.
"""
import os
import sys

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(__file__))
from digi_common import CHECK, OUT, compare, mean_ab, save_stats, write_csv  # noqa: E402
import si_common as sc  # noqa: E402

XREF, PNO = 12, 3
XV = [0, 50, 100, 150, 200, 250, 300]
YLV = [1.5, 1.25, 1.0, 0.75, 0.5, 0.25, 0.0]           # left ticks, top to bottom
YRV = [40, 35, 30, 25, 20, 15, 10, 5, 0]                 # right ticks, top to bottom
FS = {"chi": 1.5, "inv": 40.0}
GUIDE = {"par": (8.35, -5.7), "perp": (8.65, -7.4)}     # (C, Theta) for the run-selection guide only


def masks(img, soft=False):
    a = img.astype(float)
    R, G, B = a[..., 0], a[..., 1], a[..., 2]
    if not soft:
        pink = (R > 190) & (G < 110) & (B > 80) & (B < 210) & (R - G > 120)
        blue = (B > 120) & (R < 110) & (G < 110) & (B - R > 80) & (B - G > 70)
        return pink, blue
    # soft membership: distance to the pure series colour, 1 at the colour, 0 at >= 140 (RGB units)
    dp = np.sqrt((R - 245) ** 2 + (G - 5) ** 2 + (B - 135) ** 2)
    db = np.sqrt((R - 5) ** 2 + (G - 20) ** 2 + (B - 180) ** 2)
    wp, wb = np.clip(1 - dp / 140, 0, 1), np.clip(1 - db / 140, 0, 1)
    return wp, wb


def calibrate(img):
    ft = sc.frame_and_ticks(img)
    def clean(t):
        m = max(n for c, n in t)
        return [(c, n) for c, n in t if n >= 0.4 * m]
    ax = sc.axis_from_ticks(clean(ft["bottom"]), XV, "x T(K)")
    ayl = sc.axis_from_ticks(clean(ft["left"]), YLV, "y-left chi")
    ayr = sc.axis_from_ticks(clean(ft["right"]), YRV, "y-right inv")
    return ax, ayl, ayr, ft


def extract(img, soft, scale):
    ax, ayl, ayr, ft = calibrate(img)
    H, W, _ = img.shape
    if soft:
        wp, wb = masks(img, soft=True)
        pink, blue = wp > 0.5, wb > 0.5
    else:
        pink, blue = masks(img)
        wp = wb = None
    # exclusions: legend (symbols + coloured labels) and the coloured parameter labels at the top
    excl = np.zeros((H, W), bool)
    def box(T0, T1, c0, c1):
        x0, x1 = int(ax.inv(T0)), int(ax.inv(T1))
        y0, y1 = int(ayl.inv(c1)), int(ayl.inv(c0))
        excl[max(y0, 0):y1, max(x0, 0):x1] = True
    box(215, 305, 0.14, 0.37)
    box(60, 195, 1.27, 1.6)
    pink &= ~excl
    blue &= ~excl
    # clean band thickness D (perpendicular), from the blue chi band at high T (flat, unoccluded)
    T = np.linspace(1.8, 300, 4000)
    res = {}
    gap, tol = int(round(3 * scale)), 14 * scale
    # first pass on blue chi at high T to get D
    C, Th = GUIDE["perp"]
    gx, gy = ax.inv(T), ayl.inv(C / (T - Th))
    smp = sc.trace(blue, gx, gy, tol, gap=gap)
    sm = np.array([s for s in smp if s[2] == 0 and ax(s[0]) > 150])
    Ls = []
    for x, y, _, _ in sm:
        col = blue[:, int(x)]
        yy = int(round(y))
        a_, b_ = yy, yy
        while a_ > 0 and col[a_ - 1]:
            a_ -= 1
        while b_ < H - 1 and col[b_ + 1]:
            b_ += 1
        Ls.append(b_ - a_ + 1)
    D = float(np.median(Ls))
    for d in ("par", "perp"):
        C, Th = GUIDE[d]
        mk, wt = (pink, wp) if d == "par" else (blue, wb)
        occ = blue if d == "par" else None
        for kind in ("chi", "inv"):
            if kind == "chi":
                gx, gy = ax.inv(T), ayl.inv(C / (T - Th))
            else:
                gx, gy = ax.inv(T), ayr.inv((T - Th) / C)
            smp = sc.trace(mk, gx, gy, tol, D=D, occ=occ, gap=gap, weight=wt)
            s = np.array([(ax(x), (ayl if kind == "chi" else ayr)(y), m, h) for x, y, m, h in smp])
            # chi and its inverse cross near 35-45 K in the same colour: drop samples there
            keep = ~((s[:, 0] > 30) & (s[:, 0] < 50))
            res[(kind, d)] = s[keep]
    return res, dict(ax=ax, ayl=ayl, ayr=ayr, D=D, ft=ft)


def grid():
    return np.r_[np.arange(1.8, 10.0, 0.1), np.arange(10.0, 40.0, 0.25), np.arange(40.0, 300.01, 1.0)]


def main():
    imgA, pathA = sc.native_image(XREF)
    imgB, rectB = sc.rendered_image(PNO, XREF, 600)
    sA = imgB.shape[1] / imgA.shape[1]
    resA, cA = extract(imgA, soft=False, scale=1.0)
    resB, cB = extract(imgB, soft=True, scale=sA)
    G = grid()
    stats = []
    common = [
        "Source: refs/Lin2026_Innovation_SI_CC-BY.pdf (Lin et al., The Innovation 7, 101254 (2026), Supplemental"
        " Information, CC BY 4.0), PDF page 4, Figure S6 (embedded bitmap 771x583 px, xref 12).",
        "Adapted from [Lin 2026], CC BY 4.0. Machine digitisation of a raster figure.",
        "Printed annotations: 'B = 0.2 T'; B||: Theta = -5.7 K, chi0 = -1*10^-3; B_perp: Theta = -7.4 K,"
        " chi0 = -2*10^-4 (CW fit 100-250 K per the caption).",
        "Axis labels as printed: x 'T (K)'; left y 'chi (emu mol^-1 Oe^-1)'; right y '(chi-chi0)^-1 (emu^-1 mol Oe)'.",
        "Pass A calibration (native px): " + cA["ax"].describe() + " | " + cA["ayl"].describe() + " | "
        + cA["ayr"].describe(),
        "Pass B calibration (600 dpi render px): " + cB["ax"].describe() + " | " + cB["ayl"].describe() + " | "
        + cB["ayr"].describe(),
        "Grid: 1.8-10 K step 0.1 K, 10-40 K step 0.25 K, 40-300 K step 1 K; values from a local quadratic/linear fit of the"
        " band-centre samples (window +/- max(step, 1.6 native px = 0.82 K)). Empty = no reliable samples.",
        "Native resolution is ~1.95 px/K and ~315 px per emu/mol/Oe: below ~10 K the T coordinate of a point is"
        " uncertain by ~+/-0.3 K. Use Fig. 3A (vector) for 2-50 K; S6 is mainly for 50-300 K.",
    ]
    curves = {}
    for kind in ("chi", "inv"):
        for d in ("par", "perp"):
            a, b = resA[(kind, d)], resB[(kind, d)]
            hwA = np.maximum(np.r_[np.diff(G), np.diff(G)[-1]], 1.6 * abs(cA["ax"].a))
            ya = sc.on_grid(a[:, 0], a[:, 1], G, hwA)
            yb = sc.on_grid(b[:, 0], b[:, 1], G, hwA)
            # fraction of hidden-edge samples near each grid point (pass A)
            hid = sc.local_mean(a[:, 0], a[:, 3].astype(float), G, hwA)
            lbl = "B|| (pink)" if d == "par" else "B_perp (blue)"
            what = "chi(T), left axis" if kind == "chi" else "(chi-chi0)^-1 vs T, right axis"
            col = "chi_emu_per_mol_Oe" if kind == "chi" else "invchi_emu^-1_mol_Oe"
            name = f"FigS6_{'chi' if kind == 'chi' else 'invchi'}_{'Bpar' if d == 'par' else 'Bperp'}.csv"
            extra = []
            if d == "par":
                extra = ["B|| markers lie UNDER the B_perp markers; 'hidden_frac_A' > 0 marks grid points whose pass-A"
                         " value came (partly) from the visible edge of a partly covered band."]
            ok = np.isfinite(ya) | np.isfinite(yb)
            cols = [G[ok], ya[ok], yb[ok], mean_ab(ya, yb)[ok]]
            names = ["T_K", col + "_passA", col + "_passB", col + "_mean"]
            if d == "par":
                cols.append(np.round(hid[ok], 2)); names.append("hidden_frac_A")
            write_csv(os.path.join(OUT, name), common + [f"Curve: {what}, {lbl}."] + extra, names, cols)
            st = compare(ya, yb, FS[kind], name)
            st["T_range_A"] = [float(np.nanmin(np.where(np.isfinite(ya), G, np.nan))),
                               float(np.nanmax(np.where(np.isfinite(ya), G, np.nan)))]
            stats.append(st)
            curves[(kind, d)] = (G, ya, yb)
    save_stats("FigS6", dict(curves=stats, D_native_px=cA["D"], D_600dpi_px=cB["D"],
                             full_scale="chi 1.5 emu/mol/Oe; inverse 40 emu^-1 mol Oe"))
    # overlay on the native image (upscaled x3 for visibility)
    f = 3
    ov = Image.fromarray(imgA).resize((imgA.shape[1] * f, imgA.shape[0] * f), Image.NEAREST)
    dr = ImageDraw.Draw(ov)
    ax, ayl, ayr = cA["ax"], cA["ayl"], cA["ayr"]
    for (kind, d), (g, ya, yb) in curves.items():
        ay = ayl if kind == "chi" else ayr
        for t, v in zip(g, ya):
            if np.isfinite(v):
                x, y = (ax.inv(t) + 0.5) * f, (ay.inv(v) + 0.5) * f
                dr.rectangle([x - 1, y - 1, x + 1, y + 1], fill=(0, 200, 0))
        for t, v in list(zip(g, yb))[::4]:
            if np.isfinite(v):
                x, y = (ax.inv(t) + 0.5) * f, (ay.inv(v) + 0.5) * f
                dr.ellipse([x - 3, y - 3, x + 3, y + 3], outline=(255, 160, 0))
    ov.save(os.path.join(CHECK, "FigS6.png"))
    x0, x1 = int(ax.inv(0) * f) - 10, int(ax.inv(45) * f)
    y0, y1 = int(ayl.inv(1.3) * f), int(ayl.inv(0.0) * f) + 10
    ov.crop((x0, y0, x1, y1)).save(os.path.join(CHECK, "FigS6_zoom_lowT.png"))
    for s in stats:
        print(s)
    print("D", cA["D"], cB["D"])
    print(cA["ax"].describe(), cA["ayl"].describe(), cA["ayr"].describe(), sep="\n")
    print(cB["ax"].describe(), cB["ayl"].describe(), cB["ayr"].describe(), sep="\n")


if __name__ == "__main__":
    main()
