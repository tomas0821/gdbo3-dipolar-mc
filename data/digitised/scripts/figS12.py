"""Fig. S12 of the Lin et al. SI (SI PDF page 7, embedded bitmap xref 24, 812x621 px, JPEG):
-Delta S_mag(T, B_i, B_f) vs T for B_i = 0.5, 1, 2, 3, 5, 7, 9 T and B_f = 0 T. Each curve is drawn as a thick band
of dense open-circle markers plus a line, one colour per B_i. Left axis J mol^-1 K^-1 (used); right axis J kg^-1 K^-1.

Series colours: the legend symbols are small and washed out by anti-aliasing, so each pass samples the series
colour from the band itself at T = 4.5 K, where all seven bands are separated; the band-to-legend assignment is by
hue order (blue 9 T, teal 7 T, green-teal 5 T, pale green 3 T, red-pink 1 T, orange 2 T, crimson 0.5 T), which also
matches the legend's top-to-bottom order of hues and the sign of -dS for 0.5 T at T > 2 K (S10: S(0.5 T) > S(0 T)).
Pass A: native bitmap (JPEG as embedded); own tick calibration; binary colour masks (mixing-segment classifier);
        band centre = run mid-point (columns where shallow, rows where steep, each steep piece separately).
        Partly covered band (run < 0.9 clean width, touching a band drawn later): free edge +/- half a clean width.
Pass B: SI page rendered at 600 dpi (~3.0x); own calibration and own colour samples; soft membership; band centre =
        membership-weighted centroid of the run.
Grid: T = 0.1-5 K, step 0.025 K; local quadratic/linear fit of band-centre samples, window +/- 0.04 K.
"""
import json
import os
import sys

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi

sys.path.insert(0, os.path.dirname(__file__))
from digi_common import CHECK, OUT, compare, mean_ab, write_csv  # noqa: E402
import si_common as sc  # noqa: E402
import si_series as ss  # noqa: E402

XREF, PNO = 24, 6
BI = ["0.5", "1", "2", "3", "5", "7", "9"]                 # legend order = drawing order (9 T on top)
ANCHOR_S = {"0.5": -0.59, "1": 0.66, "2": 0.30, "3": 2.95, "5": 5.53, "7": 8.97, "9": 11.24}   # S at T = 4.5 K
FS = 15.0
STATS_JSON = os.path.join(os.path.dirname(__file__), "_stats_figS9_S10_S12.json")


def band_palette(img, ax, ay):
    x = int(round(ax.inv(4.5)))
    pal = []
    for B in BI:
        y0, y1 = int(ay.inv(ANCHOR_S[B] + 0.15)), int(ay.inv(ANCHOR_S[B] - 0.15)) + 1
        px = img[y0:y1, x - 2: x + 3].reshape(-1, 3).astype(int)
        d = np.sqrt(((255 - px) ** 2).sum(1))
        pal.append(tuple(np.median(px[d >= np.percentile(d, 60)], 0)))
    return pal


def extract(img, scale, soft):
    ft = sc.frame_and_ticks(img)
    ax = ss.major_axis(ft["bottom"], 0.0, 1.0, "x T(K)")
    ay = ss.major_axis(ft["left"], 15.0, -5.0, "y-left -dS_mag(J/mol K)")
    ayr = ss.major_axis(ft["right"], 60.0, -20.0, "y-right -dS_mag(J/kg K)")
    H, W, _ = img.shape
    pal = band_palette(img, ax, ay)
    m = int(round(2 * scale))
    region = np.zeros((H, W), bool)
    region[ft["top"][1] + m: ft["bot"][0] - m, ft["left_line"][1] + m: ft["right_line"][0] - m] = True
    region[: int(ay.inv(13.3)), :] = False                                    # 'B_i =', 'B_f = 0 T' labels
    region[: int(ay.inv(5.6)), : int(ax.inv(0.95))] = False                   # legend box
    tol = 45
    masks, wts, lab, alp = ss.series_masks(img, pal, tol, [0.5] * 7, region)
    # clean band width per series: median column-run length at T = 2.6-4.8 K (bands separated, shallow)
    D = []
    xs = range(int(ax.inv(2.6)), int(ax.inv(4.8)), max(1, int(scale)))
    for k, B in enumerate(BI):
        L = []
        for x in xs:
            yg = ay.inv(np.interp(ax(x), [2.6, 4.8], [ANCHOR_S[B], ANCHOR_S[B]]))
            rr = [r for r in sc._merged(masks[k][:, x], int(round(1.5 * scale))) if abs(0.5 * (r[0] + r[1]) - yg) < 0.8 / abs(ay.a)]
            if len(rr) == 1:
                L.append(rr[0][1] - rr[0][0])
        D.append(float(np.median(L)) if L else np.nan)
    Dm = float(np.nanmedian(D))
    out = {}
    gap = int(round(1.5 * scale))
    for k, B in enumerate(BI):
        later = np.zeros_like(region)
        for j in range(k + 1, len(BI)):
            later |= masks[j]
        gx, gy = ss.guide(masks[k], int(ax.inv(0.1)), int(ax.inv(4.98)), smooth=int(round(5 * scale)) | 1,
                          med=int(round(5 * scale)) | 1)
        smp = ss.trace_series(masks[k], wts[k] if soft else None, later, gx, gy, 6 * scale, Dm, gap,
                              look=int(round(3 * scale)))
        out[B] = np.array([(ax(x), ay(y), mo, h) for x, y, mo, h in smp]) if smp else np.zeros((0, 4))
    return out, dict(ax=ax, ay=ay, ayr=ayr, pal=pal, D=D, Dm=Dm, ft=ft, masks=masks)


def main():
    imgA, _ = sc.native_image(XREF)
    imgB, rectB = sc.rendered_image(PNO, XREF, 600)
    sB = imgB.shape[1] / imgA.shape[1]
    rA, cA = extract(imgA, 1.0, False)
    rB, cB = extract(imgB, sB, True)
    pal_txt = lambda p: "; ".join(f"{b} T=({int(c[0])},{int(c[1])},{int(c[2])})" for b, c in zip(BI, p))
    common = [
        "Source: refs/Lin2026_Innovation_SI_CC-BY.pdf (Lin et al., The Innovation 7, 101254 (2026), Supplemental"
        " Information, CC BY 4.0), PDF page 7, Figure S12 (embedded bitmap 812x621 px, xref 24, JPEG).",
        "Adapted from [Lin 2026], CC BY 4.0. Machine digitisation of a raster figure.",
        "Caption as printed: 'Magnetic entropy changes result in dS_mag vs. T of GdBO3 under final fields 0 T.'"
        " Panel annotations: 'B_i =' (legend 0.5, 1, 2, 3, 5, 7, 9 T) and 'B_f = 0 T'; dashed line at 0 (T < 1.55 K).",
        "Axis labels as printed: x 'T (K)'; left y '- dS_mag(T, B_i, B_f) (J mol^-1 K^-1)'; right y"
        " '- dS_mag (J kg^-1 K^-1)'. Values are on the LEFT axis. Main text: dS_mag(T,Bi,Bf) = S_mag(T,Bi) - S_mag(T,Bf),"
        " so the plotted -dS = S_mag(T, 0 T) - S_mag(T, B_i); B_perp.",
        "Pass A calibration (native px): " + cA["ax"].describe() + " | " + cA["ay"].describe(),
        "Pass B calibration (600 dpi render px): " + cB["ax"].describe() + " | " + cB["ay"].describe(),
        "Right-axis ticks (not used; pass A): " + cA["ayr"].describe() + ". Implied conversion (J/kg K) / (J/mol K) ="
        f" {abs(cA['ay'].a / cA['ayr'].a) * 1000:.1f} g/mol (GdBO3 formula mass 216.06 g/mol).",
        "Series colours (sampled from each band at T = 4.5 K; legend symbols are too washed out) pass A: "
        + pal_txt(cA["pal"]) + "; pass B: " + pal_txt(cB["pal"]) + ".",
        "Series assignment by hue order of the legend (0.5 T crimson, 1 T red-pink, 2 T orange, 3 T pale green, 5 T"
        " green-teal, 7 T teal, 9 T blue); the 1 T / 0.5 T (both red) assignment is the one to double-check: the darker"
        " crimson band (negative above 2 K) is 0.5 T, consistent with S10 where S(0.5 T) > S(0 T) above 2 K.",
        "Low-T ambiguity: the 9 T band is traced only from T = 0.60 K up. Below 0.6 K a single chain of open rings"
        " (T = 0.37-0.6 K, -dS = 0.9-3.0) continues the 9 T/7 T pair; its colour classifies as 7 T, so it is in the 7 T"
        " file. If those rings are in fact 9 T (or both curves coincide there), the 9 T values at T < 0.6 K are missing.",
        f"Clean band width (perpendicular): pass A {cA['Dm']:.1f} px = {cA['Dm'] * abs(cA['ay'].a):.3f} J/mol K;"
        f" pass B {cB['Dm']:.1f} px. Bands drawn later (legend order; 9 T on top) cover earlier ones where they"
        " overlap; 'hidden_frac_A' > 0 = value from the free edge of a partly covered band.",
        "Grid T = 0.1-5 K step 0.025 K; local quadratic/linear fit of band-centre samples (window +/- 0.04 K), after"
        " dropping samples > max(3 MAD, 0.08 J/mol K) off a local linear fit. Empty = no reliable value.",
    ]
    hw = 0.04
    G = np.round(np.arange(0.1, 5.0001, 0.025), 4)
    stats, curves = [], {}
    for B in BI:
        a, b = rA[B], rB[B]
        a = a[ss.clean_samples(a[:, 0], a[:, 1], 0.06, floor=0.08)] if len(a) else a
        b = b[ss.clean_samples(b[:, 0], b[:, 1], 0.06, floor=0.08)] if len(b) else b
        ya = sc.on_grid(a[:, 0], a[:, 1], G, hw) if len(a) else np.full(len(G), np.nan)
        yb = sc.on_grid(b[:, 0], b[:, 1], G, hw) if len(b) else np.full(len(G), np.nan)
        hid = sc.local_mean(a[:, 0], a[:, 3].astype(float), G, hw) if len(a) else np.full(len(G), np.nan)
        ok = np.isfinite(ya) | np.isfinite(yb)
        name = f"FigS12_dS_Bi{B.replace('.', 'p')}T.csv"
        write_csv(os.path.join(OUT, name), common + [f"Curve: -dS_mag(T) for B_i = {B} T, B_f = 0 T."],
                  ["T_K", "minus_dS_J_per_molK_passA", "minus_dS_J_per_molK_passB", "minus_dS_J_per_molK_mean",
                   "hidden_frac_A"],
                  [G[ok], ya[ok], yb[ok], mean_ab(ya, yb)[ok], np.round(hid[ok], 2)])
        st = compare(ya, yb, FS, name)
        stats.append(st)
        curves[B] = (G, ya, yb)
    allst = json.load(open(STATS_JSON)) if os.path.exists(STATS_JSON) else {}
    allst["FigS12"] = dict(curves=stats, D_native=cA["D"], D_600=cB["D"], full_scale="15 J/mol K (axis -1 to 15)")
    json.dump(allst, open(STATS_JSON, "w"), indent=1)
    # ---- overlay (native x3): pass A black polyline, pass B magenta dots (every 2nd grid point)
    f = 3
    ov = Image.fromarray(imgA).resize((imgA.shape[1] * f, imgA.shape[0] * f), Image.NEAREST)
    dr = ImageDraw.Draw(ov)
    ax, ay = cA["ax"], cA["ay"]
    for B, (g, ya, yb) in curves.items():
        pts = [((ax.inv(t) + 0.5) * f, (ay.inv(v) + 0.5) * f) if np.isfinite(v) else None for t, v in zip(g, ya)]
        for p0, p1 in zip(pts[:-1], pts[1:]):
            if p0 is not None and p1 is not None:
                dr.line([p0, p1], fill=(0, 0, 0), width=1)
        for t, v in list(zip(g, yb))[::2]:
            if np.isfinite(v):
                x, y = (ax.inv(t) + 0.5) * f, (ay.inv(v) + 0.5) * f
                dr.rectangle([x - 1, y - 1, x + 1, y + 1], fill=(255, 0, 255))
    ov.save(os.path.join(CHECK, "FigS12.png"))
    for nm, (t0, t1, s0, s1) in {"lowT": (0.0, 2.3, -1.0, 3.2), "rise": (0.2, 2.2, 0.0, 12.0)}.items():
        x0, x1 = int(ax.inv(t0) * f), int(ax.inv(t1) * f)
        y0, y1 = int(ay.inv(s1) * f), int(ay.inv(s0) * f)
        ov.crop((x0, y0, x1, y1)).save(os.path.join(CHECK, f"FigS12_zoom_{nm}.png"))
    for s in stats:
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in s.items()})
    print("D", cA["D"], cA["Dm"], cB["D"], cB["Dm"])
    print(cA["ax"].describe(), cA["ay"].describe(), cA["ayr"].describe(), sep="\n")
    print(cB["ax"].describe(), cB["ay"].describe(), sep="\n")
    print(cA["pal"]); print(cB["pal"])
    return cA


if __name__ == "__main__":
    main()
