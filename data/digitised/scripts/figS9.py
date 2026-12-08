"""Fig. S9 of the Lin et al. SI (SI PDF page 6, embedded bitmap xref 19, 810x620 px, lossless PNG):
M(B_perp) at T = 0.4, 0.6, 0.8, 1.0, 1.4, 1.8 K; open-circle markers joined by thin lines, one legend colour each.

The series are drawn in legend order, so 1.8 K lies on top and 0.4 K at the bottom; where the chains overlap only the
free edge of a lower series is visible. Same protocol as Fig. S7:
Pass A: native bitmap; own tick calibration; binary colour masks (mixing-segment classifier); band centre = run
        mid-point (columns where shallow, rows where steep). A run shorter than 0.9 of a clean band that touches
        another series is partly hidden: centre = free edge +/- half a clean band (= half a marker diameter).
Pass B: SI page rendered at 600 dpi (resampled, ~3.0x); own tick calibration and own legend colours; soft colour
        membership; band centre = membership-weighted centroid of the run.
Grid values: local quadratic/linear fit of band-centre samples, window +/- 0.1 T.
"""
import json
import os
import sys

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(__file__))
from digi_common import CHECK, OUT, compare, mean_ab, write_csv  # noqa: E402
import si_common as sc  # noqa: E402
import si_series as ss  # noqa: E402

XREF, PNO = 19, 5
TEMPS = ["0.4", "0.6", "0.8", "1.0", "1.4", "1.8"]
FS = 7.0                      # printed y range 0-7 muB/Gd3+
STATS_JSON = os.path.join(os.path.dirname(__file__), "_stats_figS9_S10_S12.json")
# legend marker centres in native px (rows of the legend box, read off the image)
LEG_X, LEG_Y0, LEG_DY = 584.0, 311.0, 30.6


def legend_palette(img, scale):
    pal = []
    for i in range(len(TEMPS)):
        x, y = LEG_X * scale, (LEG_Y0 + i * LEG_DY) * scale
        r = int(round(6 * scale))
        sub = img[int(y) - r: int(y) + r + 1, int(x) - r: int(x) + r + 1].reshape(-1, 3).astype(int)
        sel = (sub.max(1) < 235) | (sub.max(1) - sub.min(1) > 40)
        s = sub[sel]
        d = np.sqrt(((255 - s) ** 2).sum(1))
        pal.append(tuple(np.median(s[d >= np.percentile(d, 75)], 0)))
    return pal


def extract(img, scale, soft):
    ft = sc.frame_and_ticks(img)
    ax = ss.major_axis(ft["bottom"], 0.0, 1.0, "x B(T)")
    ay = ss.major_axis(ft["left"], 7.0, -1.0, "y M(muB/Gd3+)")
    H, W, _ = img.shape
    pal = legend_palette(img, scale)
    region = np.zeros((H, W), bool)
    m = int(round(2 * scale))
    region[ft["top"][1] + m: ft["bot"][0] - m, ft["left_line"][1] + m: ft["right_line"][0] - m] = True
    x0, x1 = int(ax.inv(5.7)), int(ax.inv(8.0)) + 1
    y0, y1 = int(ay.inv(3.4)), int(ay.inv(0.2))
    leg_mask = np.zeros_like(region); leg_mask[y0:y1, x0:x1] = True
    masks_leg, _, _, _ = ss.series_masks(img, pal, 35 if soft else 30, [0.55] * 6, leg_mask)
    D = float(np.median([ss.marker_diameter(masks_leg[i], LEG_X * scale, (LEG_Y0 + i * LEG_DY) * scale, 9 * scale)
                         for i in range(6)]))
    region &= ~leg_mask
    masks, wts, lab, alp = ss.series_masks(img, pal, 35 if soft else 30, [0.55] * 6, region)
    xl, xr = int(ft["left_line"][1]) + m, int(ax.inv(7.1))
    gap = int(round(0.7 * D))
    out = {}
    for k, T in enumerate(TEMPS):
        others = np.zeros_like(region)          # occluders = series drawn later (on top)
        for j in range(k + 1, 6):
            others |= masks[j]
        gx, gy = ss.guide(masks[k], xl, xr, monotone="dec")
        smp = ss.trace_series(masks[k], wts[k] if soft else None, others, gx, gy, 10 * scale, D, gap,
                              look=gap + int(round(2 * scale)))
        out[T] = np.array([(ax(x), ay(y), mo, h) for x, y, mo, h in smp])
    return out, dict(ax=ax, ay=ay, pal=pal, D=D, gap=gap, ft=ft)


def main():
    imgA, _ = sc.native_image(XREF)
    imgB, rectB = sc.rendered_image(PNO, XREF, 600)
    sB = imgB.shape[1] / imgA.shape[1]
    rA, cA = extract(imgA, 1.0, False)
    rB, cB = extract(imgB, sB, True)
    pal_txt = lambda p: "; ".join(f"{T} K=({int(c[0])},{int(c[1])},{int(c[2])})" for T, c in zip(TEMPS, p))
    common = [
        "Source: refs/Lin2026_Innovation_SI_CC-BY.pdf (Lin et al., The Innovation 7, 101254 (2026), Supplemental"
        " Information, CC BY 4.0), PDF page 6, Figure S9 (embedded bitmap 810x620 px, xref 19, lossless PNG).",
        "Adapted from [Lin 2026], CC BY 4.0. Machine digitisation of a raster figure.",
        "Caption as printed: 'Field-dependent magnetization for B_perp at low temperature.' Legend: 0.4, 0.6, 0.8, 1.0,"
        " 1.4, 1.8 K (open circles + line). Instrument not stated in the caption (main text: MPMS, with a 3He module below 1.8 K); field along c* (B_perp).",
        "Gaps: 1.55-1.95 T for 0.4 K (and single points near 0 T / 2.5-2.7 T for 0.8 and 1.0 K), where every chain crosses the plateau and the series is fully covered; no value is given there.",
        "Axis labels as printed: x 'B (T)'; y 'M (muB / Gd3+)'. Applied field, no demagnetisation correction.",
        "Pass A calibration (native px): " + cA["ax"].describe() + " | " + cA["ay"].describe(),
        "Pass B calibration (600 dpi render px): " + cB["ax"].describe() + " | " + cB["ay"].describe(),
        "Series colours (legend markers) pass A: " + pal_txt(cA["pal"]) + "; pass B: " + pal_txt(cB["pal"]) + ".",
        f"Marker outer diameter (legend): pass A {cA['D']:.1f} px = {cA['D'] * abs(cA['ay'].a):.3f} muB;"
        f" pass B {cB['D']:.1f} px.",
        "Drawing order = legend order: 1.8 K on top, 0.4 K at the bottom. Where chains overlap (0-1.6 T and 2.8-7 T) a"
        " lower-T series shows only its upper edge: its value is that edge minus half a marker diameter"
        " ('hidden_frac_A' > 0). The values are the marker-chain centre line (the lines joining markers), on a grid;"
        " individual marker fields are not resolved where the markers overlap (0.4-1.0 K, ~0.05 T spacing).",
        "Grid 0-7 T step 0.05 T; local quadratic/linear fit of band-centre samples (window +/- 0.1 T), after dropping"
        " samples > max(3 MAD, 0.04 muB) off a local linear fit (ring-chord / crossing outliers). Empty = no reliable value.",
    ]
    hw = 0.10                     # +/- 0.1 T (~7 native px, about one marker spacing of the sparse series)
    G = np.round(np.arange(0.0, 7.0001, 0.05), 4)
    stats, curves = [], {}
    for T in TEMPS:
        a, b = rA[T], rB[T]
        a = a[ss.clean_samples(a[:, 0], a[:, 1], hw, floor=0.04)]
        b = b[ss.clean_samples(b[:, 0], b[:, 1], hw, floor=0.04)]
        ya = sc.on_grid(a[:, 0], a[:, 1], G, hw) if len(a) else np.full(len(G), np.nan)
        yb = sc.on_grid(b[:, 0], b[:, 1], G, hw) if len(b) else np.full(len(G), np.nan)
        hid = sc.local_mean(a[:, 0], a[:, 3].astype(float), G, hw)
        ok = np.isfinite(ya) | np.isfinite(yb)
        name = f"FigS9_{T.replace('.', 'p')}K.csv"
        write_csv(os.path.join(OUT, name), common + [f"Curve: M(B_perp) at T = {T} K (legend colour)."],
                  ["B_T", "M_muB_per_Gd_passA", "M_muB_per_Gd_passB", "M_muB_per_Gd_mean", "hidden_frac_A"],
                  [G[ok], ya[ok], yb[ok], mean_ab(ya, yb)[ok], np.round(hid[ok], 2)])
        st = compare(ya, yb, FS, name)
        stats.append(st)
        curves[T] = (G, ya, yb)
    allst = json.load(open(STATS_JSON)) if os.path.exists(STATS_JSON) else {}
    allst["FigS9"] = dict(curves=stats, D_native=cA["D"], D_600=cB["D"], full_scale="7 muB/Gd")
    json.dump(allst, open(STATS_JSON, "w"), indent=1)
    # ---- overlay on the native image, x4: pass A = black polyline per series, pass B = magenta dots
    f = 4
    ov = Image.fromarray(imgA).resize((imgA.shape[1] * f, imgA.shape[0] * f), Image.NEAREST)
    dr = ImageDraw.Draw(ov)
    ax, ay = cA["ax"], cA["ay"]
    for T, (g, ya, yb) in curves.items():
        pts = [((ax.inv(t) + 0.5) * f, (ay.inv(v) + 0.5) * f) if np.isfinite(v) else None for t, v in zip(g, ya)]
        for p0, p1 in zip(pts[:-1], pts[1:]):
            if p0 is not None and p1 is not None:
                dr.line([p0, p1], fill=(0, 0, 0), width=1)
        for t, v in zip(g, yb):
            if np.isfinite(v):
                x, y = (ax.inv(t) + 0.5) * f, (ay.inv(v) + 0.5) * f
                dr.rectangle([x - 1, y - 1, x + 1, y + 1], fill=(255, 0, 255))
    ov.save(os.path.join(CHECK, "FigS9.png"))
    for nm, (b0, b1, m0, m1) in {"lowfield": (-0.1, 2.0, -0.1, 2.6), "step": (1.4, 3.3, 1.9, 5.2),
                                 "highfield": (3.0, 7.1, 5.0, 7.15)}.items():
        x0, x1 = int(ax.inv(b0) * f), int(ax.inv(b1) * f)
        y0, y1 = int(ay.inv(m1) * f), int(ay.inv(m0) * f)
        ov.crop((x0, y0, x1, y1)).save(os.path.join(CHECK, f"FigS9_zoom_{nm}.png"))
    for s in stats:
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in s.items()})
    print("D", cA["D"], cB["D"], "gap", cA["gap"], cB["gap"])
    print(cA["ax"].describe(), cA["ay"].describe(), sep="\n")
    print(cB["ax"].describe(), cB["ay"].describe(), sep="\n")
    print(cA["pal"], cB["pal"])
    return curves


if __name__ == "__main__":
    main()
