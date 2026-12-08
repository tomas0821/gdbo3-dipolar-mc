"""Fig. 3F of Lin et al. (VoR, PDF page 5): M(B_perp) at 0.4 K (left axis) and dM/dB (right axis).

Pass A (vector): open ring markers (white interior drawn first, then a 12-segment ring path, outer r = 1.234 pt,
inner r = 1.01 pt); centre = bbox centre of the ring path. Series from the fill colour: M blue (0,0.098,0.851),
dM/dB slate (0.255,0.267,0.42) - the colour of the printed 'dM/dB vs B' label. The first marker of each series is
drawn in a slightly different colour (M: 0,0.082,0.706; dM/dB: grey 0.502) and is kept (it is the first point of
the chain in drawing order and lies on the curve). Ticks are black filled rectangles (left, right and bottom axes).
Pass B (raster, 600 dpi): independent tick calibration (left, right, bottom); ring template correlation on a soft
membership map of each series colour; paired with pass-A markers within 3 px.
"""
import os
import sys

import fitz
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(__file__))
from digi_common import CHECK, OUT, Axis, compare, mean_ab, save_stats, write_csv  # noqa: E402
from vor_common import (black_rects, centre, drawings_in, membership, pair, raster_ticks, render, ring_template,
                        rnd, template_peaks)  # noqa: E402

PNO = 4
CLIP = fitz.Rect(385, 195, 575, 335)
SER = {"M": [(0.0, 0.098, 0.851), (0.0, 0.082, 0.706)], "dMdB": [(0.255, 0.267, 0.42), (0.502, 0.502, 0.502)]}
XT = [0, 2, 4, 6, 8]
YL = [0, 1, 2, 3, 4, 5, 6, 7]
YR = [0, 3, 6, 9]


def pass_a():
    ins = drawings_in(PNO, CLIP)
    br = black_rects(ins)
    xt = sorted([centre(r)[0] for i, r in br if abs(r.width - 0.506) < 0.01 and abs(r.height - 2.208) < 0.01])
    yl = sorted([centre(r)[1] for i, r in br if abs(r.width - 2.212) < 0.01 and abs(r.height - 0.506) < 0.01
                 and r.x1 < 412], reverse=True)
    yr = sorted([centre(r)[1] for i, r in br if abs(r.width - 2.212) < 0.01 and abs(r.height - 0.507) < 0.01
                 and r.x0 > 550], reverse=True)
    assert len(xt) == 5 and len(yl) == 8 and len(yr) == 4, (xt, yl, yr)
    ax = Axis(xt, XT, "x B(T) [pt]")
    ayl = Axis(yl, YL, "left y M(muB/Gd3+) [pt]")
    ayr = Axis(yr, YR, "right y dM/dB(muB/T) [pt]")
    res = {}
    for k, cols in SER.items():
        cc = [rnd(c) for c in cols]
        m = [(i, *centre(g["rect"])) for i, g in ins if len(g["items"]) == 12 and rnd(g["fill"]) in cc
             and abs(g["rect"].width - 2.469) < 0.02]
        res[k] = np.array([(cx, cy) for i, cx, cy in m])
    # dashed reference lines (black rect dashes, 0.417 pt high): M_sat line and 1/3 M_sat line
    dash = [r for i, r in br if abs(r.height - 0.417) < 0.01]
    ys = sorted(set(round(centre(r)[1], 2) for r in dash))
    return res, dict(ax=ax, ayl=ayl, ayr=ayr, dash_y=ys, dash=dash)


def pass_b():
    img, s = render(PNO, CLIP, 600)
    o = (CLIP.x0, CLIP.y0)
    xm, _, _ = raster_ticks(img, s, 318.49, "below", (409, 554), 1.7, clip_origin=o)
    ylm, _, _ = raster_ticks(img, s, 411.18, "left", (203, 320), 1.7, clip_origin=o)
    yrm, _, _ = raster_ticks(img, s, 551.49, "right", (203, 320), 1.7, clip_origin=o)
    ylm, yrm = sorted(ylm, reverse=True), sorted(yrm, reverse=True)
    assert len(xm) == 5 and len(ylm) == 8 and len(yrm) == 4, (xm, ylm, yrm)
    ax = Axis(xm, XT, "x B(T) [px@600dpi]")
    ayl = Axis(ylm, YL, "left y M [px@600dpi]")
    ayr = Axis(yrm, YR, "right y dM/dB [px@600dpi]")
    pk = {}
    t = ring_template(0.95 * s, 1.30 * s)
    inner = ring_template(0.0, 0.75 * s)
    for k, cols in SER.items():
        w = membership(img, np.array(cols[0]) * 255, 60)
        peaks, _ = template_peaks(w, t, 0.30, 3, inner_penalty=inner)
        pk[k] = np.array(peaks) if peaks else np.zeros((0, 3))
    return pk, dict(ax=ax, ayl=ayl, ayr=ayr), img, s


def main():
    A, cA = pass_a()
    B, cB, img, s = pass_b()
    ov = Image.fromarray(img).convert("RGB")
    dr = ImageDraw.Draw(ov)
    stats = []
    msat_y, third_y = max(cA["dash_y"]) if False else None, None
    dash_vals = [float(cA["ayl"](y)) for y in cA["dash_y"]]
    for k in ("M", "dMdB"):
        ayA, ayB = (cA["ayl"], cB["ayl"]) if k == "M" else (cA["ayr"], cB["ayr"])
        arr = A[k]
        BA, YA = cA["ax"](arr[:, 0]), ayA(arr[:, 1])
        o = np.argsort(BA, kind="stable"); BA, YA = BA[o], YA[o]
        pb = B[k]
        idx = pair(cB["ax"].inv(BA), ayB.inv(YA), pb[:, 0], pb[:, 1], 3.0)
        BB = np.where(idx >= 0, cB["ax"](pb[idx, 0]), np.nan)
        YB = np.where(idx >= 0, ayB(pb[idx, 1]), np.nan)
        if k == "M":
            fname, cols = "Fig3F_M_0p4K.csv", ["B_T", "B_T_passB", "M_muB_per_Gd_passA", "M_muB_per_Gd_passB",
                                               "M_muB_per_Gd_mean"]
            fs = 7.0 * (318.489 - 204.868) / (318.489 - 208.256)    # left-axis frame span (0 .. 7.22)
            curve = ("Curve: M vs B (blue open circles), LEFT axis 'M (muB / Gd3+)'. T = 0.4 K (caption: "
                     "'Magnetization curve and its partial derivative measured at 0.4 K'). B along c* (B_perp).")
        else:
            fname, cols = "Fig3F_dMdB_0p4K.csv", ["B_T", "B_T_passB", "dMdB_muB_per_T_passA", "dMdB_muB_per_T_passB",
                                                  "dMdB_muB_per_T_mean"]
            fs = 9.0
            curve = ("Curve: dM/dB vs B (dark slate open circles; same colour as the printed label 'dM/dB vs B'), "
                     "RIGHT axis 'dM/dB (muB T^-1)'. Calibrated from the right-axis ticks 0,3,6,9.")
        hdr = [
            "Source: refs/Lin2026_Innovation_VoR_CC-BY.pdf (Lin et al., The Innovation 7, 101254 (2026), CC BY 4.0),",
            "  PDF page 5 (printed p. 4), Figure 3F. Adapted from [Lin 2026], CC BY 4.0. Machine digitisation.",
            "Axis labels as printed: x 'B (T)'; left y 'M (muB / Gd3+)'; right y 'dM/dB (muB T^-1)' (partial-derivative "
            "symbols). Annotations: 'B_perp', 'M vs B', 'M_sat', '1/3 M_sat', 'dM/dB vs B'.",
            curve,
            "Printed dashed reference lines (left-axis values, pass A): " + ", ".join(f"{v:.3f}" for v in dash_vals)
            + " muB/Gd (upper = 'M_sat' line, lower = '1/3 M_sat' line).",
            "Pass A = vector ring-marker centres (bbox of the 12-segment ring path) from page.get_drawings().",
            "Pass B = 600-dpi raster; thin-ring template correlation on a soft colour-membership map; paired to the "
            "nearest pass-A marker within 3 px (0.36 pt). Empty pass-B cell = marker hidden or unresolved.",
            "Pass A calibration (PDF pt): " + cA["ax"].describe("pt") + " | " + ayA.describe("pt"),
            "Pass B calibration (600 dpi px): " + cB["ax"].describe() + " | " + ayB.describe(),
            "The first (lowest-B) marker of each series is drawn in a slightly different colour in the PDF; it is kept.",
            "Field is the applied field (no demagnetisation correction); MPMS with 3He insert (caption of 3C-E).",
        ]
        write_csv(os.path.join(OUT, fname), hdr, cols, [BA, BB, YA, YB, mean_ab(YA, YB)])
        st = compare(YA, YB, fs, fname)
        st["max_dB_T"] = float(np.nanmax(np.abs(BA - BB))) if np.isfinite(BB).any() else None
        st["n_passB_peaks"] = int(len(pb))
        stats.append(st)
        for x, y in zip(cB["ax"].inv(BA), ayB.inv(YA)):
            dr.line([(x - 5, y), (x + 5, y)], fill=(255, 0, 255), width=1)
            dr.line([(x, y - 5), (x, y + 5)], fill=(255, 0, 255), width=1)
        for x, y in zip(cB["ax"].inv(BB[np.isfinite(BB)]), ayB.inv(YB[np.isfinite(YB)])):
            dr.ellipse([x - 2, y - 2, x + 2, y + 2], fill=(0, 200, 0))
        print(fname, len(BA), st["n_both"], st["max_pct_FS"], st["rms_pct_FS"], st["max_dB_T"], "peaksB", len(pb))
    ov.save(os.path.join(CHECK, "Fig3F.png"))
    x0, x1 = int(cB["ax"].inv(-0.1)), int(cB["ax"].inv(3.4))
    y0, y1 = int(cB["ayl"].inv(5.2)), int(cB["ayl"].inv(-0.1))
    ov.crop((x0, y0, x1, y1)).resize(((x1 - x0) * 2, (y1 - y0) * 2), Image.NEAREST).save(
        os.path.join(CHECK, "Fig3F_zoom_plateau.png"))
    save_stats("Fig3F", dict(curves=stats, full_scale="M: left frame span 7.22 muB/Gd; dM/dB: 9 muB/T",
                             dashed_lines_M=dash_vals))
    for kk in ("ax", "ayl", "ayr"):
        print(cA[kk].describe("pt")); print(cB[kk].describe())
    print("dashed lines (M units):", dash_vals)


if __name__ == "__main__":
    main()
