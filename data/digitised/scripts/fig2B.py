"""Fig. 2B of Lin et al. (VoR, PDF page 4): Cp(T) at strong B_perp = 1.5, 2, 2.5, 3, 5, 9 T.

Same method as fig2A.py. Pass A: vector ring markers (outer r 0.96 pt), centre = bbox centre; series from the fill
colour, checked against the legend symbols (drawn top to bottom 1.5, 2, 2.5, 3, 5, 9 T). Ticks are black 3-segment
polygons. Pass B: 600-dpi raster, independent tick calibration, ring-template correlation per series colour, paired
to pass-A markers within 3 px.
"""
import os
import sys

import fitz
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(__file__))
from digi_common import CHECK, OUT, Axis, compare, mean_ab, save_stats, write_csv  # noqa: E402
from vor_common import (black_polys, centre, drawings_in, markers, membership, pair, raster_ticks, render,
                        ring_template, template_peaks)  # noqa: E402

PNO = 3
CLIP = fitz.Rect(170, 45, 310, 170)
SERIES = [("1p5T", (0.659, 0.827, 1.0)), ("2T", (0.18, 0.655, 0.878)), ("2p5T", (0.012, 0.431, 0.722)),
          ("3T", (0.4, 0.839, 0.89)), ("5T", (0.031, 0.667, 0.678)), ("9T", (0.063, 0.435, 0.529))]
LEGEND = (266.0, 64.0, 282.0, 101.0)
FS = 33.2       # y frame span (0 .. 33.2 J mol^-1 K^-1)


def pass_a():
    ins = drawings_in(PNO, CLIP)
    bp = black_polys(ins, 3)
    xt = sorted([centre(r)[0] for i, r in bp if abs(r.height - 1.775) < 0.01 and r.width < 0.6])
    yt = sorted([centre(r)[1] for i, r in bp if abs(r.width - 1.689) < 0.01 and r.height < 0.6], reverse=True)
    assert len(xt) == 6 and len(yt) == 4, (xt, yt)
    ax = Axis(xt, [0, 1, 2, 3, 4, 5], "x T(K) [pt]")
    ay = Axis(yt, [0, 10, 20, 30], "y Cp [pt]")
    leg = lambda x, y: LEGEND[0] < x < LEGEND[2] and LEGEND[1] < y < LEGEND[3]
    res = {n: np.array([(cx, cy) for i, cx, cy, w, h in markers(ins, c, size=1.92, tol=0.02, exclude=leg)])
           for n, c in SERIES}
    return res, dict(ax=ax, ay=ay)


def pass_b():
    img, s = render(PNO, CLIP, 600)
    o = (CLIP.x0, CLIP.y0)
    xm, _, _ = raster_ticks(img, s, 146.19, "below", (188, 300), 1.5, clip_origin=o)
    ym, _, _ = raster_ticks(img, s, 190.88, "left", (53, 149), 1.4, clip_origin=o)
    ym = sorted(ym, reverse=True)
    assert len(xm) == 6 and len(ym) == 4, (xm, ym)
    ax = Axis(xm, [0, 1, 2, 3, 4, 5], "x T(K) [px@600dpi]")
    ay = Axis(ym, [0, 10, 20, 30], "y Cp [px@600dpi]")
    lx0, ly0, lx1, ly1 = [(v - (o[0] if j % 2 == 0 else o[1])) * s for j, v in enumerate(LEGEND)]
    pk = {}
    t = ring_template(0.52 * s, 0.98 * s)
    inner = ring_template(0.0, 0.35 * s)
    for n, c in SERIES:
        w = membership(img, np.array(c) * 255, 30)
        p, _ = template_peaks(w, t, 0.40, 3, inner_penalty=inner)
        pk[n] = np.array([q for q in p if not (lx0 < q[0] < lx1 and ly0 < q[1] < ly1)]) if p else np.zeros((0, 3))
        if len(pk[n]) == 0:
            pk[n] = np.zeros((0, 3))
    return pk, dict(ax=ax, ay=ay), img, s


def main():
    A, cA = pass_a()
    B, cB, img, s = pass_b()
    ov = Image.fromarray(img).convert("RGB")
    dr = ImageDraw.Draw(ov)
    stats = []
    for n, c in SERIES:
        arr = A[n]
        TA, CA = cA["ax"](arr[:, 0]), cA["ay"](arr[:, 1])
        o = np.argsort(TA, kind="stable"); TA, CA = TA[o], CA[o]
        pb = B[n]
        idx = pair(cB["ax"].inv(TA), cB["ay"].inv(CA), pb[:, 0], pb[:, 1], 3.0)
        TB = np.where(idx >= 0, cB["ax"](pb[idx, 0]) if len(pb) else np.nan, np.nan)
        CB = np.where(idx >= 0, cB["ay"](pb[idx, 1]) if len(pb) else np.nan, np.nan)
        fname = f"Fig2B_{n}.csv"
        hdr = [
            "Source: refs/Lin2026_Innovation_VoR_CC-BY.pdf (Lin et al., The Innovation 7, 101254 (2026), CC BY 4.0),",
            "  PDF page 4 (printed p. 3), Figure 2B. Adapted from [Lin 2026], CC BY 4.0. Machine digitisation.",
            "Axis labels as printed: x 'T (K)', y 'C_p (J mol^-1 K^-1 Gd)' [sic; per mole of Gd]. Legend title "
            "'Strong B_perp'. Annotation 'T_N3 (B: 1.5 -> 3 T)' with an orange dashed arrow (not digitised).",
            f"Curve: B_perp = {n.replace('p', '.').replace('T', ' T')}; series from the vector fill colour "
            f"RGB {c}, matched to the legend symbol of the same colour (legend order 1.5, 2, 2.5, 3, 5, 9 T).",
            "y quantity is C_p itself (not C_p/T).",
            "Pass A = vector ring-marker centres (bbox centre) from page.get_drawings().",
            "Pass B = 600-dpi raster; ring template correlation on a soft colour-membership map (tolerance 30/255); "
            "paired to the nearest pass-A marker within 3 px. Empty pass-B cell = marker hidden or unresolved.",
            "Pass A calibration (PDF pt): " + cA["ax"].describe("pt") + " | " + cA["ay"].describe("pt"),
            "Pass B calibration (600 dpi px): " + cB["ax"].describe() + " | " + cB["ay"].describe(),
            "T_K is the pass-A temperature, T_K_passB the matched pass-B marker temperature. One row per plotted marker.",
            "Markers centred at T > 5.0 K sit on the right frame edge and are only partly printed (clipped); their "
            "pass-A centre comes from the complete vector path, pass B is usually empty there.",
        ]
        if n == "1p5T":
            hdr.append("The 1.5 T series is the same data as the 1.5 T series of Fig. 2A (same marker count and "
                       "positions to within the digitisation error).")
        write_csv(os.path.join(OUT, fname), hdr, ["T_K", "T_K_passB", "Cp_passA", "Cp_passB", "Cp_mean"],
                  [TA, TB, CA, CB, mean_ab(CA, CB)])
        st = compare(CA, CB, FS, fname)
        st["max_dT_K"] = float(np.nanmax(np.abs(TA - TB))) if np.isfinite(TB).any() else None
        st["n_passB_peaks"] = int(len(pb))
        stats.append(st)
        for x, y in zip(cB["ax"].inv(TA), cB["ay"].inv(CA)):
            dr.line([(x - 5, y), (x + 5, y)], fill=(255, 0, 255), width=1)
            dr.line([(x, y - 5), (x, y + 5)], fill=(255, 0, 255), width=1)
        for x, y in zip(cB["ax"].inv(TB[np.isfinite(TB)]), cB["ay"].inv(CB[np.isfinite(CB)])):
            dr.ellipse([x - 2, y - 2, x + 2, y + 2], fill=(0, 200, 0))
        i = int(np.argmax(CA))
        print(fname, len(TA), st["n_both"], st["max_pct_FS"], st["rms_pct_FS"], st["max_dT_K"], "peak", TA[i], CA[i])
    ov.save(os.path.join(CHECK, "Fig2B.png"))
    x0, x1 = int(cB["ax"].inv(0.0)), int(cB["ax"].inv(2.3))
    y0, y1 = int(cB["ay"].inv(14)), int(cB["ay"].inv(-0.5))
    ov.crop((x0, y0, x1, y1)).resize(((x1 - x0) * 2, (y1 - y0) * 2), Image.NEAREST).save(
        os.path.join(CHECK, "Fig2B_zoom_lowT.png"))
    save_stats("Fig2B", dict(curves=stats, full_scale="33.2 J mol^-1 K^-1 (y frame span)"))
    print(cA["ax"].describe("pt")); print(cA["ay"].describe("pt")); print(cB["ax"].describe()); print(cB["ay"].describe())


if __name__ == "__main__":
    main()
