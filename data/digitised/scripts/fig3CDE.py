"""Fig. 3C, 3D, 3E of Lin et al. (VoR, PDF page 5): M(T) at B_perp = 0.01 T (3C, with ZFC/FC inset), 0.5 T (3D),
1.5 T (3E).

Pass A (vector): open ring markers (white interior path, then a 12-segment ring path); centre = ring bbox centre.
Series from the ring fill colour. Ticks are black filled rectangles (inset of 3C: thinner rectangles).
Pass B (raster, 600 dpi): independent tick calibration from dark runs; ring-template correlation on a soft colour
membership map per series; paired to pass-A markers within 3 px.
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
CYAN = (0.216, 0.737, 0.933)
CAPTION = ("Caption (3C-E): 'The light cyan lines are measured by the MPMS, and the dark blue lines are measured by the "
           "MPMS equipped with a 3He module.' NOTE: as plotted, the light-cyan series spans ~0.4-2 K and the dark series "
           "~1.8-10 K; only a 3He insert reaches 0.4 K, so the caption's colour-to-instrument assignment appears "
           "swapped. Series are labelled here by colour only.")

NOTES = {
    "Fig3E_1p5T_dark.csv": "170 of the 220 dark markers are piled up between 1.80 and 1.93 K (M 2.18-2.28 muB/Gd); "
                           "neighbouring markers nearly coincide, so pass B resolves only a few of them (pass A lists "
                           "all, in order of T).",
    "Fig3C_inset_ZFC.csv": "The inset ZFC series is the same data as the main-panel light-cyan series "
                           "(Fig3C_0p01T_ZFC_cyan.csv; max difference 0.00015 muB/Gd). Most inset ZFC markers are "
                           "covered by the FC markers drawn on top, hence the low pass-B coverage.",
    "Fig3C_0p01T_ZFC_dark.csv": "One more dark marker (T ~ 10.08 K) lies outside the right frame edge and is excluded.",
}

PANELS = {
    "3C": dict(clip=fitz.Rect(385, 45, 575, 195),
               x=dict(w=0.506, h=2.211, vals=[0, 2, 4, 6, 8, 10], line=172.58, span=(408, 554), maj=2.0),
               y=dict(w=2.212, h=0.506, vals=[0, 0.02, 0.04, 0.06, 0.08, 0.10], line=411.17, span=(56, 175), maj=2.0),
               frame=(410.92, 58.64, 551.77, 172.83),
               labels="x 'T (K)'; y 'M (muB / Gd3+)'. Annotations 'B_perp = 0.01 T', 'ZFC'.",
               series=[("Fig3C_0p01T_ZFC_cyan.csv", "main", [CYAN], 2.47, 2.02,
                        "B_perp = 0.01 T, ZFC, light-cyan circles (main panel)"),
                       ("Fig3C_0p01T_ZFC_dark.csv", "main", [(0.255, 0.267, 0.42)], 2.47, 2.02,
                        "B_perp = 0.01 T, ZFC, dark slate-blue circles (main panel)")],
               inset=dict(x=dict(w=0.253, h=1.282, vals=[0.0, 0.5, 1.0, 1.5, 2.0], line=140.58, span=(460.8, 549),
                                 maj=1.05),
                          y=dict(w=1.281, h=0.253, vals=[0.0, 0.05, 0.10], line=461.88, span=(64, 143), maj=1.05),
                          frame=(461.9, 65.9, 547.0, 140.6), legend=(510.0, 66.5, 546.5, 80.0),
                          labels="inset x 'T' (no unit printed; K), inset y 'M' (no unit printed; same muB/Gd3+ "
                                 "scale as main). Inset annotations 'T_N1 = 0.52 K', 'T_N2 = 0.88 K', "
                                 "'T_N3 = 1.77 K' (orange arrows). Inset legend: light cyan 'ZFC', blue 'FC'.",
                          series=[("Fig3C_inset_ZFC.csv", [CYAN], 1.99, 1.64,
                                   "B_perp = 0.01 T, ZFC (inset, light-cyan circles, legend 'ZFC')"),
                                  ("Fig3C_inset_FC.csv", [(0.0, 0.082, 0.706), (0.941, 0.0, 0.51)], 1.99, 1.64,
                                   "B_perp = 0.01 T, FC (inset, blue circles, legend 'FC'; the T = 2.0 K end marker "
                                   "is drawn magenta in the PDF and is kept)")])),
    "3D": dict(clip=fitz.Rect(25, 195, 205, 335),
               x=dict(w=0.506, h=2.212, vals=[0, 2, 4, 6, 8], line=318.81, span=(53, 198), maj=2.0),
               y=dict(w=2.212, h=0.506, vals=[0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6], line=55.29, span=(203, 321),
                      maj=2.0),
               frame=(55.04, 204.87, 195.89, 319.06),
               labels="x 'T (K)'; y 'M (muB / Gd3+)' (y axis starts at 0.3). Annotation 'B_perp = 0.5 T'.",
               series=[("Fig3D_0p5T_cyan.csv", "main", [CYAN], 2.47, 2.15, "B_perp = 0.5 T, light-cyan circles"),
                       ("Fig3D_0p5T_dark.csv", "main", [(0.09, 0.11, 0.38)], 2.47, 2.02,
                        "B_perp = 0.5 T, dark navy circles")]),
    "3E": dict(clip=fitz.Rect(205, 195, 385, 335),
               x=dict(w=0.506, h=2.204, vals=[0, 2, 4, 6, 8], line=318.42, span=(236, 379), maj=2.0),
               y=dict(w=2.177, h=0.506, vals=[1.5, 1.8, 2.1, 2.4], line=238.3, span=(203, 321), maj=2.0),
               frame=(238.05, 204.88, 376.73, 318.67),
               labels="x 'T (K)'; y 'M (muB / Gd3+)'. Annotations 'II : 1/3 M_sat', 'B_perp = 1.5 T'.",
               series=[("Fig3E_1p5T_cyan.csv", "main", [CYAN], 2.43, 2.12, "B_perp = 1.5 T, light-cyan circles"),
                       ("Fig3E_1p5T_dark.csv", "main", [(0.09, 0.11, 0.38), (0.251, 0.251, 0.251)], 2.43, 2.12,
                        "B_perp = 1.5 T, dark navy circles (the high-T end marker at T = 7.85 K is drawn grey in "
                        "the PDF and is kept; a second grey marker below the frame at M < 1.5 is excluded)")]),
}


def ticks_a(ins, spec, axis):
    br = black_rects(ins)
    if axis == "x":
        c = sorted([centre(r)[0] for i, r in br if abs(r.width - spec["w"]) < 0.02 and abs(r.height - spec["h"]) < 0.02])
    else:
        c = sorted([centre(r)[1] for i, r in br if abs(r.width - spec["w"]) < 0.02 and abs(r.height - spec["h"]) < 0.02
                    and abs(centre(r)[0] - spec["line"]) < 3], reverse=True)
    return c


def ring_markers(ins, cols, size, frame):
    cc = [rnd(c) for c in cols]
    out = []
    for i, g in ins:
        if len(g["items"]) != 12 or rnd(g["fill"]) not in cc or abs(g["rect"].width - size) > 0.2:
            continue
        x, y = centre(g["rect"])
        if frame[0] - 0.3 < x < frame[2] + 0.3 and frame[1] - 0.3 < y < frame[3] + 0.3:
            out.append((i, x, y))
    return out


def run_panel(key, P, stats, all_rows):
    clip = P["clip"]
    ins = drawings_in(PNO, clip)
    img, s = render(PNO, clip, 600)
    o = (clip.x0, clip.y0)
    ov = Image.fromarray(img).convert("RGB")
    dr = ImageDraw.Draw(ov)
    blocks = [("main", P, P["series"])]
    if "inset" in P:
        blocks.append(("inset", P["inset"], P["inset"]["series"]))
    for where, Q, series in blocks:
        xa = ticks_a(ins, Q["x"], "x"); ya = ticks_a(ins, Q["y"], "y")
        assert len(xa) == len(Q["x"]["vals"]) and len(ya) == len(Q["y"]["vals"]), (key, where, xa, ya)
        axA = Axis(xa, Q["x"]["vals"], f"{where} x T [pt]")
        ayA = Axis(ya, sorted(Q["y"]["vals"]), f"{where} y M [pt]")
        thin = where == "inset"
        xb, _, _ = raster_ticks(img, s, Q["x"]["line"], "below", Q["x"]["span"], Q["x"]["maj"] * 0.75,
                                min_len_pt=0.15 if thin else 0.3, clip_origin=o, line_tol_pt=0.4 if thin else 0.6)
        yb, _, _ = raster_ticks(img, s, Q["y"]["line"], "left", Q["y"]["span"], Q["y"]["maj"] * 0.75,
                                min_len_pt=0.15 if thin else 0.3, clip_origin=o, line_tol_pt=0.4 if thin else 0.6)
        yb = sorted(yb, reverse=True)
        assert len(xb) == len(Q["x"]["vals"]) and len(yb) == len(Q["y"]["vals"]), (key, where, xb, yb)
        axB = Axis(xb, Q["x"]["vals"], f"{where} x T [px@600dpi]")
        ayB = Axis(yb, sorted(Q["y"]["vals"]), f"{where} y M [px@600dpi]")
        fs = float(ayA(Q["frame"][1]) - ayA(Q["frame"][3]))
        for ser in series:
            if where == "main":
                fname, _, cols, size, white, label = ser
            else:
                fname, cols, size, white, label = ser
            m = ring_markers(ins, cols, size, Q["frame"])
            if where == "inset":
                L = Q["legend"]
                m = [q for q in m if not (L[0] < q[1] < L[2] and L[1] < q[2] < L[3])]
            elif "inset" in P:
                F = P["inset"]["frame"]
                m = [q for q in m if not (F[0] - 1 < q[1] < F[2] + 1 and F[1] - 1 < q[2] < F[3] + 1)]
            arr = np.array([(x, y) for i, x, y in m])
            TA, MA = axA(arr[:, 0]), ayA(arr[:, 1])
            od = np.argsort(TA, kind="stable"); TA, MA = TA[od], MA[od]
            w = membership(img, np.array(cols[0]) * 255, 45)
            t = ring_template(0.5 * white * s - 0.6, 0.5 * size * s + 0.6)
            inner = ring_template(0.0, 0.35 * white * s)
            pk, _ = template_peaks(w, t, 0.35, 3, inner_penalty=inner)
            pk = np.array(pk) if pk else np.zeros((0, 3))
            idx = pair(axB.inv(TA), ayB.inv(MA), pk[:, 0], pk[:, 1], 3.0)
            TB = np.where(idx >= 0, axB(pk[idx, 0]) if len(pk) else np.nan, np.nan)
            MB = np.where(idx >= 0, ayB(pk[idx, 1]) if len(pk) else np.nan, np.nan)
            hdr = [
                "Source: refs/Lin2026_Innovation_VoR_CC-BY.pdf (Lin et al., The Innovation 7, 101254 (2026), CC BY 4.0),",
                f"  PDF page 5 (printed p. 4), Figure {key}{' (inset)' if where == 'inset' else ''}. Adapted from "
                "[Lin 2026], CC BY 4.0. Machine digitisation.",
                "Axis labels as printed: " + (P["labels"] if where == "main" else Q["labels"]),
                "Curve: " + label + ". Ring fill colour(s) in the PDF: " + "; ".join(str(c) for c in cols) + ".",
                CAPTION,
                "Pass A = vector ring-marker centres (bbox centre of the ring path) from page.get_drawings().",
                "Pass B = 600-dpi raster; ring template correlation on a soft colour-membership map (tolerance 45/255); "
                "paired to the nearest pass-A marker within 3 px. Empty pass-B cell = marker hidden or unresolved "
                "(dense marker piles, overlap with the other series).",
                "Pass A calibration (PDF pt): " + axA.describe("pt") + " | " + ayA.describe("pt"),
                "Pass B calibration (600 dpi px): " + axB.describe() + " | " + ayB.describe(),
                "T_K is the pass-A temperature, T_K_passB the matched pass-B marker temperature. One row per marker.",
            ] + ([NOTES[fname]] if fname in NOTES else [])
            write_csv(os.path.join(OUT, fname), hdr,
                      ["T_K", "T_K_passB", "M_muB_per_Gd_passA", "M_muB_per_Gd_passB", "M_muB_per_Gd_mean"],
                      [TA, TB, MA, MB, mean_ab(MA, MB)])
            st = compare(MA, MB, fs, fname)
            st["full_scale"] = fs
            st["max_dT_K"] = float(np.nanmax(np.abs(TA - TB))) if np.isfinite(TB).any() else None
            st["n_passB_peaks"] = int(len(pk))
            stats.append(st)
            all_rows.append((fname, len(TA), st))
            for x, y in zip(axB.inv(TA), ayB.inv(MA)):
                dr.line([(x - 5, y), (x + 5, y)], fill=(255, 0, 255), width=1)
                dr.line([(x, y - 5), (x, y + 5)], fill=(255, 0, 255), width=1)
            for x, y in zip(axB.inv(TB[np.isfinite(TB)]), ayB.inv(MB[np.isfinite(MB)])):
                dr.ellipse([x - 2, y - 2, x + 2, y + 2], fill=(0, 200, 0))
            print(fname, len(TA), st["n_both"], st["max_pct_FS"], st["rms_pct_FS"], st["max_dT_K"], "FS", fs,
                  "T", TA.min(), TA.max())
        print(axA.describe("pt")); print(ayA.describe("pt")); print(axB.describe()); print(ayB.describe())
    ov.save(os.path.join(CHECK, f"Fig{key}.png"))
    return ov


def main():
    stats, rows = [], []
    for key, P in PANELS.items():
        ov = run_panel(key, P, stats, rows)
        if key == "3E":     # zoom on the marker pile near 1.8-1.9 K (pixel box from the pass-B calibration)
            x0, x1 = int(277.5 + 144 * 0.2), int(277.5 + 144 * 3.0)
            y0, y1 = int(398.5 - 0.20 * 1046.7), int(398.5 + 0.06 * 1046.7)
            ov.crop((x0, y0, x1, y1)).resize(((x1 - x0) * 2, (y1 - y0) * 2), Image.NEAREST).save(
                os.path.join(CHECK, "Fig3E_zoom_lowT.png"))
    save_stats("Fig3CDE", dict(curves=stats, full_scale="y frame span of each panel (see full_scale per curve)"))


if __name__ == "__main__":
    main()
