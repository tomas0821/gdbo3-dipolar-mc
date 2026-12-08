"""Fig. 2A of Lin et al. (VoR, PDF page 4): Cp(T) at weak B_perp = 0, 0.5, 1, 1.5 T and LuBO3; inset Cp(T) at B = 0 T.

Pass A (vector): ring markers are single filled paths (outer + inner circle); centre = bbox centre. Series from the
fill colour, checked against the legend (legend symbols are drawn last, top to bottom 0, 0.5, 1, 1.5 T, LuBO3).
Main-panel ticks are black filled rectangles, inset ticks black 3-segment polygons.
Pass B (raster, 600 dpi): independent tick calibration from dark runs; marker centres from a ring (squares for LuBO3)
template correlation on a soft membership map of each series colour; paired to pass-A markers within 3 px.
"""
import os
import sys

import fitz
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(__file__))
from digi_common import CHECK, OUT, Axis, compare, mean_ab, save_stats, write_csv  # noqa: E402
from vor_common import (black_polys, black_rects, centre, drawings_in, markers, membership, pair, raster_ticks,
                        render, ring_template, square_template, template_peaks)  # noqa: E402

PNO = 3
CLIP = fitz.Rect(25, 45, 175, 170)
SERIES = [("0T", (0.259, 0.302, 0.584)), ("0p5T", (0.161, 0.416, 0.741)), ("1T", (0.565, 0.722, 0.945)),
          ("1p5T", (0.659, 0.827, 1.0)), ("LuBO3", (0.251, 0.251, 0.251))]
LABEL = {"0T": "B_perp = 0 T", "0p5T": "B_perp = 0.5 T", "1T": "B_perp = 1 T", "1p5T": "B_perp = 1.5 T",
         "LuBO3": "LuBO3 (non-magnetic reference)"}
INSET = (108.25, 57.45, 161.8, 111.45)     # inset frame interior (pt), used to split main/inset markers
LEGEND = (56.0, 58.0, 72.0, 96.0)          # legend symbols (pt)
FS_MAIN, FS_INSET = 35.0, 17.0


def inside_rect(R):
    return lambda x, y: R[0] < x < R[2] and R[1] < y < R[3]


def pass_a():
    ins = drawings_in(PNO, CLIP)
    br = black_rects(ins)
    xt = sorted([centre(r)[0] for i, r in br if abs(r.width - 0.507) < 0.01 and abs(r.height - 1.776) < 0.01])
    yt = sorted([centre(r)[1] for i, r in br if abs(r.height - 0.507) < 0.01 and abs(r.width - 1.776) < 0.01],
                reverse=True)
    assert len(xt) == 6 and len(yt) == 4, (xt, yt)
    ax = Axis(xt, [0, 1, 2, 3, 4, 5], "main x T(K) [pt]")
    ay = Axis(yt, [0, 10, 20, 30], "main y Cp [pt]")
    bp = black_polys(ins, 3)
    ixt = sorted([centre(r)[0] for i, r in bp if abs(r.height - 0.873) < 0.01 and r.width < 0.3])
    iyt = sorted([centre(r)[1] for i, r in bp if abs(r.width - 0.875) < 0.01 and r.height < 0.3], reverse=True)
    assert len(ixt) == 6 and len(iyt) == 4, (ixt, iyt)
    iax = Axis(ixt, [0, 0.5, 1.0, 1.5, 2.0, 2.5], "inset x T [pt]")
    iay = Axis(iyt, [0, 5, 10, 15], "inset y Cp [pt]")
    res = {}
    inset = inside_rect(INSET)
    legend = inside_rect(LEGEND)
    for name, col in SERIES:
        nit = (15, 8) if name == "LuBO3" else (12,)
        m = markers(ins, col, nitems=nit, exclude=lambda x, y: inset(x, y) or legend(x, y))
        res[("main", name)] = np.array([(cx, cy, w) for i, cx, cy, w, h in m])
        if name == "0T":
            mi = markers(ins, col, nitems=nit, region=inset)
            res[("inset", name)] = np.array([(cx, cy, w) for i, cx, cy, w, h in mi])
    return res, dict(ax=ax, ay=ay, iax=iax, iay=iay)


def pass_b():
    img, s = render(PNO, CLIP, 600)
    o = (CLIP.x0, CLIP.y0)
    xm, _, _ = raster_ticks(img, s, 146.2, "below", (50, 168), 1.5, clip_origin=o)
    ym, _, _ = raster_ticks(img, s, 52.8, "left", (52, 149), 1.5, clip_origin=o)
    ixm, _, _ = raster_ticks(img, s, 111.43, "below", (106.5, 163.5), 0.75, min_len_pt=0.15, clip_origin=o,
                             line_tol_pt=0.4)
    iym, _, _ = raster_ticks(img, s, 108.26, "left", (56, 113), 0.75, min_len_pt=0.15, clip_origin=o,
                             line_tol_pt=0.4)
    ym = sorted(ym, reverse=True)
    iym = sorted(iym, reverse=True)
    assert len(xm) == 6 and len(ym) == 4 and len(ixm) == 6 and len(iym) == 4, (xm, ym, ixm, iym)
    ax = Axis(xm, [0, 1, 2, 3, 4, 5], "main x T(K) [px@600dpi]")
    ay = Axis(ym, [0, 10, 20, 30], "main y Cp [px@600dpi]")
    iax = Axis(ixm, [0, 0.5, 1.0, 1.5, 2.0, 2.5], "inset x T [px@600dpi]")
    iay = Axis(iym, [0, 5, 10, 15], "inset y Cp [px@600dpi]")
    pk = {}
    to_px = lambda X, Y: ((X - o[0]) * s, (Y - o[1]) * s)
    ix0, iy0 = to_px(INSET[0], INSET[1]); ix1, iy1 = to_px(INSET[2], INSET[3])
    lx0, ly0 = to_px(LEGEND[0], LEGEND[1]); lx1, ly1 = to_px(LEGEND[2], LEGEND[3])
    for name, col in SERIES:
        c255 = np.array(col) * 255
        tol = 26 if name in ("1T", "1p5T") else 40
        w = membership(img, c255, tol)
        if name == "LuBO3":
            t = square_template(0.62 * s, 1.0 * s)
            peaks, _ = template_peaks(w, t, 0.45, 3)
        else:
            t = ring_template(0.566 * s, 1.003 * s)
            peaks, _ = template_peaks(w, t, 0.40, 3)
        main = [(x, y, sc) for x, y, sc in peaks if not (ix0 < x < ix1 and iy0 < y < iy1)
                and not (lx0 < x < lx1 and ly0 < y < ly1)]
        pk[("main", name)] = np.array(main) if main else np.zeros((0, 3))
        if name == "0T":
            ti = ring_template(0.48 * s, 0.85 * s)
            pi, _ = template_peaks(w, ti, 0.40, 3)
            pk[("inset", name)] = np.array([(x, y, sc) for x, y, sc in pi if ix0 < x < ix1 and iy0 < y < iy1])
    return pk, dict(ax=ax, ay=ay, iax=iax, iay=iay), img, s


def main():
    A, cA = pass_a()
    B, cB, img, s = pass_b()
    stats = []
    ov = Image.fromarray(img).convert("RGB")
    dr = ImageDraw.Draw(ov)
    for (where, name), arr in A.items():
        axA, ayA = (cA["ax"], cA["ay"]) if where == "main" else (cA["iax"], cA["iay"])
        axB, ayB = (cB["ax"], cB["ay"]) if where == "main" else (cB["iax"], cB["iay"])
        TA, CA = axA(arr[:, 0]), ayA(arr[:, 1])
        o = np.argsort(TA, kind="stable")
        TA, CA = TA[o], CA[o]
        pb = B[(where, name)]
        # pair in pass-B pixel space (pass-A values mapped through the pass-B calibration)
        idx = pair(axB.inv(TA), ayB.inv(CA), pb[:, 0], pb[:, 1], 3.0)
        TB = np.where(idx >= 0, axB(pb[idx, 0]) if len(pb) else np.nan, np.nan)
        CB = np.where(idx >= 0, ayB(pb[idx, 1]) if len(pb) else np.nan, np.nan)
        fs = FS_MAIN if where == "main" else FS_INSET
        if where == "main":
            fname = f"Fig2A_{name}.csv"
        else:
            fname = "Fig2A_inset_0T.csv"
        hdr = [
            "Source: refs/Lin2026_Innovation_VoR_CC-BY.pdf (Lin et al., The Innovation 7, 101254 (2026), CC BY 4.0),",
            "  PDF page 4 (printed p. 3), Figure 2A" + (" (inset)" if where == "inset" else " (main panel)")
            + ". Adapted from [Lin 2026], CC BY 4.0. Machine digitisation.",
            ("Axis labels as printed (main): x 'T (K)', y 'C_p (J mol^-1 K^-1 Gd)' [sic: printed exactly so; read as "
             "J mol-Gd^-1 K^-1, i.e. per mole of Gd = per formula unit]. Legend title 'Weak B_perp'."
             if where == "main" else
             "Axis labels as printed (inset): x 'T' (no unit printed; same K scale as main panel), y 'C_p' (no unit "
             "printed; values coincide with the main-panel 0 T curve in J mol^-1 K^-1 per Gd). Inset title 'B = 0 T'; "
             "peak labels '1','2','3' mark T_N1, T_N2, T_N3."),
            f"Curve: {LABEL[name]}" + ("; series from fill colour, matching the legend symbol colour "
                                       "(legend order 0, 0.5, 1, 1.5 T, LuBO3)." if where == "main" else
                                       " (inset; only one series in the inset)."),
            "y quantity is C_p itself (not C_p/T).",
            "Pass A = vector ring-marker centres (bbox centre of the filled outer+inner circle path) from "
            "page.get_drawings().",
            "Pass B = 600-dpi raster; ring (LuBO3: square) template correlation on a soft colour-membership map; "
            "paired to the nearest pass-A marker within 3 px (0.36 pt). Empty pass-B cell = marker hidden under "
            "another series or not resolved.",
            "Pass A calibration (PDF pt): " + (cA["ax"] if where == "main" else cA["iax"]).describe("pt") + " | "
            + (cA["ay"] if where == "main" else cA["iay"]).describe("pt"),
            "Pass B calibration (600 dpi px): " + axB.describe() + " | " + ayB.describe(),
            "T_K is the pass-A temperature, T_K_passB the matched pass-B marker temperature. One row per plotted marker.",
            "Markers centred at T > 5.0 K sit on the right frame edge and are only partly printed (clipped); their "
            "pass-A centre comes from the complete vector path, pass B is usually empty there.",
        ]
        if name in ("1T", "1p5T"):
            hdr.append("Caveat: 1 T and 1.5 T are two close light blues (RGB 0.565,0.722,0.945 vs 0.659,0.827,1.0); "
                       "pass A separates them exactly by the vector fill colour, pass B by a 26/255 colour tolerance.")
        if name == "LuBO3":
            hdr.append("LuBO3 markers are open squares; the last marker at T = 5 K is clipped by the frame "
                       "(its path is cut at the frame, so its bbox-centre T, 4.966 K, is biased low by about 0.01 K).")
        write_csv(os.path.join(OUT, fname), hdr,
                  ["T_K", "T_K_passB", "Cp_passA", "Cp_passB", "Cp_mean"], [TA, TB, CA, CB, mean_ab(CA, CB)])
        st = compare(CA, CB, fs, fname)
        st["max_dT_K"] = float(np.nanmax(np.abs(TA - TB))) if np.isfinite(TB).any() else None
        st["n_passB_peaks"] = int(len(pb))
        stats.append(st)
        # overlay
        for x, y in zip(axB.inv(TA), ayB.inv(CA)):
            dr.line([(x - 5, y), (x + 5, y)], fill=(255, 0, 255), width=1)
            dr.line([(x, y - 5), (x, y + 5)], fill=(255, 0, 255), width=1)
        for x, y in zip(axB.inv(TB[np.isfinite(TB)]), ayB.inv(CB[np.isfinite(CB)])):
            dr.ellipse([x - 2, y - 2, x + 2, y + 2], fill=(0, 200, 0))
        print(fname, len(TA), st.get("n_both"), st.get("max_pct_FS"), st.get("rms_pct_FS"), st["max_dT_K"],
              "peaksB", len(pb))
    ov.save(os.path.join(CHECK, "Fig2A.png"))
    W, H = ov.size
    # zoom on the crowded transition region 0.3-2.2 K, Cp 0-31
    x0, x1 = int(cB["ax"].inv(0.0)), int(cB["ax"].inv(2.2))
    y0, y1 = int(cB["ay"].inv(31.5)), int(cB["ay"].inv(-0.5))
    ov.crop((x0, y0, x1, y1)).save(os.path.join(CHECK, "Fig2A_zoom_peak.png"))
    x0, x1 = int(cB["iax"].inv(-0.05)), int(cB["iax"].inv(2.55))
    y0, y1 = int(cB["iay"].inv(17)), int(cB["iay"].inv(-0.5))
    ov.crop((x0, y0, x1, y1)).resize(((x1 - x0) * 2, (y1 - y0) * 2), Image.NEAREST).save(
        os.path.join(CHECK, "Fig2A_zoom_inset.png"))
    for k in ("ax", "ay", "iax", "iay"):
        print(cA[k].describe("pt")); print(cB[k].describe())
    save_stats("Fig2A", dict(curves=stats, full_scale="main 35, inset 17 (J mol^-1 K^-1)"))
    return stats


if __name__ == "__main__":
    main()
