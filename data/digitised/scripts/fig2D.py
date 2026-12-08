"""Fig. 2D of Lin et al. (VoR, PDF page 4): magnetic phase diagram (B_perp, T). The colour contour (Cp/T) is ignored.

Main output: the white five-pointed stars (legend 'Cp/T': the Cp(T,B) peak positions = phase-boundary points).
Bonus output (same method): red stars ('d2Cp/dT2'), yellow circles ('M (B,T)'), dark-grey triangles
('dT/dB_min(B)').

Pass A (vector): each symbol is one filled path in the top (overlay) Origin layer; star centre = mean of its 10
vertices (the bbox centre of Origin's star is 0.13 pt too high); triangle = mean of its 3 vertices; circle = bbox
centre. Calibration from the overlay layer's own tick polygons (x: 0..5 T majors; y: majors 0, 1.0, 1.5, 2.0 K and
minors 0.25..2.25 K; the 0.5 K major tick is only present as a clipped sliver and is not used).
Pass B (raster, 600 dpi): independent tick calibration; white stars = connected blobs of pure-white pixels (all
channels >= 250) inside the plot area, centre = blob centroid; paired with pass-A stars within 4 px.
"""
import os
import sys

import fitz
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi

sys.path.insert(0, os.path.dirname(__file__))
from digi_common import CHECK, OUT, Axis, compare, mean_ab, save_stats, write_csv  # noqa: E402
from vor_common import centre, drawings_in, pair, raster_ticks, render, rnd  # noqa: E402

PNO = 3
CLIP = fitz.Rect(440, 45, 580, 160)
FRAME = (464.33, 64.2, 571.23, 145.99)     # plot area (pt)
LEGEND = (520.0, 64.5, 571.0, 101.0)       # legend box (pt)


def pass_a():
    ins = drawings_in(PNO, CLIP)
    blk3 = [(i, g["rect"]) for i, g in ins if max(g["fill"]) < 0.05 and len(g["items"]) == 3 and 2090 < i < 2120]
    xt = sorted([centre(r)[0] for i, r in blk3 if abs(r.height - 2.063) < 0.01 and r.width < 0.6])
    ymaj = sorted([centre(r)[1] for i, r in blk3 if abs(r.width - 1.178) < 0.01 and abs(r.height - 0.507) < 0.01],
                  reverse=True)
    ymin = sorted([centre(r)[1] for i, r in blk3 if abs(r.width - 0.603) < 0.01], reverse=True)
    assert len(xt) == 6 and len(ymaj) == 4 and len(ymin) == 5, (xt, ymaj, ymin)
    ax = Axis(xt, [0, 1, 2, 3, 4, 5], "x B(T) [pt]")
    ay = Axis(ymaj + ymin, [0.0, 1.0, 1.5, 2.0, 0.25, 0.75, 1.25, 1.75, 2.25], "y T(K) [pt]")
    syms = {"white_star": [], "red_star": [], "yellow_circle": [], "grey_triangle": [], "black_star": []}
    inleg = lambda x, y: LEGEND[0] < x < LEGEND[2] and LEGEND[1] < y < LEGEND[3]
    for i, g in ins:
        f, n, r = rnd(g["fill"]), len(g["items"]), g["rect"]
        if n not in (3, 8, 10) or any(it[0] != "l" for it in g["items"]) and n != 8:
            continue
        pts = np.array([[it[1].x, it[1].y] for it in g["items"]]) if n != 8 else None
        if n == 10 and f == (1.0, 1.0, 1.0) and abs(r.width - 2.96) < 0.02:
            k = "white_star"; c = pts.mean(0)
        elif n == 10 and f == (0.894, 0.102, 0.11) and abs(r.width - 3.25) < 0.02:
            k = "red_star"; c = pts.mean(0)
        elif n == 10 and f == (0.0, 0.0, 0.0) and abs(r.width - 2.96) < 0.02:
            k = "black_star"; c = pts.mean(0)
        elif n == 8 and f == (1.0, 1.0, 0.067) and abs(r.width - 2.23) < 0.02:
            k = "yellow_circle"; c = np.array(centre(r))
        elif n == 3 and f == (0.251, 0.251, 0.251) and abs(r.width - 2.18) < 0.03:
            k = "grey_triangle"; c = pts.mean(0)
        else:
            continue
        if inleg(*c):
            continue
        syms[k].append((i, c[0], c[1]))
    return syms, dict(ax=ax, ay=ay)


def pass_b():
    img, s = render(PNO, CLIP, 600)
    o = (CLIP.x0, CLIP.y0)
    xm, _, _ = raster_ticks(img, s, 146.0, "below", (462, 573), 1.8, clip_origin=o)
    _, yall, (lft, rgt) = raster_ticks(img, s, 464.33, "left", (62, 148), 1.0, min_len_pt=0.3, clip_origin=o)
    # majors: dark length >= 0.8*1.18 pt beyond the axis line; minors ~0.35 pt
    ymaj = sorted([c for c, n in yall if n >= 0.7 * s], reverse=True)
    ymin = sorted([c for c, n in yall if 0.25 * s <= n < 0.7 * s], reverse=True)
    assert len(xm) == 6, xm
    ax = Axis(xm, [0, 1, 2, 3, 4, 5], "x B(T) [px@600dpi]")
    # the raster shows majors at 0, 0.5 (short sliver may or may not register), 1.0, 1.5, 2.0 K
    vals = {5: [0.0, 0.5, 1.0, 1.5, 2.0], 4: [0.0, 1.0, 1.5, 2.0]}[len(ymaj)]
    assert len(ymin) == 5, (ymaj, ymin, yall)
    ay = Axis(ymaj + ymin, vals + [0.25, 0.75, 1.25, 1.75, 2.25], "y T(K) [px@600dpi]")
    a = img.astype(int)
    white = (a.min(axis=2) >= 250)
    fx0, fy0 = (FRAME[0] - o[0]) * s, (FRAME[1] - o[1]) * s
    fx1, fy1 = (FRAME[2] - o[0]) * s, (FRAME[3] - o[1]) * s
    lx0, ly0, lx1, ly1 = [(v - (o[0] if j % 2 == 0 else o[1])) * s for j, v in enumerate(LEGEND)]
    lab, n = ndi.label(white)
    out = []
    for j, sl in enumerate(ndi.find_objects(lab)):
        m = lab[sl] == j + 1
        area = int(m.sum())
        h, w = m.shape
        if area < 60 or area > 900 or h > 30 or w > 30:
            continue
        yy, xx = np.nonzero(m)
        cx, cy = xx.mean() + sl[1].start, yy.mean() + sl[0].start
        if not (fx0 - 14 < cx < fx1 and fy0 < cy < fy1) or (lx0 < cx < lx1 and ly0 < cy < ly1):
            continue
        out.append((cx, cy, area, w, h))
    return np.array(out), dict(ax=ax, ay=ay, n_ymaj=len(ymaj)), img, s


def main():
    A, cA = pass_a()
    Bp, cB, img, s = pass_b()
    ws = np.array([(x, y) for i, x, y in A["white_star"]])
    BA, TA = cA["ax"](ws[:, 0]), cA["ay"](ws[:, 1])
    o = np.lexsort((TA, BA)); BA, TA = BA[o], TA[o]
    # clean white-star area in pass B (median of the larger blobs) to flag partly covered stars
    idx = pair(cB["ax"].inv(BA), cB["ay"].inv(TA), Bp[:, 0], Bp[:, 1], 4.0)
    area = np.where(idx >= 0, Bp[idx, 2], np.nan)
    A0 = np.nanmedian(area)
    okB = (idx >= 0) & (area > 0.8 * A0)
    BB = np.where(okB, cB["ax"](Bp[idx, 0]), np.nan)
    TB = np.where(okB, cB["ay"](Bp[idx, 1]), np.nan)
    partial = (idx >= 0) & ~okB
    hdr = [
        "Source: refs/Lin2026_Innovation_VoR_CC-BY.pdf (Lin et al., The Innovation 7, 101254 (2026), CC BY 4.0),",
        "  PDF page 4 (printed p. 3), Figure 2D (magnetic phase diagram). Adapted from [Lin 2026], CC BY 4.0. "
        "Machine digitisation.",
        "Axis labels as printed: x 'B (T)'; y 'T (K)'. Panel label 'B_perp'. Legend: white star ': Cp/T'; red star "
        "': d2Cp/dT2'; yellow circle ': M (B,T)'; dark triangle ': dT/dB_min(B)'. Printed region labels I, II, III, IV "
        "and critical fields Bc1, Bc2, Bc3 (red dotted lines). The Cp/T colour contour is NOT digitised.",
        "Rows: the white five-pointed stars (Cp/T peak positions; text: 'the characteristic peaks observed in the "
        "Cp(T,B)/T curves are highlighted with white five-pointed stars'), sorted by B then T.",
        "Pass A = vector star centre (mean of the 10 star vertices) from page.get_drawings(); calibration from the "
        "overlay layer's tick polygons.",
        "Pass B = 600-dpi raster; pure-white blobs (min RGB >= 250) in the plot area, centre = blob centroid; paired to "
        "pass-A stars within 4 px. Pass-B cells empty where the star is partly covered (blob area < 80% of the median "
        "star; e.g. stars sitting on the y axis at B = 0 or overlapping a triangle/circle) - see column partly_covered_B.",
        "Pass A calibration (PDF pt): " + cA["ax"].describe("pt") + " | " + cA["ay"].describe("pt"),
        "Pass B calibration (600 dpi px): " + cB["ax"].describe() + " | " + cB["ay"].describe(),
        "Two stars sit on the B = 0 axis (T ~ 0.51 K and ~ 1.93 K); they are drawn on top of the axis line and are "
        "fully visible. A black star path of the same size lies under the B = 0, T ~ 0.51 K white star (not a legend "
        "symbol; not written as a data row).",
        "No star is merged or dropped: all 29 white stars inside the plot area are listed (legend star excluded).",
    ]
    write_csv(os.path.join(OUT, "Fig2D_boundary_points.csv"), hdr,
              ["B_T_passA", "T_K_passA", "B_T_passB", "T_K_passB", "B_T_mean", "T_K_mean", "partly_covered_B"],
              [BA, TA, BB, TB, mean_ab(BA, BB), mean_ab(TA, TB), partial.astype(float)], fmt="%.5g")
    stT = compare(TA, TB, 2.4, "Fig2D_boundary_points.csv T")
    stB = compare(BA, BB, 5.0, "Fig2D_boundary_points.csv B")
    # bonus symbols (pass A only)
    rows = []
    for k in ("red_star", "yellow_circle", "grey_triangle"):
        for i, x, y in A[k]:
            rows.append((k, float(cA["ax"](x)), float(cA["ay"](y))))
    code = {"red_star": 1, "yellow_circle": 2, "grey_triangle": 3}
    rows.sort(key=lambda r: (code[r[0]], r[1], r[2]))
    write_csv(os.path.join(OUT, "Fig2D_other_symbols.csv"),
              hdr[:3] + ["Rows: the other overlay symbols, pass A (vector) only. symbol_code 1 = red star "
                         "('d2Cp/dT2'), 2 = yellow circle ('M (B,T)'), 3 = dark-grey triangle ('dT/dB_min(B)'). "
                         "Single pass: these were not part of the requested point list; pass B not done.",
                         "Centres: star = vertex mean; circle = bbox centre; triangle = vertex centroid.",
                         "Pass A calibration (PDF pt): " + cA["ax"].describe("pt") + " | " + cA["ay"].describe("pt")],
              ["symbol_code", "B_T_passA", "T_K_passA", "B_T_passB", "T_K_passB"],
              [[code[r[0]] for r in rows], [r[1] for r in rows], [r[2] for r in rows],
               [np.nan] * len(rows), [np.nan] * len(rows)], fmt="%.5g")
    save_stats("Fig2D", dict(curves=[stT, stB], full_scale="T 2.4 K, B 5 T",
                             n_white_stars=int(len(BA)), n_pass_b_blobs=int(len(Bp)),
                             n_other={k: len(v) for k, v in A.items()}))
    ov = Image.fromarray(img).convert("RGB")
    dr = ImageDraw.Draw(ov)
    for x, y in zip(cB["ax"].inv(BA), cB["ay"].inv(TA)):
        dr.line([(x - 6, y), (x + 6, y)], fill=(255, 0, 255), width=1)
        dr.line([(x, y - 6), (x, y + 6)], fill=(255, 0, 255), width=1)
    for x, y in zip(cB["ax"].inv(BB[np.isfinite(BB)]), cB["ay"].inv(TB[np.isfinite(TB)])):
        dr.ellipse([x - 2, y - 2, x + 2, y + 2], fill=(0, 200, 0))
    for k, v in A.items():
        if k in ("white_star",):
            continue
        for i, x, y in v:
            X, Y = cB["ax"].inv(cA["ax"](x)), cB["ay"].inv(cA["ay"](y))
            dr.line([(X - 4, Y - 4), (X + 4, Y + 4)], fill=(0, 255, 255), width=1)
            dr.line([(X - 4, Y + 4), (X + 4, Y - 4)], fill=(0, 255, 255), width=1)
    ov.save(os.path.join(CHECK, "Fig2D.png"))
    print("stars", len(BA), "pass B blobs", len(Bp), "paired ok", int(okB.sum()), "partial", int(partial.sum()))
    print(stT); print(stB)
    print(cA["ax"].describe("pt")); print(cA["ay"].describe("pt")); print(cB["ax"].describe()); print(cB["ay"].describe())
    print({k: len(v) for k, v in A.items()})
    for b, t, bb, tb in zip(BA, TA, BB, TB):
        print(f"{b:.3f} {t:.3f} {bb:.3f} {tb:.3f}")


if __name__ == "__main__":
    main()
