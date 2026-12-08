"""Fig. 3A of Lin et al. (VoR, PDF page 5): chi(T) (left axis) and (chi-chi0)^-1 (right axis), 2-50 K, B = 0.2 T ZFC,
for B|| (light blue) and B_perp (dark blue). White dashed Curie-Weiss fit lines are not digitised.

Pass A (vector, page.get_drawings()):
  * chi markers are complete ring paths (12 path items, ~1.51 pt across) -> centre = bbox centre (one per data point).
  * (chi-chi0)^-1 markers were semi-transparent and the PDF holds them as a flattened planar map of tiny fragments.
    For each direction the fragments (drawing-index range + non-white fill) are binned in x (0.1 pt bins) and the
    band centre = (min y + max y)/2 of the on-curve vertices; then interpolated at the chi-marker temperatures
    (the inverse is computed from the same measured points).
  * calibration from the vector tick marks.
Pass B (raster): page rendered at 600 dpi, axes re-calibrated from the tick marks found in the raster, colour
  families (light-blue / dark-blue) traced column by column; band centre = mid-point of the run; where the B||
  chi band is partly covered by the B_perp band (T > ~25 K) the visible edge +/- half the clean band thickness is
  used. Columns where chi and its inverse cross (same colour family, ~13-20 K) are skipped (gap in pass B).
"""
import os
import sys

import fitz
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi

sys.path.insert(0, os.path.dirname(__file__))
from digi_common import (CHECK, OUT, VOR, Axis, compare, dark, find_hline, find_vline, mean_ab, render_page,
                         runs, save_stats, write_csv)

PNO = 4
CLIP = fitz.Rect(25, 45, 205, 195)
XT = [0, 10, 20, 30, 40, 50]
YL = [0.0, 0.3, 0.6, 0.9, 1.2]
YR = [0, 3, 6, 9]
FS_CHI, FS_INV = 1.2, 9.0
C_PAR, C_PERP = (0.208, 0.737, 0.933), (0.0, 0.098, 0.851)


def rnd(c):
    return tuple(round(v, 3) for v in c)


# ============================================================================ pass A
def X_HI_PT(ax):
    return float(ax.inv(45.0))


def X_LO_PT(ax):
    return float(ax.inv(8.0))


def pass_a():
    page = fitz.open(VOR)[PNO]
    dr = page.get_drawings()
    ins = [(i, g) for i, g in enumerate(dr) if g.get("fill") is not None and CLIP.contains(g["rect"])]
    blk = [g for i, g in ins if max(g["fill"]) < 0.05]
    def tick(g, w, h):
        return abs(g["rect"].width - w) < 0.06 and abs(g["rect"].height - h) < 0.06
    xt = sorted((g["rect"].x0 + g["rect"].x1) / 2 for g in blk if tick(g, 0.51, 2.21) and g["rect"].y0 > 170)
    yl = sorted(((g["rect"].y0 + g["rect"].y1) / 2 for g in blk if tick(g, 2.21, 0.51) and g["rect"].x1 < 56),
                reverse=True)
    yr = sorted(((g["rect"].y0 + g["rect"].y1) / 2 for g in blk if tick(g, 2.21, 0.51) and g["rect"].x0 > 195),
                reverse=True)
    assert len(xt) == 6 and len(yl) == 5 and len(yr) == 4, (xt, yl, yr)
    ax, ayl, ayr = Axis(xt, XT, "x T(K) [pt]"), Axis(yl, YL, "y-left chi [pt]"), Axis(yr, YR, "y-right inv [pt]")
    # chi rings (data; the legend rings are drawn at the end and sit at y < 66 pt)
    chi = {}
    for d, col in (("par", C_PAR), ("perp", C_PERP)):
        pts = []
        for i, g in ins:
            r = g["rect"]
            if rnd(g["fill"]) == col and len(g["items"]) == 12 and abs(r.width - 1.52) < 0.05 \
                    and abs(r.height - 1.52) < 0.05 and i < 5000:
                pts.append(((r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2, i))
        pts = np.array(pts)
        pts = pts[np.argsort(pts[:, 2])]       # drawing order = measurement order
        chi[d] = (ax(pts[:, 0]), ayl(pts[:, 1]), pts)
    # inverse: fragments by drawing-index range. The B|| inverse fragments follow the last chi ring; the B_perp
    # inverse fragments start where the drawing jumps back from the right edge (T ~ 50 K) to T ~ 2 K; the white
    # dashed CW lines (pure white) follow. Only bluish fills are used (excludes the orange arrow, black text).
    last_ring = int(max(chi["par"][2][:, 2].max(), chi["perp"][2][:, 2].max()))
    seq = [(i, g) for i, g in ins if i > last_ring and not (min(g["fill"]) > 0.9)
           and g["fill"][2] > 0.6 and g["fill"][2] - g["fill"][0] > 0.15]
    xcs = np.array([(g["rect"].x0 + g["rect"].x1) / 2 for i, g in seq])
    ii = np.array([i for i, g in seq])
    jump = np.nonzero((xcs[:-1] > X_HI_PT(ax)) & (xcs[1:] < X_LO_PT(ax)))[0]
    jump = [j for j in jump if 10000 < j < len(ii) - 10000]     # the real series boundary, not a stray piece
    assert len(jump) == 1, "no unique index boundary between the two inverse series"
    bnd = ii[jump[0] + 1]
    groups = {"par": [g for i, g in seq if i < bnd], "perp": [g for i, g in seq if i >= bnd]}
    inv = {}
    for d, gl in groups.items():
        V = []
        for g in gl:
            for it in g["items"]:
                if it[0] == "l":
                    V += [(it[1].x, it[1].y), (it[2].x, it[2].y)]
                elif it[0] == "c":
                    V += [(it[1].x, it[1].y), (it[4].x, it[4].y)]
        V = np.array(V)
        bw = 0.1
        b = np.floor((V[:, 0] - xt[0]) / bw).astype(int)
        o = np.argsort(b)
        b, Vs = b[o], V[o]
        ub, st = np.unique(b, return_index=True)
        en = np.r_[st[1:], len(b)]
        xc = xt[0] + (ub + 0.5) * bw
        # first estimate: full envelope; reference curve = cubic fit through bins of normal thickness
        lo_ = np.array([Vs[s:e, 1].min() for s, e in zip(st, en)])
        hi_ = np.array([Vs[s:e, 1].max() for s, e in zip(st, en)])
        th = hi_ - lo_
        okb = np.abs(th - np.median(th)) < 0.25 * np.median(th)
        ref = np.polyval(np.polyfit(xc[okb], 0.5 * (lo_ + hi_)[okb], 3), xc)
        ymin, ymax = np.full(len(xc), np.nan), np.full(len(xc), np.nan)
        for j, (s, e) in enumerate(zip(st, en)):
            yv = np.sort(Vs[s:e, 1])
            cut = np.nonzero(np.diff(yv) > 0.5)[0]
            parts = np.split(yv, cut + 1)
            best = min(parts, key=lambda p: abs(0.5 * (p[0] + p[-1]) - ref[j]))
            ymin[j], ymax[j] = best[0], best[-1]
        inv[d] = dict(T=ax(xc), mid=ayr(0.5 * (ymin + ymax)), thick=ymax - ymin, xc=xc, ymin=ymin, ymax=ymax,
                      nfrag=len(gl))
    return chi, inv, dict(ax=ax, ayl=ayl, ayr=ayr)


# ============================================================================ pass B
DPI = 600


def families(img):
    """Light-blue family (B|| chi and its semi-transparent inverse) and dark-blue/lavender family (B_perp)."""
    a = img.astype(int)
    R, G, B = a[:, :, 0], a[:, :, 1], a[:, :, 2]
    cyan = (B > 200) & (G > 150) & (B - R > 35) & (G - R > 20)
    blue = (B > 170) & (B - R > 30) & (B - G > 25) & (G - R < 30)
    return cyan, blue


def merged_runs(col, gap):
    rr = runs(col)
    out = []
    for s, e in rr:
        if out and s - out[-1][1] <= gap:
            out[-1] = (out[-1][0], e)
        else:
            out.append((s, e))
    return out


def pass_b():
    img = render_page(VOR, PNO, DPI, clip=CLIP)
    H, W, _ = img.shape
    dk = dark(img, 90)
    yb0, yb1 = find_hline(dk, int(W * 0.3), int(W * 0.7), int(H * 0.6), H - 20)
    xl0, xl1 = find_vline(dk, 0, int(W * 0.3), int(H * 0.3), int(H * 0.7))
    xr0, xr1 = find_vline(dk, int(W * 0.8), W, int(H * 0.3), int(H * 0.7))
    strip = dk[yb1 + 2: yb1 + 16, :]
    xt_all = [0.5 * (s + e - 1) for s, e in runs(strip.any(axis=0)) if e - s < 8 and xl0 - 6 < s < xr1 + 6]
    xmaj = [x for x in xt_all if dk[yb1 + 12: yb1 + 16, int(round(x))].any()]
    yl_all = [0.5 * (s + e - 1) for s, e in runs(dk[:, xl0 - 16: xl0 - 2].any(axis=1)) if e - s < 8]
    ylmaj = sorted([y for y in yl_all if dk[int(round(y)), xl0 - 17: xl0 - 13].any() and y < yb1 + 2], reverse=True)
    yr_all = [0.5 * (s + e - 1) for s, e in runs(dk[:, xr1 + 2: xr1 + 16].any(axis=1)) if e - s < 8]
    yrmaj = sorted([y for y in yr_all if dk[int(round(y)), xr1 + 13: xr1 + 17].any() and y < yb1 + 2], reverse=True)
    assert len(xmaj) == 6 and len(ylmaj) == 5 and len(yrmaj) == 4, (xmaj, ylmaj, yrmaj)
    ax, ayl, ayr = Axis(xmaj, XT, "x T(K) [px@600dpi]"), Axis(ylmaj, YL, "y-left chi [px@600dpi]"), \
        Axis(yrmaj, YR, "y-right inv [px@600dpi]")
    cyan, blue = families(img)
    # exclude legend boxes (symbols + coloured 'B||', 'B_perp' text) above chi = 1.06 for T >= 8 K
    leg = np.zeros((H, W), bool)
    leg[: int(ayl.inv(1.06)), int(ax.inv(8.0)):] = True
    cyan &= ~leg
    blue &= ~leg
    ytop, ybot = int(ayl.inv(1.17)), yb0 - 2
    xs = np.arange(int(np.ceil(ax.inv(1.75))), int(ax.inv(50.0)) + 1)
    out = {k: [] for k in ("chi_par", "inv_par", "chi_perp", "inv_perp")}
    raw = {}
    for fam, mask in (("par", cyan), ("perp", blue)):
        rows = []
        for x in xs:
            rr = [(s, e) for s, e in merged_runs(mask[ytop:ybot, x], 12) if e - s >= 3]
            rows.append([(ytop + s, ytop + e) for s, e in rr])
        raw[fam] = rows
    # crossing zone: in T 10..22 K, where a family has a single run per column
    def ncross(rows):
        T = ax(xs)
        one = np.array([len(r) == 1 for r in rows]) & (T > 10) & (T < 22)
        xs1 = xs[one]
        return (np.median(xs1) if len(xs1) else ax.inv(16.0)), one
    for fam in ("par", "perp"):
        xc, one = ncross(raw[fam])
        T1 = ax(xs[one]) if one.any() else np.array([16.0])
        tlo, thi = T1.min() - 1.0, T1.max() + 1.0
        for x, rr, o in zip(xs, raw[fam], one):
            if len(rr) != 2 or tlo <= ax(x) <= thi:
                continue
            top, bot = sorted(rr)
            chi_r, inv_r = (top, bot) if x < xc else (bot, top)
            out["chi_" + fam].append((x, chi_r[0], chi_r[1]))
            out["inv_" + fam].append((x, inv_r[0], inv_r[1]))
    # occlusion handling for chi_par (the dark-blue chi_perp band is drawn on top of it)
    res = {}
    for key, lst in out.items():
        a_ = np.array(lst, float)
        x, top, bot = a_[:, 0], a_[:, 1], a_[:, 2] - 1
        mid = 0.5 * (top + bot)
        th = bot - top + 1
        occl = np.zeros(len(x), bool)
        if key == "chi_par":
            for j, xx in enumerate(x):
                cb = blue[:, int(xx)]
                # blue pixels directly below (within 2 px) of the cyan band's lower edge -> partly hidden
                if cb[int(bot[j]) + 1: int(bot[j]) + 3].any() or cb[int(top[j]) - 3: int(top[j]) - 1].any():
                    occl[j] = True
        # clean thickness vs local slope
        sl = np.gradient(ndi.median_filter(mid, 9), x)
        clean = ~occl
        t0 = np.median(th[clean & (np.abs(sl) < 0.3)])
        texp = t0 * np.sqrt(1 + sl ** 2)
        val = mid.copy()
        if occl.any():
            for j in np.nonzero(occl)[0]:
                below = blue[int(bot[j]) + 1: int(bot[j]) + 3, int(x[j])].any()
                if th[j] < 0.92 * texp[j]:
                    val[j] = top[j] + 0.5 * (texp[j] - 1) if below else bot[j] - 0.5 * (texp[j] - 1)
        res[key] = dict(x=x, val=val, top=top, bot=bot, occl=occl, t0=t0)
    # ---- low-T end of the chi curves: the first rings are isolated; locate them as the centroids of their
    #      pure-white interiors (the plot background is cream 255,254,248) and use them instead of the
    #      column-wise band centre, which is biased at the end of a steep curve.
    a = img.astype(int)
    white = (a[:, :, 0] == 255) & (a[:, :, 1] == 255) & (a[:, :, 2] >= 254)
    win = np.zeros_like(white)
    win[int(ayl.inv(1.15)): int(ayl.inv(0.6)), int(ax.inv(1.7)): int(ax.inv(4.0))] = True
    lab, n = ndi.label(white & win)
    blobs = []
    for j, sl in enumerate(ndi.find_objects(lab)):
        m = lab[sl] == j + 1
        yy, xx = np.nonzero(m)
        blobs.append((m.sum(), xx.mean() + sl[1].start, yy.mean() + sl[0].start, m.shape[0], m.shape[1], j + 1))
    full = np.percentile([b[0] for b in blobs if b[0] > 20], 95)   # complete (unobstructed) ring interior
    lowT = {"par": [], "perp": []}
    for area, cx, cy, h, w, j in blobs:
        if area < 0.93 * full or area > 1.1 * full or abs(h - w) > 2:
            continue
        ring = ndi.binary_dilation(lab == j, iterations=4) & ~ndi.binary_dilation(lab == j, iterations=1)
        fam = "par" if cyan[ring].sum() > blue[ring].sum() else "perp"
        lowT[fam].append((cx, cy))
    for fam in ("par", "perp"):
        pts = np.array(sorted(lowT[fam]))
        r = res["chi_" + fam]
        if len(pts) == 0:
            continue
        # isolated rings form a contiguous run from the lowest T; stop at the first gap > 10 px in x
        keep = [0]
        for k in range(1, len(pts)):
            if pts[k, 0] - pts[keep[-1], 0] > 10:
                break
            keep.append(k)
        pts = pts[keep]
        xb = pts[-1, 0]
        sel = r["x"] > xb + 3
        r["x"] = np.r_[pts[:, 0], r["x"][sel]]
        r["val"] = np.r_[pts[:, 1], r["val"][sel]]
        r["occl"] = np.r_[np.zeros(len(pts), bool), r["occl"][sel]]
        r["nblob"] = len(pts)
    calib = dict(ax=ax, ayl=ayl, ayr=ayr)
    return res, calib, img


# ============================================================================ main
def main():
    chiA, invA, cA = pass_a()
    resB, cB, img = pass_b()
    axB, aylB, ayrB = cB["ax"], cB["ayl"], cB["ayr"]
    stats = []
    common = [
        "Source: refs/Lin2026_Innovation_VoR_CC-BY.pdf (Lin et al., The Innovation 7, 101254 (2026), CC BY 4.0),",
        "  PDF page 5 (printed p. 4), Figure 3A. Adapted from [Lin 2026], CC BY 4.0. Machine digitisation.",
        "Printed annotations: 'ZFC', 'B = 0.2 T'; B||: mu_eff = 8.0 muB, Theta = -4.8 K, chi0 = -1.23*10^-5;"
        " B_perp: mu_eff = 8.2 muB, Theta = -7.0 K, chi0 = -0.96*10^-5.",
        "Axis labels as printed: x 'T (K)'; left y 'chi (emu mol^-1 Oe^-1)'; right y '(chi-chi0)^-1 (emu^-1 mol Oe)'.",
        "Pass A calibration (PDF pt): " + cA["ax"].describe("pt") + " | " + cA["ayl"].describe("pt") + " | "
        + cA["ayr"].describe("pt"),
        "Pass B calibration (600 dpi px): " + axB.describe() + " | " + aylB.describe() + " | " + ayrB.describe(),
        "Rows = the measured temperatures (one per chi marker, pass A, in drawing order = measurement order).",
        "Pass B is interpolated at those T (empty where pass B has no data, e.g. the chi/inverse crossing ~13-20 K).",
    ]
    curves = {}
    for d in ("par", "perp"):
        lbl = "B|| (light blue)" if d == "par" else "B_perp (dark blue)"
        TA, chA, _ = chiA[d]
        o = np.argsort(TA)
        TA, chA = TA[o], chA[o]
        rb = resB["chi_" + d]
        TB, chB = axB(rb["x"]), aylB(rb["val"])
        chB_i = np.interp(TA, TB, chB, left=np.nan, right=np.nan)
        # blank interpolated pass-B values that span a gap > 0.25 K in the pass-B columns
        gapmask = np.ones_like(TA, bool)
        for j, t in enumerate(TA):
            k = np.searchsorted(TB, t)
            if 0 < k < len(TB) and TB[k] - TB[k - 1] > 0.25:
                gapmask[j] = False
        chB_i[~gapmask] = np.nan
        name = f"Fig3A_chi_{'Bpar' if d == 'par' else 'Bperp'}.csv"
        write_csv(os.path.join(OUT, name), common + [f"Curve: chi(T), {lbl}, markers (left axis)."],
                  ["T_K", "chi_emu_per_mol_Oe_passA", "chi_emu_per_mol_Oe_passB", "chi_emu_per_mol_Oe_mean"],
                  [TA, chA, chB_i, mean_ab(chA, chB_i)])
        stats.append(compare(chA, chB_i, FS_CHI, name))
        curves[("chi", d)] = (TA, chA, chB_i)
        # inverse
        ia = invA[d]
        ok = ia["thick"] > 0.6 * np.median(ia["thick"])
        invA_i = np.interp(TA, ia["T"][ok], ia["mid"][ok], left=np.nan, right=np.nan)
        rb = resB["inv_" + d]
        TBi, ivB = axB(rb["x"]), ayrB(rb["val"])
        invB_i = np.interp(TA, TBi, ivB, left=np.nan, right=np.nan)
        for j, t in enumerate(TA):
            k = np.searchsorted(TBi, t)
            if 0 < k < len(TBi) and TBi[k] - TBi[k - 1] > 0.25:
                invB_i[j] = np.nan
        name = f"Fig3A_invchi_{'Bpar' if d == 'par' else 'Bperp'}.csv"
        write_csv(os.path.join(OUT, name), common + [
            f"Curve: (chi-chi0)^-1 vs T, {lbl}, markers (right axis). Derived by the authors from the same data as chi.",
            "Pass A here = centre line of the flattened transparent-marker band (vector fragments), at the chi-marker T."],
                  ["T_K", "invchi_emu^-1_mol_Oe_passA", "invchi_emu^-1_mol_Oe_passB", "invchi_emu^-1_mol_Oe_mean"],
                  [TA, invA_i, invB_i, mean_ab(invA_i, invB_i)])
        stats.append(compare(invA_i, invB_i, FS_INV, name))
        curves[("inv", d)] = (TA, invA_i, invB_i)
    save_stats("Fig3A", dict(curves=stats, full_scale="chi: 1.2 emu/mol/Oe; inverse: 9 emu^-1 mol Oe"))
    # ---- overlay
    ov = Image.fromarray(img).convert("RGB")
    drw = ImageDraw.Draw(ov)
    for (kind, d), (T, a_, b_) in curves.items():
        ay_ = aylB if kind == "chi" else ayrB
        for t, v in zip(T, a_):
            if np.isfinite(v):
                x, y = axB.inv(t), ay_.inv(v)
                drw.point([(x, y)], fill=(255, 0, 255))
                drw.rectangle([x - 1, y - 1, x + 1, y + 1], outline=(255, 0, 255))
        step = 6
        for t, v in list(zip(T, b_))[::step]:
            if np.isfinite(v):
                x, y = axB.inv(t), ay_.inv(v)
                drw.ellipse([x - 2.5, y - 2.5, x + 2.5, y + 2.5], outline=(255, 140, 0), width=1)
    ov.save(os.path.join(CHECK, "Fig3A.png"))
    x0, x1 = int(axB.inv(1.6)), int(axB.inv(5.0))
    y0, y1 = int(aylB.inv(1.13)), int(aylB.inv(0.62))
    ov.crop((x0, y0, x1, y1)).resize(((x1 - x0) * 4, (y1 - y0) * 4), Image.NEAREST).save(
        os.path.join(CHECK, "Fig3A_zoom_lowT_chi.png"))
    x0, x1 = int(axB.inv(1.6)), int(axB.inv(6.0))
    y0, y1 = int(ayrB.inv(1.9)), int(ayrB.inv(0.6))
    ov.crop((x0, y0, x1, y1)).resize(((x1 - x0) * 4, (y1 - y0) * 4), Image.NEAREST).save(
        os.path.join(CHECK, "Fig3A_zoom_lowT_inv.png"))
    x0, x1 = int(axB.inv(12.0)), int(axB.inv(21.0))
    y0, y1 = int(aylB.inv(0.45)), int(aylB.inv(0.25))
    ov.crop((x0, y0, x1, y1)).resize(((x1 - x0) * 3, (y1 - y0) * 3), Image.NEAREST).save(
        os.path.join(CHECK, "Fig3A_zoom_crossing.png"))
    x0, x1 = int(axB.inv(28)), int(axB.inv(50.2))
    y0, y1 = int(aylB.inv(0.30)), int(aylB.inv(0.10))
    ov.crop((x0, y0, x1, y1)).resize(((x1 - x0) * 2, (y1 - y0) * 2), Image.NEAREST).save(
        os.path.join(CHECK, "Fig3A_zoom_highT_chi.png"))
    for s in stats:
        print(s)
    print(cA["ax"].describe("pt")); print(cA["ayl"].describe("pt")); print(cA["ayr"].describe("pt"))
    print(axB.describe()); print(aylB.describe()); print(ayrB.describe())
    for d in ("par", "perp"):
        print(d, "nchi", len(chiA[d][0]), "T range", chiA[d][0].min(), chiA[d][0].max(), "t0B", resB["chi_" + d]["t0"],
              "occluded cols", int(resB["chi_" + d]["occl"].sum()), "low-T ring blobs", resB["chi_" + d].get("nblob"))
    return chiA, invA, resB, cA, cB


if __name__ == "__main__":
    main()
