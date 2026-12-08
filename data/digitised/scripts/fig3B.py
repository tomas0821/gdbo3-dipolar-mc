"""Fig. 3B of Lin et al. (VoR, PDF page 5): M(B) at T = 2, 4, ..., 26 K for B|| (circles) and B_perp (triangles).

Pass A (vector): the panel is an Origin vector export. Every marker is a complete filled path in
page.get_drawings(); circle centre = bbox centre, triangle anchor = centroid of its inner outline plus a
small offset fitted to the series' own dotted connecting line. Axis calibration from the vector tick marks.

Pass B (raster, independent): page rendered at 600 dpi; axes re-calibrated from tick marks found in the
raster; each marker located as the pure-white (255,255,255) interior blob inside its outline (the plot
background is cream, 255,254,248); series identified by the colour of the outline ring around the blob;
circle vs triangle from the blob's fill ratio. Partially hidden markers (blob area < 75% of a clean
marker) are dropped from pass B.
"""
import os
import sys

import fitz
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi

sys.path.insert(0, os.path.dirname(__file__))
from digi_common import (CHECK, OUT, VOR, Axis, compare, dark, find_hline, find_vline, mean_ab,
                         render_page, runs, save_stats, write_csv)

PNO = 4  # 0-based -> printed page 4 of the article, PDF page 5
CLIP = fitz.Rect(205, 45, 385, 195)
TEMPS = list(range(2, 27, 2))
# Series colours as they appear in the PDF fill operators (r,g,b in 0..1), in drawing order 2..26 K.
PALETTE = [(0.157, 0.157, 0.157), (0.0, 0.376, 0.478), (0.0, 0.529, 0.639), (0.0, 0.725, 0.851),
           (0.376, 0.863, 0.922), (0.424, 0.902, 0.773), (1.0, 0.776, 0.255), (1.0, 0.569, 0.0),
           (0.918, 0.333, 0.078), (0.733, 0.0, 0.0), (0.643, 0.043, 0.365), (0.51, 0.078, 0.49),
           (0.157, 0.157, 0.157)]
XT_LABELS = [0, 2, 4, 6, 8]          # B (T), read from the printed tick labels
YT_LABELS = [0, 2, 4, 6, 8]          # M (muB/Gd3+)
FS_Y = 8.0


def rnd(c):
    return tuple(round(v, 3) for v in c)


# ============================================================================ pass A (vector)
def pass_a():
    page = fitz.open(VOR)[PNO]
    dr = page.get_drawings()
    inside = [(i, g) for i, g in enumerate(dr) if g.get("fill") is not None and CLIP.contains(g["rect"])]
    # --- calibration from vector ticks (black filled rectangles)
    blk = [g for i, g in inside if max(g["fill"]) < 0.05 and len(g["items"]) == 1]
    xt = sorted([(g["rect"].x0 + g["rect"].x1) / 2 for g in blk
                 if abs(g["rect"].width - 0.51) < 0.05 and abs(g["rect"].height - 2.21) < 0.05])
    yt = sorted([(g["rect"].y0 + g["rect"].y1) / 2 for g in blk
                 if abs(g["rect"].height - 0.51) < 0.05 and abs(g["rect"].width - 2.21) < 0.05
                 and g["rect"].x1 < 240], reverse=True)
    assert len(xt) == 5 and len(yt) == 5, (xt, yt)
    ax = Axis(xt, XT_LABELS, "x B(T) [pt]")
    ay = Axis(yt, YT_LABELS, "y M(muB/Gd) [pt]")
    # --- markers in drawing order; legend markers are above y=80 pt and excluded
    circles, tris, dots = [], [], []
    for i, g in inside:
        c = rnd(g["fill"])
        if c not in [rnd(p) for p in PALETTE]:
            continue
        r = g["rect"]
        if r.y1 < 80 and r.x1 < 260:      # legend symbols (top-left box)
            continue
        n = len(g["items"])
        if n == 12 and abs(r.width - 2.149) < 0.02:
            circles.append((i, c, (r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2))
        elif n == 18:
            # inner outline (items 12-14): left side P1->P2, base P2->P3, right side P3->P4.
            # The two sides cross just below the stroke join; their intersection is the inner apex.
            P1, P2 = np.array(g["items"][12][1]), np.array(g["items"][12][2])
            P3, P4 = np.array(g["items"][14][1]), np.array(g["items"][14][2])
            d1, d2 = P2 - P1, P4 - P3
            cr = lambda u, v: u[0] * v[1] - u[1] * v[0]
            t = cr(P3 - P1, d2) / cr(d1, d2)
            apex = P1 + t * d1
            cen = (apex + P2 + P3) / 3
            tris.append((i, c, cen[0], cen[1]))
        elif n == 6 and r.width < 0.7 and r.height < 0.7:
            dots.append((i, c, (r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2))
    # split into series by consecutive runs of the same colour in drawing order
    def split(lst):
        out = []
        for it in lst:
            if out and out[-1][0][1] == it[1] and it[0] - out[-1][-1][0] < 5:
                out[-1].append(it)
            else:
                out.append([it])
        return out
    cser, tser = split(circles), split(tris)
    assert len(cser) == 13 and len(tser) == 13, (len(cser), len(tser))
    for k in range(13):
        assert cser[k][0][1] == rnd(PALETTE[k]) and tser[k][0][1] == rnd(PALETTE[k])
    # triangle anchor offset: dotted-line dots of each B_perp series lie on the polyline joining anchors
    deltas = []
    for k, ser in enumerate(tser):
        lo, hi = ser[0][0] - 120, ser[0][0]
        sd = np.array([(x, y) for (i, c, x, y) in dots if lo < i < hi and c == ser[0][1]])
        cx = np.array([s[2] for s in ser]); cy = np.array([s[3] for s in ser])
        if len(sd) < 10:
            continue
        o = np.argsort(cx)
        yi = np.interp(sd[:, 0], cx[o], cy[o])
        sel = (sd[:, 0] > cx.min()) & (sd[:, 0] < cx.max())
        deltas.append(np.median(sd[sel, 1] - yi[sel]))
    delta = float(np.median(deltas))
    res = {}
    for k, T in enumerate(TEMPS):
        cx = np.array([s[2] for s in cser[k]]); cy = np.array([s[3] for s in cser[k]])
        tx = np.array([s[2] for s in tser[k]]); ty = np.array([s[3] for s in tser[k]]) + delta
        res[("par", T)] = (ax(cx), ay(cy))
        res[("perp", T)] = (ax(tx), ay(ty))
    calib = dict(ax=ax, ay=ay, delta=delta, deltas=deltas)
    return res, calib


# ============================================================================ pass B (raster)
DPI_B = 600


def pass_b():
    img = render_page(VOR, PNO, DPI_B, clip=CLIP)
    H, W, _ = img.shape
    dk = dark(img, 90)
    # axis lines: the long dark horizontal line near the bottom and vertical line near the left
    yb0, yb1 = find_hline(dk, int(W * 0.25), int(W * 0.75), int(H * 0.6), H - 20)
    xl0, xl1 = find_vline(dk, 0, int(W * 0.35), int(H * 0.3), int(H * 0.7))
    # x ticks: dark columns in the strip just below the x axis line
    strip = dk[yb1 + 2: yb1 + 16, :].any(axis=0)
    xticks = [0.5 * (s + e - 1) for s, e in runs(strip) if e - s < 8 and s > xl0 - 6]
    longstrip = dk[yb1 + 12: yb1 + 16, :].any(axis=0)    # only major ticks reach this far
    xmaj = [x for x in xticks if longstrip[int(round(x))]]
    stripy = dk[:, xl0 - 16: xl0 - 2].any(axis=1)
    yticks = [0.5 * (s + e - 1) for s, e in runs(stripy) if e - s < 8]
    longy = dk[:, xl0 - 16: xl0 - 12].any(axis=1)
    ymaj = sorted([y for y in yticks if longy[int(round(y))] and y < yb1 + 2], reverse=True)
    assert len(xmaj) == 5 and len(ymaj) == 5, (xmaj, ymaj)
    ax = Axis(xmaj, XT_LABELS, "x B(T) [px@600dpi]")
    ay = Axis(ymaj, YT_LABELS, "y M(muB/Gd) [px@600dpi]")
    # pure-white interiors inside the axes frame
    a = img.astype(int)
    white = (a[:, :, 0] == 255) & (a[:, :, 1] == 255) & (a[:, :, 2] >= 254)
    frame = np.zeros_like(white)
    frame[int(ay.inv(8.0)) + 6: yb0 - 1, xl1 + 1: int(ax.inv(8.33))] = True
    white &= frame
    lab, n = ndi.label(white)
    objs = ndi.find_objects(lab)
    pal = np.array(PALETTE[:12]) * 255
    blobs = []
    for j, sl in enumerate(objs):
        m = lab[sl] == j + 1
        area = int(m.sum())
        if area < 12 or area > 400:
            continue
        yy, xx = np.nonzero(m)
        oy, ox = sl[0].start, sl[1].start
        h, w = m.shape
        # boundary pixels of the blob (4-neighbour), in image coordinates
        er = ndi.binary_erosion(np.pad(m, 1), structure=[[0, 1, 0], [1, 1, 1], [0, 1, 0]])[1:-1, 1:-1]
        by, bx = np.nonzero(m & ~er)
        blobs.append(dict(j=j + 1, cx=xx.mean() + ox, cy=yy.mean() + oy, area=area, fill=area / float(h * w),
                          bx=bx + ox, by=by + oy))
    # reference sizes from clean, isolated markers
    A_c = np.median([b["area"] for b in blobs if b["fill"] > 0.7 and b["area"] > 60])
    A_t = np.median([b["area"] for b in blobs if 0.4 < b["fill"] <= 0.6 and b["area"] > 30])
    clean_c = [b for b in blobs if b["fill"] > 0.7 and abs(b["area"] - A_c) < 0.05 * A_c]
    r_b = np.median([np.median(np.hypot(b["bx"] - b["cx"], b["by"] - b["cy"])) for b in clean_c])
    rng = np.random.default_rng(0)

    def circle_fit(b):
        """Fixed-radius RANSAC circle through the blob boundary (robust to a hidden part)."""
        P = np.c_[b["bx"], b["by"]].astype(float)
        if len(P) < 8:
            return None
        best = (0, None)
        for _ in range(300):
            i, k = rng.choice(len(P), 2, replace=False)
            p, q = P[i], P[k]
            dd = np.hypot(*(q - p))
            if dd < 3 or dd > 2 * r_b:
                continue
            mid = (p + q) / 2
            hlen = np.sqrt(max(r_b ** 2 - (dd / 2) ** 2, 0))
            nrm = np.array([-(q - p)[1], (q - p)[0]]) / dd
            for c in (mid + hlen * nrm, mid - hlen * nrm):
                inl = np.abs(np.hypot(P[:, 0] - c[0], P[:, 1] - c[1]) - r_b) < 0.7
                if inl.sum() > best[0]:
                    best = (inl.sum(), c)
        if best[1] is None:
            return None
        c = best[1]
        for _ in range(5):   # refine centre on inliers
            d = np.hypot(P[:, 0] - c[0], P[:, 1] - c[1])
            inl = np.abs(d - r_b) < 0.7
            u = (P[inl] - c) / d[inl, None]
            c = (P[inl] - r_b * u).mean(axis=0)
        d = np.hypot(P[:, 0] - c[0], P[:, 1] - c[1])
        inl = np.abs(d - r_b) < 0.7
        ang = np.arctan2(P[inl, 1] - c[1], P[inl, 0] - c[0])
        cover = len(np.unique(np.floor((ang + np.pi) / (2 * np.pi) * 24))) / 24.0   # arc coverage
        return c, cover, inl.mean()

    def ring_colour(cx, cy, r0, r1):
        yy, xx = np.mgrid[int(cy - r1 - 1): int(cy + r1 + 2), int(cx - r1 - 1): int(cx + r1 + 2)]
        rr = np.hypot(xx - cx, yy - cy)
        selm = (rr >= r0) & (rr <= r1) & (yy >= 0) & (yy < H) & (xx >= 0) & (xx < W)
        cols = a[yy[selm], xx[selm]]
        d = ((cols[:, None, :] - pal[None, :, :]) ** 2).sum(-1)
        best, good = d.argmin(1), d.min(1) < 40 ** 2
        if good.sum() < 5:
            return None, 0.0
        k = np.bincount(best[good], minlength=12).argmax()
        return int(k), float(np.mean(best[good] == k))

    res = {}
    for b in blobs:
        b["ok"] = False
        if b["fill"] > 0.7 and b["area"] > 0.9 * A_c:             # complete circle interior
            shape, cx, cy = "par", b["cx"], b["cy"]
        elif 0.4 < b["fill"] <= 0.6 and b["area"] > 0.9 * A_t:     # complete triangle interior
            shape, cx, cy = "perp", b["cx"], b["cy"]
        else:                                                        # partly hidden: try a circle
            f = circle_fit(b)
            if f is None or f[1] < 0.6 or f[2] < 0.6:
                continue
            shape, (cx, cy) = "par", f[0]
            b["refit"] = True
        k, kf = ring_colour(cx, cy, r_b + 1.0, r_b + 3.0) if shape == "par" else ring_colour(
            cx, cy, 0.9 * r_b, 0.9 * r_b + 2.5)
        if k is None or (b.get("refit") and kf < 0.6):
            continue
        B = float(ax(cx)); M = float(ay(cy))
        T = TEMPS[k]
        if k == 0 and B > 0.1 and M / B < 0.75:   # both 2 K and 26 K are drawn in the same dark grey
            T = 26
        b.update(cx=cx, cy=cy, B=B, M=M, T=T, shape=shape, ok=True, kfrac=kf)
        res.setdefault((shape, T), []).append((B, M))
    # ---- fallback for markers that are hidden in the raster (mostly B|| circles at T >= 14 K, which sit under
    #      the B_perp triangles of the next-lower temperature): use the connecting lines in the marker-free gaps
    #      between field columns. Each straight segment joins markers i and i+1, so a line fitted over the gap's
    #      free columns gives M_i and M_{i+1} by extrapolation; left- and right-gap estimates are averaged.
    #      Only the solid B|| lines are used (a cluster present in >= 4 of the ~5 free columns); the dotted
    #      B_perp lines are gappy and are ignored.
    dpal = ((a[:, :, None, :] - pal[None, None, :, :]) ** 2).sum(-1)
    klab = np.where(dpal.min(-1) < 32 ** 2, dpal.argmin(-1), -1)
    xs = np.sort([b["cx"] for b in blobs if b.get("ok")])
    cols, cur = [], [xs[0]]
    for x in xs[1:]:
        if x - cur[-1] < 3:
            cur.append(x)
        else:
            cols.append(float(np.median(cur))); cur = [x]
    cols.append(float(np.median(cur)))
    cols = np.array(cols)
    ytop, ybot = int(ay.inv(7.6)), int(ay.inv(0.0)) - 3
    line_est = {}      # (shape, T, col_index) -> list of M estimates
    for gi in range(len(cols) - 1):
        xa_, xb_ = cols[gi], cols[gi + 1]
        g = 0.5 * (xa_ + xb_)
        half = 0.5 * (xb_ - xa_) - 11.5
        if half < 1.5:
            continue
        cx_list = np.arange(int(np.ceil(g - half)), int(np.floor(g + half)) + 1)
        for k in range(12):
            pts = []
            for x in cx_list:
                for s_, e_ in runs(klab[ytop:ybot, x] == k):
                    if e_ - s_ <= 6:
                        pts.append((x, ytop + 0.5 * (s_ + e_ - 1)))
            if not pts:
                continue
            pts = np.array(pts)
            order = np.argsort(pts[:, 1])
            clusters = []
            for x, y in pts[order]:
                if clusters and abs(y - clusters[-1][-1][1]) < 3:
                    clusters[-1].append((x, y))
                else:
                    clusters.append([(x, y)])
            lines = []
            for c in clusters:
                c = np.array(c)
                if len(np.unique(c[:, 0])) < 4:
                    continue
                p = np.polyfit(c[:, 0], c[:, 1], 1)
                lines.append(p)
            groups = {TEMPS[k]: lines} if k else {}
            if k == 0:       # dark grey: 2 K and 26 K lines; split by M/B at the gap centre
                for p in lines:
                    Bg, Mg = float(ax(g)), float(ay(np.polyval(p, g)))
                    groups.setdefault(26 if Mg / Bg < 0.75 else 2, []).append(p)
            for T, ls in groups.items():
                if len(ls) != 1:
                    continue               # exactly one continuous (solid = B||) line of this colour in the gap
                p = ls[0]
                for ci, xc in ((gi, xa_), (gi + 1, xb_)):
                    line_est.setdefault(("par", T, ci), []).append(float(ay(np.polyval(p, xc))))
    found = {(b["shape"], b["T"], int(np.argmin(np.abs(cols - b["cx"])))) for b in blobs if b.get("ok")}
    nline = 0
    for (shape, T, ci), Ms in line_est.items():
        if (shape, T, ci) in found or len(Ms) < 2 or np.ptp(Ms) > 0.03:
            continue                      # require left and right gap to agree within 0.03 muB
        B = float(ax(cols[ci])); M = float(np.mean(Ms))
        blobs.append(dict(j=-1, cx=cols[ci], cy=float(ay.inv(M)), area=0, fill=0, B=B, M=M, T=T, shape=shape,
                          ok=True, line=True))
        res.setdefault((shape, T), []).append((B, M))
        nline += 1
    out = {}
    for key, lst in res.items():
        arr = np.array(sorted(lst))
        out[key] = (arr[:, 0], arr[:, 1])
    calib = dict(ax=ax, ay=ay, A_c=A_c, A_t=A_t, r_b=r_b, nblobs=len(blobs),
                 ndrop=sum(1 for b in blobs if not b["ok"]), nrefit=sum(1 for b in blobs if b.get("refit")), nline=nline)
    return out, calib, img, blobs


# ============================================================================ main
def main():
    A, cA = pass_a()
    B, cB, img, blobs = pass_b()
    stats = []
    hdr_common = [
        "Source: refs/Lin2026_Innovation_VoR_CC-BY.pdf (Lin et al., The Innovation 7, 101254 (2026), CC BY 4.0),",
        "  PDF page 5 (printed p. 4), Figure 3B. Adapted from [Lin 2026], CC BY 4.0. Machine digitisation.",
        "Axis labels as printed: x 'B (T)'; y 'M (muB / Gd3+)'. Caption: B|| circle lines, B_perp triangle lines.",
        "Pass A = vector marker centres from page.get_drawings(); pass B = 600-dpi raster, white-interior blob centroids.",
        "Pass A calibration (PDF pt): " + cA["ax"].describe("pt") + " | " + cA["ay"].describe("pt"),
        "Pass B calibration (600 dpi px): " + cB["ax"].describe() + " | " + cB["ay"].describe(),
        f"Triangle anchor = inner-outline centroid + {cA['delta']:.3f} pt (fitted to the dotted connecting line).",
        "B_T is the pass-A field; B_T_passB is the field of the matched pass-B marker. Empty = marker hidden in pass B.",
    ]
    for d in ("par", "perp"):
        for T in TEMPS:
            xa, ya = A[(d, T)]
            o = np.argsort(xa); xa, ya = xa[o], ya[o]
            xb = np.full_like(xa, np.nan); yb = np.full_like(xa, np.nan)
            if (d, T) in B:
                bx, by = B[(d, T)]
                for j in range(len(bx)):
                    i = np.argmin(np.abs(xa - bx[j]))
                    if abs(xa[i] - bx[j]) < 0.05:
                        xb[i], yb[i] = bx[j], by[j]
            name = f"Fig3B_{'Bpar' if d == 'par' else 'Bperp'}_{T}K.csv"
            lbl = "B|| (circles)" if d == "par" else "B_perp (triangles)"
            write_csv(os.path.join(OUT, name),
                      hdr_common + [f"Curve: {lbl}, T = {T} K (temperature from the panel's '2 K ... 26 K, dT = 2 K' "
                                    "annotation and the drawing order of the series)."],
                      ["B_T", "B_T_passB", "M_muB_per_Gd_passA", "M_muB_per_Gd_passB", "M_muB_per_Gd_mean"],
                      [xa, xb, ya, yb, mean_ab(ya, yb)])
            st = compare(ya, yb, FS_Y, name)
            st["max_dB_T"] = float(np.nanmax(np.abs(xa - xb))) if np.isfinite(xb).any() else None
            stats.append(st)
    save_stats("Fig3B", dict(curves=stats, delta_pt=cA["delta"], pass_b_blobs=cB["nblobs"],
                             pass_b_dropped=cB["ndrop"], pass_b_refit=cB["nrefit"],
                             pass_b_line_gap_estimates=cB["nline"], full_scale="8 muB/Gd"))
    # ---- overlay: crop of the original render with pass-A (+) and pass-B (x) points
    ov = Image.fromarray(img).convert("RGB")
    dr = ImageDraw.Draw(ov)
    axB, ayB = cB["ax"], cB["ay"]
    for (d, T), (xa, ya) in A.items():
        for x, y in zip(axB.inv(xa), ayB.inv(ya)):
            dr.line([(x - 4, y), (x + 4, y)], fill=(255, 0, 255), width=2)
            dr.line([(x, y - 4), (x, y + 4)], fill=(255, 0, 255), width=2)
    for b in blobs:
        if b.get("ok"):
            x, y = b["cx"], b["cy"]
            colr = (0, 120, 255) if b.get("line") else (0, 200, 0)
            dr.ellipse([x - 2, y - 2, x + 2, y + 2], fill=colr)
    ov.save(os.path.join(CHECK, "Fig3B.png"))
    # zoom of the crowded low-field corner
    x0, y0 = int(axB.inv(-0.05)), int(ayB.inv(3.2))
    x1, y1 = int(axB.inv(2.2)), int(ayB.inv(-0.1))
    z = ov.crop((x0, y0, x1, y1)).resize(((x1 - x0) * 2, (y1 - y0) * 2), Image.NEAREST)
    z.save(os.path.join(CHECK, "Fig3B_zoom_lowfield.png"))
    for s in stats:
        if not s.get("n_A"):
            print(s); continue
        print(s["curve"], s["n_A"], s["n_B"], s["n_both"], "max %.3f rms %.3f" % (s["max_pct_FS"], s["rms_pct_FS"]),
              "dB %.4f" % s["max_dB_T"])
    print("delta", cA["delta"], cA["deltas"])
    print(cA["ax"].describe("pt")); print(cA["ay"].describe("pt"))
    print(cB["ax"].describe()); print(cB["ay"].describe())
    print("blobs", cB["nblobs"], "dropped", cB["ndrop"], "refit", cB["nrefit"], "line-gap estimates", cB["nline"], "A_c", cB["A_c"], "A_t", cB["A_t"], "r_b", cB["r_b"])
    return A, B


if __name__ == "__main__":
    main()
