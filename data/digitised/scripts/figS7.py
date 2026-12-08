"""Fig. S7 of the Lin et al. SI (SI PDF page 5, embedded bitmap xref 15, 797x610 px, 200 ppi on the page):
M(B) at T = 2 K for B|| (pink) and B_perp (blue), left axis; dM/dB (semi-transparent discrete dots), right axis.

Pass A: native embedded bitmap; calibration from its tick marks; binary colour masks; band centre = run mid-point,
        columns where the curve is shallow, rows where it is steep.
Pass B: SI page rendered at 600 dpi (resampled); own tick calibration; soft colour membership; band centre =
        membership-weighted centroid of the run.
The M lines are opaque saturated colours; the dM/dB dots are semi-transparent (lighter / greyer). Pixels of the
other series that touch a run's end mark it as partly hidden (centre = free edge +/- half a clean band width).
The run-selection guide is a smoothed column median of the series' own mask (it only picks runs / scan direction).
dM/dB above 8.2 T (and the isolated B ~ 0 points) are scattered single dots: located as blob centroids.
"""
import os
import sys

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi

sys.path.insert(0, os.path.dirname(__file__))
from digi_common import CHECK, OUT, compare, mean_ab, save_stats, write_csv  # noqa: E402
import si_common as sc  # noqa: E402

XREF, PNO = 15, 4
XV = [0, 1.5, 3, 4.5, 6, 7.5, 9, 10.5, 12, 13.5, 15]
YLV = [8, 7, 6, 5, 4, 3, 2, 1, 0]
YRV = [3, 2.5, 2, 1.5, 1, 0.5, 0]
FS = {"M": 8.0, "dMdB": 3.0}
B_SPARSE = 8.2


def masks(img, soft=False):
    a = img.astype(float)
    R, G, B = a[..., 0], a[..., 1], a[..., 2]
    if soft:
        def memb(c, s):
            return np.clip(1 - np.sqrt((R - c[0]) ** 2 + (G - c[1]) ** 2 + (B - c[2]) ** 2) / s, 0, 1)
        m = dict(Mpar=memb((240, 5, 128), 75), Mperp=memb((5, 20, 180), 75))
        mpar, mperp = m["Mpar"] > 0.5, m["Mperp"] > 0.5
    else:
        mpar = (R > 215) & (G < 60) & (B > 95) & (B < 175)
        mperp = (R < 40) & (G < 60) & (B > 150) & (B - G > 110)
        m = dict(Mpar=None, Mperp=None)
    dpar = (R - G > 50) & (R > 110) & (B > G + 15) & ~mpar & (R < 250)
    dperp = (B - R > 35) & (np.abs(R - G) <= 32) & (B < 215) & ~mperp & (B > 90)
    if soft:   # soft weight for dots: plain membership in the mask, smoothed
        m["dpar"] = ndi.uniform_filter(dpar.astype(float), 3)
        m["dperp"] = ndi.uniform_filter(dperp.astype(float), 3)
    else:
        m["dpar"] = m["dperp"] = None
    return dict(Mpar=mpar, Mperp=mperp, dpar=dpar, dperp=dperp), m


def calibrate(img):
    ft = sc.frame_and_ticks(img)
    def clean(t):
        mx = max(n for c, n in t)
        return [(c, n) for c, n in t if n >= 0.4 * mx]
    ax = sc.axis_from_ticks(clean(ft["bottom"]), XV, "x B(T)")
    ayl = sc.axis_from_ticks(clean(ft["left"]), YLV, "y-left M(muB/Gd)")
    ayr = sc.axis_from_ticks(clean(ft["right"]), YRV, "y-right dM/dB(muB/T)")
    return ax, ayl, ayr, ft


def guide_from_mask(mask, x0, x1, monotone=None):
    xs, ys = [], []
    for x in range(x0, x1):
        yy = np.nonzero(mask[:, x])[0]
        if len(yy):
            xs.append(x); ys.append(np.median(yy))
    xs, ys = np.array(xs, float), np.array(ys, float)
    ys = ndi.median_filter(ys, 9, mode="nearest")
    if monotone == "dec":      # y decreasing with x (M increasing with B)
        ys = np.minimum.accumulate(ys)
    gx = np.arange(xs.min(), xs.max() + 1)
    gy = ndi.uniform_filter1d(np.interp(gx, xs, ys), 15, mode="nearest")
    return gx, gy


def extract(img, soft, scale):
    ax, ayl, ayr, ft = calibrate(img)
    H, W, _ = img.shape
    mk, wt = masks(img, soft)
    excl = np.zeros((H, W), bool)
    x0, x1 = int(ax.inv(10.6)), int(ax.inv(15.2))
    y0, y1 = int(ayl.inv(2.9)), int(ayl.inv(1.45))
    excl[y0:y1, x0:x1] = True                       # legend (light symbols + coloured labels)
    for k in mk:
        mk[k] &= ~excl
    gap, tol = int(round(3 * scale)), 10 * scale
    xl, xr = int(ft["left_line"][1]) + 1, int(ft["right_line"][0])
    out = {}
    # ---------------- M lines
    D = {}
    for d in ("Mpar", "Mperp"):
        gx, gy = guide_from_mask(mk[d], xl, xr, monotone="dec")
        # clean band thickness from flat part (column runs) of M_perp at high field
        if d == "Mperp":
            sel = gx > ax.inv(9.0)
            Ls = []
            for x, y in zip(gx[sel][::3], gy[sel][::3]):
                rr = [r for r in sc._merged(mk[d][:, int(x)], gap) if r[0] - 3 <= y <= r[1] + 3]
                if rr:
                    Ls.append(rr[0][1] - rr[0][0])
            D["M"] = float(np.median(Ls))
    for d in ("Mperp", "Mpar"):
        gx, gy = guide_from_mask(mk[d], xl, xr, monotone="dec")
        occ = (mk["Mperp"] if d == "Mpar" else np.zeros_like(mk[d])) | mk["dpar"] | mk["dperp"]
        smp = sc.trace(mk[d], gx, gy, tol, D=D["M"], occ=occ, gap=gap, weight=wt[d])
        s = np.array([(ax(x), ayl(y), m, h) for x, y, m, h in smp])
        out[d] = s
    # ---------------- dM/dB dense part (0.12 .. 8.2 T)
    for d in ("dpar", "dperp"):
        m = mk[d].copy()
        m[:, : int(ax.inv(0.12))] = False
        m[:, int(ax.inv(B_SPARSE)):] = False
        gx, gy = guide_from_mask(m, int(ax.inv(0.12)), int(ax.inv(B_SPARSE)))
        other = mk["dperp" if d == "dpar" else "dpar"] | mk["Mpar"] | mk["Mperp"]
        # band thickness of the dot chain: column runs in the flat part (B < 1.2 T)
        Ls = []
        for x in range(int(ax.inv(0.3)), int(ax.inv(1.2)), 2):
            y = np.interp(x, gx, gy)
            rr = [r for r in sc._merged(m[:, x], gap) if r[0] - 3 <= y <= r[1] + 3]
            if rr:
                Ls.append(rr[0][1] - rr[0][0])
        D[d] = float(np.median(Ls))
        smp = sc.trace(m, gx, gy, tol, D=D[d], occ=other, gap=gap, weight=wt[d])
        s = np.array([(ax(x), ayr(y), mm, h) for x, y, mm, h in smp])
        out[d] = s
        # sparse dots: blobs above B_SPARSE and the isolated points at B ~ 0
        bl = mk[d].copy()
        bl[:, int(ax.inv(0.15)): int(ax.inv(B_SPARSE))] = False
        bl[int(ayr.inv(-0.02)):, :] = False
        lab, n = ndi.label(bl)
        pts = []
        for j, sl in enumerate(ndi.find_objects(lab)):
            mm = lab[sl] == j + 1
            if mm.sum() < 4 * scale * scale:
                continue
            yy, xx = np.nonzero(mm)
            pts.append((float(ax(xx.mean() + sl[1].start)), float(ayr(yy.mean() + sl[0].start)), int(mm.sum())))
        out[d + "_sparse"] = np.array(sorted(pts))
    return out, dict(ax=ax, ayl=ayl, ayr=ayr, D=D, ft=ft)


def main():
    imgA, _ = sc.native_image(XREF)
    imgB, rectB = sc.rendered_image(PNO, XREF, 600)
    sB = imgB.shape[1] / imgA.shape[1]
    rA, cA = extract(imgA, False, 1.0)
    rB, cB = extract(imgB, True, sB)
    common = [
        "Source: refs/Lin2026_Innovation_SI_CC-BY.pdf (Lin et al., The Innovation 7, 101254 (2026), Supplemental"
        " Information, CC BY 4.0), PDF page 5, Figure S7 (embedded bitmap 797x610 px, xref 15).",
        "Adapted from [Lin 2026], CC BY 4.0. Machine digitisation of a raster figure.",
        "Printed annotations: 'T = 2 K'; 'B_perp = 7.5 T, M_perp = 6.75 muB'; 'B_perp = 1.4 T'. Caption: PPMS;"
        " the right y-axis is dM/dB (discrete dots).",
        "Axis labels as printed: x 'B (T)'; left y 'M (muB Gd)' [sic, read as muB/Gd]; right y 'dM/dB (muB T^-1)'.",
        "Pass A calibration (native px): " + cA["ax"].describe() + " | " + cA["ayl"].describe() + " | "
        + cA["ayr"].describe(),
        "Pass B calibration (600 dpi render px): " + cB["ax"].describe() + " | " + cB["ayl"].describe() + " | "
        + cB["ayr"].describe(),
    ]
    stats, curves = [], {}
    hw_px = 1.6 * abs(cA["ax"].a)
    # ---- M curves
    G = np.round(np.arange(0.0, 14.0001, 0.05), 4)
    for d, lbl in (("Mpar", "B|| (pink)"), ("Mperp", "B_perp (blue)")):
        a, b = rA[d], rB[d]
        ya = sc.on_grid(a[:, 0], a[:, 1], G, max(0.05, hw_px))
        yb = sc.on_grid(b[:, 0], b[:, 1], G, max(0.05, hw_px))
        hid = sc.local_mean(a[:, 0], a[:, 3].astype(float), G, max(0.05, hw_px))
        ok = np.isfinite(ya) | np.isfinite(yb)
        name = f"FigS7_{'Bpar' if d == 'Mpar' else 'Bperp'}_M.csv"
        extra = ["Grid 0-14 T step 0.05 T; values from a local quadratic/linear fit of band-centre samples"
                 " (window +/- 0.05 T). 'hidden_frac_A' > 0: pass-A value used the visible edge of a partly covered line."]
        if d == "Mpar":
            extra.append("Above ~7.5 T the B|| line is almost entirely covered by the B_perp line; only a thin lower edge"
                         " shows, so values there are edge-based (hidden_frac_A ~ 1) and uncertain by ~0.03 muB.")
        write_csv(os.path.join(OUT, name), common + [f"Curve: M(B) at 2 K, {lbl}, left axis."] + extra,
                  ["B_T", "M_muB_per_Gd_passA", "M_muB_per_Gd_passB", "M_muB_per_Gd_mean", "hidden_frac_A"],
                  [G[ok], ya[ok], yb[ok], mean_ab(ya, yb)[ok], np.round(hid[ok], 2)])
        st = compare(ya, yb, FS["M"], name)
        st["B_range_A"] = [float(np.nanmin(np.where(np.isfinite(ya), G, np.nan))),
                           float(np.nanmax(np.where(np.isfinite(ya), G, np.nan)))]
        stats.append(st)
        curves[d] = (G, ya, yb, "l")
    # ---- dM/dB dense
    Gd = np.round(np.arange(0.15, B_SPARSE + 1e-9, 0.05), 4)
    # where the two dot chains cross (B < 4 T) and lie within one dot diameter of each other, the pink dots sit
    # under the blue ones and the colours blend: no reliable pink value there (both passes set to NaN)
    pre = {d: np.vstack([sc.on_grid(r[d][:, 0], r[d][:, 1], Gd, max(0.05, hw_px)) for r in (rA, rB)])
           for d in ("dpar", "dperp")}
    with np.errstate(all="ignore"):
        sep = np.abs(np.nanmean(pre["dpar"], 0) - np.nanmean(pre["dperp"], 0))
    Ddot = cA["D"]["dpar"] * abs(cA["ayr"].a)
    xzone = (sep < Ddot) & (Gd < 4.0)
    for d, lbl in (("dpar", "B|| (pink dots)"), ("dperp", "B_perp (blue dots)")):
        a, b = rA[d], rB[d]
        ya = sc.on_grid(a[:, 0], a[:, 1], Gd, max(0.05, hw_px))
        yb = sc.on_grid(b[:, 0], b[:, 1], Gd, max(0.05, hw_px))
        if d == "dpar":
            ya[xzone] = np.nan
            yb[xzone] = np.nan
        hid = sc.local_mean(a[:, 0], a[:, 3].astype(float), Gd, max(0.05, hw_px))
        ok = np.isfinite(ya) | np.isfinite(yb)
        name = f"FigS7_{'Bpar' if d == 'dpar' else 'Bperp'}_dMdB.csv"
        sa, sb = rA[d + "_sparse"], rB[d + "_sparse"]
        write_csv(os.path.join(OUT, name), common + [
            f"Curve: dM/dB at 2 K, {lbl}, right axis; 0.15-{B_SPARSE} T where the dots form a continuous chain.",
            "Grid step 0.05 T; band centre of the dot chain (local fit, window +/- 0.05 T). The dots are"
            " semi-transparent; where the pink and blue chains or an M line cross (~2-3.3 T) colours blend.",
            f"Scattered single dots (B < 0.15 T and B > {B_SPARSE} T) are in {name.replace('.csv', '_sparse.csv')}."]
            + ([f"Crossing gap: no values for {Gd[xzone].min():.2f}-{Gd[xzone].max():.2f} T, where the pink chain runs"
                f" under the blue one within one dot diameter ({Ddot:.3f} muB/T) and the colours blend."]
               if d == "dpar" and xzone.any() else []),
                  ["B_T", "dMdB_muB_per_T_passA", "dMdB_muB_per_T_passB", "dMdB_muB_per_T_mean", "hidden_frac_A"],
                  [Gd[ok], ya[ok], yb[ok], mean_ab(ya, yb)[ok], np.round(hid[ok], 2)])
        st = compare(ya, yb, FS["dMdB"], name)
        stats.append(st)
        curves[d] = (Gd, ya, yb, "r")
        # sparse: match pass-B blobs to pass-A blobs
        xb_m, yb_m = np.full(len(sa), np.nan), np.full(len(sa), np.nan)
        for j, (x, y, _) in enumerate(sa):
            if len(sb):
                k = np.argmin(np.hypot((sb[:, 0] - x) / 0.1, (sb[:, 1] - y) / 0.05))
                if abs(sb[k, 0] - x) < 0.1 and abs(sb[k, 1] - y) < 0.05:
                    xb_m[j], yb_m[j] = sb[k, 0], sb[k, 1]
        sname = name.replace(".csv", "_sparse.csv")
        write_csv(os.path.join(OUT, sname), common + [
            f"Curve: dM/dB at 2 K, {lbl}: isolated dots (blob centroids; a blob may hold 2-3 overlapping dots).",
            "Dots touching the x axis are clipped by the axis line; values near 0 are uncertain by ~0.03 muB/T."],
                  ["B_T", "B_T_passB", "dMdB_muB_per_T_passA", "dMdB_muB_per_T_passB", "dMdB_muB_per_T_mean"],
                  [sa[:, 0], xb_m, sa[:, 1], yb_m, mean_ab(sa[:, 1], yb_m)])
        st = compare(sa[:, 1], yb_m, FS["dMdB"], sname)
        stats.append(st)
        curves[d + "_sparse"] = (sa[:, 0], sa[:, 1], yb_m, "r")
    save_stats("FigS7", dict(curves=stats, D_native=cA["D"], D_600=cB["D"],
                             full_scale="M 8 muB/Gd; dM/dB 3 muB/T"))
    # ---- overlay on the native image, x3
    f = 3
    ov = Image.fromarray(imgA).resize((imgA.shape[1] * f, imgA.shape[0] * f), Image.NEAREST)
    dr = ImageDraw.Draw(ov)
    ax, ayl, ayr = cA["ax"], cA["ayl"], cA["ayr"]
    for key, (g, ya, yb, side) in curves.items():
        ay = ayl if side == "l" else ayr
        step = 1 if "sparse" in key else 2
        for t, v in list(zip(g, ya))[::step]:
            if np.isfinite(v):
                x, y = (ax.inv(t) + 0.5) * f, (ay.inv(v) + 0.5) * f
                dr.rectangle([x - 1, y - 1, x + 1, y + 1], fill=(0, 220, 0))
        for t, v in list(zip(g, yb))[::(1 if "sparse" in key else 6)]:
            if np.isfinite(v):
                x, y = (ax.inv(t) + 0.5) * f, (ay.inv(v) + 0.5) * f
                dr.ellipse([x - 3, y - 3, x + 3, y + 3], outline=(255, 160, 0))
    ov.save(os.path.join(CHECK, "FigS7.png"))
    x0, x1 = int(ax.inv(-0.2) * f), int(ax.inv(5.0) * f)
    y0, y1 = int(ayl.inv(6.5) * f), int(ayl.inv(0.0) * f) + 10
    ov.crop((x0, y0, x1, y1)).save(os.path.join(CHECK, "FigS7_zoom_lowfield.png"))
    x0, x1 = int(ax.inv(4.5) * f), int(ax.inv(14.5) * f)
    y0, y1 = int(ayl.inv(7.3) * f), int(ayl.inv(5.8) * f)
    ov.crop((x0, y0, x1, y1)).save(os.path.join(CHECK, "FigS7_zoom_saturation.png"))
    for s in stats:
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in s.items()})
    print("D", cA["D"], cB["D"])
    print(cA["ax"].describe(), cA["ayl"].describe(), cA["ayr"].describe(), sep="\n")
    print(cB["ax"].describe(), cB["ayl"].describe(), cB["ayr"].describe(), sep="\n")


if __name__ == "__main__":
    main()
