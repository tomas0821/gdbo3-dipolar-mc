"""VoR Fig. 4B (Lin et al. 2026, PDF page 6): -Delta S_mag(T, Bi, Bf) vs T for Bf = 3.5 T, Bi = 0, 2, 3, 4, 5, 6 T.

Twin y axes: left 'J mol^-1 K^-1' (used for the values), right 'J Kg^-1 K^-1' (calibrated only as a check).
Pass A (vector): ring-marker paths (12-item fills) per colour; centre = bbox centre; series colour -> Bi from the
legend (legend markers stacked top to bottom 0, 2, 3, 4, 5, 6 T). Pass B (600-dpi raster, independent
calibration): pure-white marker interiors located as blobs, series from the colour of the surrounding ring;
partly hidden markers (blob area < 80% of a clean interior) are dropped. Run: python3 fig4B.py
"""
import os
import sys

import fitz
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi

sys.path.insert(0, os.path.dirname(__file__))
from digi_common import CHECK, OUT, Axis, compare, mean_ab, write_csv  # noqa: E402
from fig4_common import S600, black_rects, drawings, markers, raster_axes, render, save_stats4, vector_axes  # noqa: E402

REGION = fitz.Rect(212, 45, 392, 190)
CLIP = fitz.Rect(212, 45, 392, 190)
XL = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
YL = [0, 2, 4, 6]
YR = [0, 8, 16, 24]
SERIES = [(0, (0.0, 0.278, 0.451)), (2, (0.008, 0.408, 0.686)), (3, (0.0, 0.635, 1.0)),
          (4, (0.416, 0.761, 0.988)), (5, (0.51, 0.835, 1.0)), (6, (0.6, 0.965, 1.0))]
FS = 6.0


def legend_check(dr):
    """Legend ring markers (x ~ 248.5 pt, y 95-142 pt), top to bottom -> must follow the SERIES order."""
    leg = []
    for Bi, col in SERIES:
        m = markers(dr, col, 12, fitz.Rect(240, 90, 256, 145))
        assert len(m) == 1, (Bi, m)
        leg.append((m[0, 2], Bi))
    assert [b for _, b in sorted(leg)] == [b for b, _ in SERIES], leg
    return leg


def pass_a(dr):
    ax, ay, frame = vector_axes(dr, REGION, XL, YL)
    _, ayR, _ = vector_axes(dr, REGION, XL, YR, left_side=False)
    legend_check(dr)
    res = {}
    for Bi, col in SERIES:
        m = markers(dr, col, 12, frame)
        keep = ~((m[:, 1] < 252) & (m[:, 2] > 90) & (m[:, 2] < 145))     # drop the legend marker
        m = m[keep]
        o = np.argsort(m[:, 1])
        res[Bi] = (ax(m[o, 1]), ay(m[o, 2]), ayR(m[o, 2]))
    return res, ax, ay, ayR, frame


def pass_b():
    img = render(CLIP)
    axB, ayB, frameB = raster_axes(img, XL, YL)
    a = img.astype(int)
    white = (a[:, :, 0] == 255) & (a[:, :, 1] == 255) & (a[:, :, 2] == 255)
    fx0, fy0, fx1, fy1 = frameB
    inside = np.zeros_like(white)
    inside[fy0 + 1:fy1, fx0 + 1:fx1] = True
    white &= inside
    lab, n = ndi.label(white)
    blobs = []
    for j, sl in enumerate(ndi.find_objects(lab)):
        mm = lab[sl] == j + 1
        area = int(mm.sum())
        if area < 40 or area > 600:
            continue
        yy, xx = np.nonzero(mm)
        h, w = mm.shape
        blobs.append(dict(cx=xx.mean() + sl[1].start, cy=yy.mean() + sl[0].start, area=area, fill=area / (h * w),
                          h=h, w=w))
    A0 = np.median([b["area"] for b in blobs if b["fill"] > 0.7])
    r_in = np.sqrt(A0 / np.pi)
    pal = np.array([c for _, c in SERIES]) * 255
    out = {Bi: [] for Bi, _ in SERIES}
    H, W = white.shape
    for b in blobs:
        if b["area"] < 0.8 * A0 or b["fill"] < 0.7 or abs(b["h"] - b["w"]) > 2:
            b["ok"] = False
            continue
        yy, xx = np.mgrid[int(b["cy"] - r_in - 4): int(b["cy"] + r_in + 5), int(b["cx"] - r_in - 4): int(b["cx"] + r_in + 5)]
        rr = np.hypot(xx - b["cx"], yy - b["cy"])
        sel = (rr >= r_in + 0.5) & (rr <= r_in + 2.5) & (yy >= 0) & (yy < H) & (xx >= 0) & (xx < W)
        cols = a[yy[sel], xx[sel]]
        d = ((cols[:, None, :] - pal[None]) ** 2).sum(-1)
        best, good = d.argmin(1), d.min(1) < 30 ** 2
        if good.sum() < 8:
            b["ok"] = False
            continue
        k = np.bincount(best[good], minlength=len(SERIES)).argmax()
        frac = np.mean(best[good] == k)
        if frac < 0.6:
            b["ok"] = False
            continue
        b.update(ok=True, Bi=SERIES[k][0], frac=frac)
        out[SERIES[k][0]].append((float(axB(b["cx"])), float(ayB(b["cy"]))))
    for k in out:
        out[k] = np.array(sorted(out[k])) if out[k] else np.zeros((0, 2))
    return out, axB, ayB, img, blobs, A0


def main():
    dr = drawings()
    A, axA, ayA, ayR, frameA = pass_a(dr)
    B, axB, ayB, img, blobs, A0 = pass_b()
    ratio = ayR.a / ayA.a
    stats, files = [], []
    for Bi, col in SERIES:
        TA, SA, SR = A[Bi]
        TBm = np.full_like(TA, np.nan); SB = np.full_like(TA, np.nan)
        for t, s in B[Bi]:
            d = np.hypot((TA - t) / 0.6, (SA - s) / 6.0)
            i = int(np.argmin(d))
            if abs(TA[i] - t) < 0.003 and abs(SA[i] - s) < 0.03 and not np.isfinite(TBm[i]):
                TBm[i], SB[i] = t, s
        fname = f"Fig4B_dS_Bi{Bi}T.csv"
        hdr = [
            "Source: refs/Lin2026_Innovation_VoR_CC-BY.pdf (Lin et al., The Innovation 7, 101254 (2026), CC BY 4.0),",
            "  PDF page 6 (printed p. 5), Figure 4B. Adapted from [Lin 2026], CC BY 4.0. Machine digitisation.",
            "Axis labels as printed: x 'T (K)'; left y '-DeltaS_mag(T, B_i, B_f) (J mol^-1 K^-1)'; right y '-DeltaS_mag (J Kg^-1 K^-1)'.",
            "Panel text: 'B_perp', 'B_f = 3.5 T', 'B_i =' legend 0 T, 2 T, 3 T, 4 T, 5 T, 6 T (open circles, dark navy -> light cyan).",
            "Caption: '(B) Magnetic entropy changes result in -DeltaS_mag vs. T of GdBO3 under final field of 3.5 T.'",
            f"Curve: B_i = {Bi} T (fill colour {col} in the PDF; legend position {SERIES.index((Bi, col)) + 1} of 6 from the top).",
            "Values in J mol^-1 K^-1 from the LEFT axis. Right-axis calibration (check only): "
            f"1 J mol^-1 K^-1 = {ratio:.4f} J kg^-1 K^-1 on the plot (1000/216.06 g mol^-1 = 4.6283).",
            "Pass A = vector ring-marker centres; pass B = 600-dpi raster, centroid of the white marker interior, series from ring colour.",
            "Pass A calibration (PDF pt): " + axA.describe("pt") + " | " + ayA.describe("pt") + " | right " + ayR.describe("pt"),
            "Pass B calibration (600 dpi px): " + axB.describe() + " | " + ayB.describe(),
            "One row per plotted marker. Empty pass B = marker partly hidden by another series (crossings, T < 0.25 K bundle).",
            "Values below 0 are not shown in the panel (y axis starts at 0): the 3 T curve leaves the frame at T ~ 0.55 K.",
        ]
        write_csv(os.path.join(OUT, fname), hdr,
                  ["T_K", "T_K_passB", "minus_dS_Jmol-1K-1_passA", "minus_dS_Jmol-1K-1_passB", "minus_dS_Jmol-1K-1_mean"],
                  [TA, TBm, SA, SB, mean_ab(SA, SB)])
        st = compare(SA, SB, FS, fname)
        st["max_dT_K"] = float(np.nanmax(np.abs(TA - TBm))) if np.isfinite(TBm).any() else None
        stats.append(st)
        files.append((fname, len(TA)))
        print(fname, len(TA), st.get("n_both"), st.get("max_pct_FS"), st.get("rms_pct_FS"), st["max_dT_K"],
              "max S %.3f at T %.3f" % (SA.max(), TA[np.argmax(SA)]))
    print(axA.describe("pt")); print(ayA.describe("pt")); print(ayR.describe("pt")); print("ratio", ratio)
    print(axB.describe()); print(ayB.describe()); print("A0", A0, "blobs", len(blobs), "ok", sum(b.get("ok", False) for b in blobs))
    save_stats4("Fig4B", dict(curves=stats, full_scale="6 J mol^-1 K^-1", files=files, right_left_ratio=ratio,
                              calib_A=[axA.describe("pt"), ayA.describe("pt"), ayR.describe("pt")],
                              calib_B=[axB.describe(), ayB.describe()], overlay="check/Fig4B.png"))
    fade = (0.5 * img.astype(float) + 0.5 * 255).astype(np.uint8)
    ov = Image.fromarray(fade).convert("RGB")
    drw = ImageDraw.Draw(ov)
    for Bi, _ in SERIES:
        TA, SA, _ = A[Bi]
        for x, y in zip(axB.inv(TA), ayB.inv(SA)):
            drw.line([(x - 5, y), (x + 5, y)], fill=(255, 0, 255), width=2)
            drw.line([(x, y - 5), (x, y + 5)], fill=(255, 0, 255), width=2)
        for t, s in B[Bi]:
            x, y = axB.inv(t), ayB.inv(s)
            drw.ellipse([x - 2, y - 2, x + 2, y + 2], fill=(0, 160, 0))
            drw.text((x + 6, y - 14), str(Bi), fill=(0, 0, 0))
    ov.save(os.path.join(CHECK, "Fig4B.png"))


if __name__ == "__main__":
    main()
