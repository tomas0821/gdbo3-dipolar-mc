"""Fig. S10 of the Lin et al. SI (SI PDF page 6, embedded bitmap xref 20, 846x637 px, JPEG):
magnetic entropy S_mag(T) at B = 0, 0.5, 1, 1.5, 2, 2.5, 3, 5, 7, 9 T (open circles + thin lines, one legend colour
each). Left axis S_mag (J mole^-1 K^-1), right axis S_mag (J Kg^-1 K^-1); only the left axis is used.

Markers are well separated above ~2 K, so this panel is digitised as marker (ring) centres, not on a grid:
Pass A: native bitmap (JPEG as embedded); own tick calibration; legend colours; binary colour masks (plain
        nearest-colour classifier incl. white: the 3 T blue is almost exactly a 70% tint of the 0.5 T navy); fixed-radius ring detector (si_series.ring_centres) per series. A ring may be partly covered by
        series drawn later (legend order = drawing order); covered arc counts towards s_any, not s_own.
Pass B: SI page rendered at 600 dpi (resampled ~3.0x); own tick calibration, own legend colours and own marker
        radius; same classifier and detector with the radius and its tolerance scaled.
Detector thresholds: own-colour ring coverage >= 0.40 and own-or-covering coverage >= 0.65 (JPEG chroma noise
removes up to ~30% of a clean ring's pixels).
A detection is dropped if, at its centre, another series' colour covers more of the ring than its own (similar
colours: 0.5T/3T, 1T/1.5T, 7T/9T). Off-curve detections (residual > max(3 MAD, 0.25 J/mol K) from a local linear fit, +/- 0.2 K) are dropped.
Then only the longest run of detections with S non-decreasing in T (tolerance 0.15 J/mol K) is kept: the plotted
S_mag(T) is a cumulative integral of C/T, so a detection breaking monotonicity is a marker of another series.
Series colours: legend symbols first, then re-estimated from each series' isolated markers above 2.6 K (two-stage).
Pass-B centres are matched to pass-A centres (nearest in T within half a marker radius, |dS| < one radius).
Where markers overlap (dense low-T chains) the detections are points on the chain centre line, not single markers.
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

XREF, PNO = 20, 5
FIELDS = ["0", "0.5", "1", "1.5", "2", "2.5", "3", "5", "7", "9"]
FS = 18.0
STATS_JSON = os.path.join(os.path.dirname(__file__), "_stats_figS9_S10_S12.json")
LEG_X, LEG_Y0, LEG_DY = 761.5, 257.7, 29.65      # legend marker centres, native px
R_LN8 = 8.314462618 * np.log(8)


def legend_palette(img, scale):
    pal = []
    for i in range(len(FIELDS)):
        x, y = LEG_X * scale, (LEG_Y0 + i * LEG_DY) * scale
        r = int(round(6.5 * scale))
        sub = img[int(y) - r: int(y) + r + 1, int(x) - r: int(x) + r + 1].reshape(-1, 3).astype(int)
        sel = (sub.max(1) < 225) | (sub.max(1) - sub.min(1) > 45)
        s = sub[sel]
        d = np.sqrt(((255 - s) ** 2).sum(1))
        pal.append(tuple(np.median(s[d >= np.percentile(d, 70)], 0)))
    return pal


def monotone_keep(t, s, tol=0.15):
    """Longest subsequence (in T order) with S non-decreasing within tol. The plotted S_mag(T) is a cumulative
    integral of C/T >= 0, so a detection that breaks monotonicity is a marker of another series."""
    n = len(t)
    if n == 0:
        return np.zeros(0, bool)
    best = np.ones(n, int); prev = -np.ones(n, int)
    for i in range(n):
        for j in range(i):
            if s[j] <= s[i] + tol and best[j] + 1 > best[i]:
                best[i], prev[i] = best[j] + 1, j
    keep = np.zeros(n, bool)
    i = int(np.argmax(best))
    while i >= 0:
        keep[i] = True; i = prev[i]
    return keep


def extract(img, scale, soft):
    ft = sc.frame_and_ticks(img)
    ax = ss.major_axis(ft["bottom"], 0.0, 1.0, "x T(K)")
    ay = ss.major_axis(ft["left"], 18.0, -6.0, "y-left S_mag(J/mol K)")
    ayr = ss.major_axis(ft["right"], 75.0, -25.0, "y-right S_mag(J/kg K)")
    H, W, _ = img.shape
    pal = legend_palette(img, scale)
    tol = 60                       # JPEG chroma noise: wide tolerance; nearest reference colour (incl. white) wins
    # marker radius from the 0.5 T legend marker (dark, isolated): mean distance of its pixels from their centroid
    leg = np.zeros((H, W), bool)
    cx, cy = LEG_X * scale, (LEG_Y0 + LEG_DY) * scale
    leg[int(cy - 8 * scale): int(cy + 8 * scale), int(cx - 7 * scale): int(cx + 7 * scale)] = True
    mleg, _, _, _ = ss.series_masks(img, pal, tol, [0.5] * 10, leg, mode="nearest")
    yy, xx = np.nonzero(mleg[1])
    r_mid = float(np.mean(np.hypot(xx - xx.mean(), yy - yy.mean())))
    m = int(round(2 * scale))
    region = np.zeros((H, W), bool)
    region[ft["top"][1] + m: ft["bot"][0] - m, ft["left_line"][1] + m: ft["right_line"][0] - m] = True
    region[: int(ay.inv(16.7)), :] = False                                   # R ln 8 dotted line
    region[: int(ay.inv(15.0)), : int(ax.inv(1.35))] = False                 # 'Rln(8)' label
    nms = int(round(0.8 * r_mid))
    ang = np.linspace(0, 2 * np.pi, 48, endpoint=False)

    def cover(mk, x, y):
        n = 0
        for t in ang:
            hit = False
            for dr in (-0.5 * scale, 0.0, 0.5 * scale):
                xx = int(round(x + (r_mid + dr) * np.cos(t))); yy = int(round(y + (r_mid + dr) * np.sin(t)))
                if 0 <= yy < H and 0 <= xx < W and mk[yy, xx]:
                    hit = True
            n += hit
        return n / len(ang)

    def detect(pal):
        masks, wts, lab, alp = ss.series_masks(img, pal, tol, [0.5] * 10, region, mode="nearest")
        out = {}
        for k, B in enumerate(FIELDS):
            later = np.zeros_like(region)
            for j in range(k + 1, len(FIELDS)):
                later |= masks[j]
            own = masks[k].astype(float)
            anyc = np.maximum(own, later.astype(float))
            out[B], _, _ = ss.ring_centres(own, anyc, r_mid, 0.4, 0.65, nms, dr_tol=0.5 * scale)
        # one marker belongs to one series: drop a detection if, at its centre, the ring of another series' colour
        # is better covered than its own (similar colours: 0.5T/3T blues, 1T/1.5T greys, 7T/9T yellows)
        ndrop = 0
        for k, B in enumerate(FIELDS):
            keep = np.ones(len(out[B]), bool)
            for i, (x, y, s1, _) in enumerate(out[B]):
                own_c = cover(masks[k], x, y)
                if max(cover(masks[j], x, y) for j in range(len(FIELDS)) if j != k) > own_c:
                    keep[i] = False
            ndrop += int((~keep).sum())
            out[B] = out[B][keep]
        return out, ndrop

    # stage 1: legend colours. Stage 2: each series' colour re-estimated from its own isolated markers at T > 2.6 K
    # (no detection of another series within 4 r): median of the ring pixels' darker half (all pixels on the ring,
    # not only the ones already classified, so the estimate is not tied to the legend sample). JPEG chroma
    # subsampling makes the plotted rings bluer/greyer than the small legend symbols.
    out, nd1 = detect(pal)
    pal2 = []
    allpts = [(B, p) for B in FIELDS for p in out[B]]
    for k, B in enumerate(FIELDS):
        px = []
        for x, y, s1, _ in out[B]:
            if ax(x) < 2.6:
                continue
            if any(B2 != B and np.hypot(p[0] - x, p[1] - y) < 4 * r_mid for B2, p in allpts):
                continue
            for t in ang:
                xx = int(round(x + r_mid * np.cos(t))); yy = int(round(y + r_mid * np.sin(t)))
                px.append(img[yy, xx].astype(int))
        if len(px) >= 48:
            px = np.array(px); d = np.sqrt(((255 - px) ** 2).sum(1))
            pal2.append(tuple(np.median(px[d >= np.median(d)], 0)))
        else:
            pal2.append(pal[k])
    out, ndrop = detect(pal2)
    pal_leg, pal = pal, pal2
    for B in FIELDS:
        pts = out[B]
        out[B] = np.array([(ax(x), ay(y), s1, s2) for x, y, s1, s2 in pts]) if len(pts) else np.zeros((0, 4))
    print("cross-series duplicates dropped:", ndrop)
    return out, dict(ax=ax, ay=ay, ayr=ayr, pal=pal, pal_leg=pal_leg, r_mid=r_mid, ft=ft)


def main():
    imgA, _ = sc.native_image(XREF)
    imgB, rectB = sc.rendered_image(PNO, XREF, 600)
    sB = imgB.shape[1] / imgA.shape[1]
    rA, cA = extract(imgA, 1.0, False)
    rB, cB = extract(imgB, sB, True)
    rT = cA["r_mid"] * abs(cA["ax"].a)          # marker radius in K
    rS = cA["r_mid"] * abs(cA["ay"].a)          # ... and in J/mol K
    pal_txt = lambda p: "; ".join(f"{b} T=({int(c[0])},{int(c[1])},{int(c[2])})" for b, c in zip(FIELDS, p))
    common = [
        "Source: refs/Lin2026_Innovation_SI_CC-BY.pdf (Lin et al., The Innovation 7, 101254 (2026), Supplemental"
        " Information, CC BY 4.0), PDF page 6, Figure S10 (embedded bitmap 846x637 px, xref 20, JPEG).",
        "Adapted from [Lin 2026], CC BY 4.0. Machine digitisation of a raster figure.",
        "Caption as printed: 'The magnetic entropy of GdBO3.' Legend: 0T, 0.5T, 1T, 1.5T, 2T, 2.5T, 3T, 5T, 7T, 9T."
        " Printed annotation: 'Rln(8)' (dotted line). Main text: S_mag = integral of C_mag/T dT from 0.1 K, B_perp.",
        "Axis labels as printed: x 'T (K)'; left y 'S_mag (J mole^-1 K^-1)'; right y 'S_mag (J Kg^-1 K^-1)'."
        " Values are on the LEFT axis (J per mole of GdBO3 = per mole Gd, per K).",
        "Pass A calibration (native px): " + cA["ax"].describe() + " | " + cA["ay"].describe(),
        "Pass B calibration (600 dpi render px): " + cB["ax"].describe() + " | " + cB["ay"].describe(),
        "Right-axis ticks (not used; pass A): " + cA["ayr"].describe() + ". Implied conversion (J/kg K) / (J/mol K) ="
        f" {abs(cA['ay'].a / cA['ayr'].a) * 1000:.1f} g/mol (GdBO3 formula mass 216.06 g/mol).",
        "Series colours: legend symbols pass A: " + pal_txt(cA["pal_leg"]) + "; pass B: " + pal_txt(cB["pal_leg"])
        + ". Re-estimated from each series' isolated plotted markers at T > 2.6 K (used for classification) pass A: "
        + pal_txt(cA["pal"]) + "; pass B: " + pal_txt(cB["pal"]) + ".",
        f"Marker ring radius (legend): pass A {cA['r_mid']:.2f} px = {rT:.3f} K = {rS:.3f} J/mol K; pass B"
        f" {cB['r_mid']:.2f} px.",
        "Method: plain nearest-colour classification (palette + white, tol 60 RGB; the 3T blue is ~ a 70% tint of the"
        " 0.5T navy, so mixing-segment rules fail); fixed-radius ring detector (own-colour ring cover >= 0.40, own-or-"
        "covering >= 0.65); a detection is dropped if another series' colour covers more of the ring at that centre, if"
        " it lies > max(3 MAD, 0.25 J/mol K) off a local linear fit (+/- 0.2 K), or if it breaks the monotone"
        " (non-decreasing within 0.15 J/mol K) sequence in T - S_mag is a cumulative integral of C/T.",
        "Rows = detected ring centres of this series (pass A), with the matched pass-B centre. Where markers overlap"
        " (dense chains at low T) a row is a point on the chain centre line, not necessarily one measured point.",
        "Ambiguity: 1T (dark grey) and 1.5T (grey-brown) differ by only ~40 RGB units, and 7T (yellow) / 9T (olive)"
        " by ~40; assignment is by nearest legend colour. Below ~0.6 K all curves pile up near S = 0-3 and markers"
        " of earlier-drawn series (legend order = drawing order; 9T on top) are partly hidden.",
    ]
    stats, curves = [], {}
    allrows = {}
    for B in FIELDS:
        a, b = rA[B], rB[B]
        if len(a):
            a = a[np.argsort(a[:, 0])]
            a = a[ss.clean_samples(a[:, 0], a[:, 1], 0.2, floor=0.25)]
            a = a[monotone_keep(a[:, 0], a[:, 1])]
        if len(b):
            b = b[np.argsort(b[:, 0])]
            b = b[ss.clean_samples(b[:, 0], b[:, 1], 0.2, floor=0.25)]
            b = b[monotone_keep(b[:, 0], b[:, 1])]
        xb = np.full(len(a), np.nan); yb = np.full(len(a), np.nan)
        for i in range(len(a)):
            if not len(b):
                break
            j = np.argmin(np.hypot((b[:, 0] - a[i, 0]) / rT, (b[:, 1] - a[i, 1]) / rS))
            if abs(b[j, 0] - a[i, 0]) < 0.5 * rT and abs(b[j, 1] - a[i, 1]) < rS:
                xb[i], yb[i] = b[j, 0], b[j, 1]
        name = f"FigS10_S_{B.replace('.', 'p')}T.csv"
        write_csv(os.path.join(OUT, name), common + [f"Curve: S_mag(T) at B = {B} T (legend colour)."],
                  ["T_K", "T_K_passB", "S_J_per_molK_passA", "S_J_per_molK_passB", "S_J_per_molK_mean",
                   "ring_cover_A"],
                  [a[:, 0], xb, a[:, 1], yb, mean_ab(a[:, 1], yb), np.round(a[:, 2], 2)])
        st = compare(a[:, 1], yb, FS, name)
        st["max_dT_K"] = float(np.nanmax(np.abs(a[:, 0] - xb))) if np.isfinite(xb).any() else None
        stats.append(st)
        curves[B] = (a, b)
        allrows[B] = (a[:, 0], mean_ab(a[:, 1], yb))
    allst = json.load(open(STATS_JSON)) if os.path.exists(STATS_JSON) else {}
    allst["FigS10"] = dict(curves=stats, r_native=cA["r_mid"], r_600=cB["r_mid"], full_scale="18 J/mol K")
    json.dump(allst, open(STATS_JSON, "w"), indent=1)
    # ---- overlay (native x3): pass A = small black cross, pass B = magenta dot
    f = 3
    ov = Image.fromarray(imgA).resize((imgA.shape[1] * f, imgA.shape[0] * f), Image.NEAREST)
    dr = ImageDraw.Draw(ov)
    ax, ay = cA["ax"], cA["ay"]
    for B, (a, b) in curves.items():
        for t, v in a[:, :2]:
            x, y = (ax.inv(t) + 0.5) * f, (ay.inv(v) + 0.5) * f
            dr.line([(x - 3, y), (x + 3, y)], fill=(0, 0, 0)); dr.line([(x, y - 3), (x, y + 3)], fill=(0, 0, 0))
        for t, v in b[:, :2]:
            x, y = (ax.inv(t) + 0.5) * f, (ay.inv(v) + 0.5) * f
            dr.rectangle([x - 1, y - 1, x + 1, y + 1], fill=(255, 0, 255))
    ov.save(os.path.join(CHECK, "FigS10.png"))
    for nm, (t0, t1, s0, s1) in {"lowT": (0.0, 2.2, -0.3, 13.5), "highT": (1.8, 5.05, 8.5, 16.5)}.items():
        x0, x1 = int(ax.inv(t0) * f), int(ax.inv(t1) * f)
        y0, y1 = int(ay.inv(s1) * f), int(ay.inv(s0) * f)
        ov.crop((x0, y0, x1, y1)).save(os.path.join(CHECK, f"FigS10_zoom_{nm}.png"))
    for s in stats:
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in s.items()})
    for B, (t, s) in allrows.items():
        print(B, "n", len(t), "T range", t.min().round(3) if len(t) else None, t.max().round(3) if len(t) else None,
              "S at max T", s[-1].round(3) if len(s) else None)
    print("r", cA["r_mid"], cB["r_mid"])
    print(cA["ax"].describe(), cA["ay"].describe(), cA["ayr"].describe(), sep="\n")
    print(cB["ax"].describe(), cB["ay"].describe(), sep="\n")
    print(cA["pal"]); print(cB["pal"])


if __name__ == "__main__":
    main()
