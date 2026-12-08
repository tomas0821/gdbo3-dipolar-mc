"""VoR Fig. 4D, 4E, 4F, 4G (Lin et al. 2026, PDF page 6): ADR sample temperature T(B) during B_perp sweeps.

4D: sweep up (red filled squares), 4E: sweep down (blue open circles), 4F: zoom near Bc1, 4G: zoom near Bc3
(+ the three dark-red stars). No per-curve (Bi, Ti) labels are printed in these panels, so every curve is
named by its index in order of its starting temperature (4D/4E: first point in sweep direction) or of its
minimum temperature (4F/4G: the curves enter the zoom window through its edges), plus its first point.
See fig4_common.py for the two passes. Run: python3 fig4.py  (writes CSVs, overlays, _stats_fig4.json).
"""
import os
import sys

import fitz
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(__file__))
from digi_common import CHECK, OUT, compare, mean_ab, write_csv  # noqa: E402
from fig4_common import (S600, adaptive_window, colour_mask, drawings, fmt_num, markers, on_grid, raster_axes, render,  # noqa: E402
                         save_stats4, split_series, trace_band, vector_axes)

BLUE = (0.012, 0.635, 0.996)
RED = (0.984, 0.243, 0.22)
STAR = (0.635, 0.0, 0.0)

PANELS = {
    "D": dict(region=fitz.Rect(40, 190, 205, 312), clip=fitz.Rect(40, 190, 205, 312),
              xl=list(range(8)), yl=[0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0], colour=RED, nitems=1, kind="red",
              direction=+1, step=0.02, hw=0.02, sweep="B_perp sweep up (arrow pointing to +B)",
              marker="filled red squares (1.05 pt)", xlab="'B (T)'", ylab="'T (K)'"),
    "E": dict(region=fitz.Rect(220, 190, 385, 312), clip=fitz.Rect(220, 190, 385, 312),
              xl=list(range(8)), yl=[0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0], colour=BLUE, nitems=12, kind="blue",
              direction=-1, step=0.02, hw=0.02, sweep="B_perp sweep down (arrow pointing to -B)",
              marker="open blue circles (1.2 pt)", xlab="'B (T)'", ylab="'T (K)'"),
    "F": dict(region=fitz.Rect(405, 190, 575, 312), clip=fitz.Rect(405, 190, 575, 312),
              xl=[0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6], yl=[0.20, 0.25, 0.30, 0.35, 0.40], colour=BLUE, nitems=12,
              kind="blue", direction=-1, step=0.005, hw=0.01, sweep="B_perp sweep down (printed in panel)",
              marker="open blue circles (1.76 pt)", xlab="'B (T)'", ylab="'T (K)'"),
    "G": dict(region=fitz.Rect(40, 325, 205, 450), clip=fitz.Rect(40, 325, 205, 450),
              xl=[3.0, 3.5, 4.0, 4.5, 5.0], yl=[0.03, 0.06, 0.09, 0.12, 0.15, 0.18], colour=BLUE, nitems=12,
              kind="blue", direction=-1, step=0.005, hw=0.01, sweep="B_perp sweep down (printed in panel)",
              marker="open blue circles (1.74 pt)", xlab="'B (T)' (label cut by panel H layout; ticks 3.0-5.0)",
              ylab="'T (K)'"),
}
FS = {"D": 3.0, "E": 3.0, "F": 0.2, "G": 0.16}
ZOOMS = {"D": [(0.15, 2.2, 0.1, 0.8), (2.5, 4.5, 0.1, 1.4)], "E": [(0.15, 2.4, 0.15, 1.3), (2.8, 4.8, 0.0, 0.8), (6.0, 7.05, 1.4, 2.8)],
         "F": [(0.95, 1.25, 0.2, 0.26)], "G": [(3.6, 4.5, 0.04, 0.075)]}


def pass_a(dr, P):
    ax, ay, frame = vector_axes(dr, P["region"], P["xl"], P["yl"])
    m = markers(dr, P["colour"], P["nitems"], frame)
    segs = split_series(m, P["direction"])
    curves = []
    for s in segs:
        B = ax(m[s, 1]); T = ay(m[s, 2])
        curves.append(dict(B=B, T=T, n=len(s), idx0=int(m[s[0], 0]), w=float(np.median(m[s, 3]))))
    return curves, ax, ay, frame


def stars_a(dr, ax, ay, frame):
    out = []
    for g in dr:
        if g["type"] == "f" and g.get("fill") and tuple(round(c, 3) for c in g["fill"]) == STAR \
                and frame.contains(g["rect"]) and len(g["items"]) == 10:
            v = np.array([it[1] for it in g["items"]] + [g["items"][-1][2]])[:10]
            cx, cy = v[:, 0].mean(), v[:, 1].mean()      # centroid of the 10 vertices = star centre
            out.append((float(ax(cx)), float(ay(cy))))
    return sorted(out, key=lambda t: (t[1], t[0]))


def main():
    dr = drawings()
    all_stats = {}
    rows_readme = []
    Ecurves = None
    for name, P in PANELS.items():
        curves, axA, ayA, frameA = pass_a(dr, P)
        img = render(P["clip"])
        axB, ayB, frameB = raster_axes(img, P["xl"], P["yl"])
        mask, occ = colour_mask(img, P["kind"])
        D = P_w = np.median([c["w"] for c in curves]) * S600
        # pass B: trace every curve
        for c in curves:
            gx = axB.inv(c["B"]); gy = ayB.inv(c["T"])
            smp = trace_band(mask, occ, gx, gy, D, frame=frameB)
            c["sB"] = smp
            c["Bb"] = axB(smp[:, 0]) if len(smp) else np.array([])
            c["Tb"] = ayB(smp[:, 1]) if len(smp) else np.array([])
        # ordering
        if name in ("D", "E"):
            order = sorted(range(len(curves)), key=lambda k: curves[k]["T"][0])
        else:
            order = sorted(range(len(curves)), key=lambda k: curves[k]["T"].min())
        stats = []
        files = []
        # near-coincident curves inside the panel (pass-A markers): RMS dT < 3 mK over a common range >= 1 T (D/E)
        # or >= 0.5 T (F/G)
        dup = {k: [] for k in range(len(curves))}
        for i in range(len(curves)):
            for j in range(i + 1, len(curves)):
                ci, cj = curves[i], curves[j]
                lo, hi = max(ci["B"].min(), cj["B"].min()), min(ci["B"].max(), cj["B"].max())
                if hi - lo < (1.0 if name in ("D", "E") else 0.5):
                    continue
                oj = np.argsort(cj["B"])
                sel = (ci["B"] > lo) & (ci["B"] < hi)
                d = ci["T"][sel] - np.interp(ci["B"][sel], cj["B"][oj], cj["T"][oj])
                rms = float(np.sqrt(np.mean(d ** 2)))
                if rms < 0.003:
                    dup[i].append((j, rms, lo, hi)); dup[j].append((i, rms, lo, hi))
        rank_of = {k: r for r, k in enumerate(order)}
        for rank, k in enumerate(order):
            c = curves[k]
            st = P["step"]
            g0 = np.ceil((c["B"].min() - 1e-9) / st) * st
            g1 = np.floor((c["B"].max() + 1e-9) / st) * st
            grid = np.round(np.arange(g0, g1 + st / 2, st), 6)
            hwg = adaptive_window(c["B"], grid, P["hw"])
            TA = on_grid(c["B"], c["T"], grid, hwg)
            TB = on_grid(c["Bb"], c["Tb"], grid, hwg) if len(c["Bb"]) else np.full(len(grid), np.nan)
            Bs, Ts = c["B"][0], c["T"][0]
            imin = int(np.argmin(c["T"]))
            if name in ("D", "E"):
                fname = f"Fig4{name}_c{rank + 1:02d}_Bi{fmt_num(Bs)}_Ti{fmt_num(Ts)}K.csv"
            else:
                fname = f"Fig4{name}_c{rank + 1:02d}_Tmin{fmt_num(c['T'].min(), 3)}K.csv"
            match = ""
            if name in ("F", "G") and Ecurves is not None:
                best = None
                for j, e in enumerate(Ecurves):
                    lo, hi = max(c["B"].min(), e["B"].min()), min(c["B"].max(), e["B"].max())
                    if hi - lo < 0.2:
                        continue
                    o = np.argsort(e["B"])
                    sel = (c["B"] > lo) & (c["B"] < hi)
                    d = c["T"][sel] - np.interp(c["B"][sel], e["B"][o], e["T"][o])
                    rms = float(np.sqrt(np.mean(d ** 2)))
                    if best is None or rms < best[1]:
                        best = (j, rms, e["file"])
                c["match"] = best
                match = (f"Best-matching 4E curve (pass-A markers, RMS dT over the common field range): {best[2]} "
                         f"(RMS {best[1] * 1000:.1f} mK). 4{name} is a zoom of the 4E data.")
            hdr = [
                "Source: refs/Lin2026_Innovation_VoR_CC-BY.pdf (Lin et al., The Innovation 7, 101254 (2026), CC BY 4.0),",
                f"  PDF page 6 (printed p. 5), Figure 4{name}. Adapted from [Lin 2026], CC BY 4.0. Machine digitisation.",
                f"Axis labels as printed: x {P['xlab']}; y {P['ylab']} = sample temperature (ADR, 10 mg crystal). "
                f"Linear axes (equal tick spacing checked). Panel text: '{P['sweep']}'.",
                "Caption: '(D and E) Temperature changes with increasing (D) and decreasing (E) magnetic fields, based on 10 mg "
                "samples. (F and G) Temperature changes with the magnetic field at the quantum critical points Bc1 (F) and Bc3 (G).'",
                "NO per-curve labels (Bi, Ti) are printed in this panel. Curve index = rank by "
                + ("starting temperature (first point in sweep direction)." if name in ("D", "E")
                   else "minimum temperature inside the panel (curves enter the zoom window through its edges)."),
                f"Curve {rank + 1} of {len(curves)}: first marker in sweep direction start_B_T = {Bs:.4f}, start_T_K = {Ts:.4f}; "
                f"last marker B = {c['B'][-1]:.4f} T, T = {c['T'][-1]:.4f} K; {c['n']} markers; "
                f"lowest marker T = {c['T'][imin]:.4f} K at B = {c['B'][imin]:.4f} T (pass A, raw marker).",
                f"Markers: {P['marker']}; series = consecutive run in PDF drawing order (first path index {c['idx0']}).",
                "Pass A calibration (PDF pt): " + axA.describe("pt") + " | " + ayA.describe("pt"),
                "Pass B calibration (600 dpi px of clip " + str(tuple(round(v, 1) for v in P["clip"])) + "): "
                + axB.describe() + " | " + ayB.describe(),
                f"Both passes resampled to a {P['step']} T grid by local quadratic/linear regression (window +/-{P['hw']} T, widened to "
                "1.6x the local marker spacing where markers are sparse). "
                "Pass B empty where this curve touches/merges with a neighbour or an arrow/label, or where < 3 samples.",
            ]
            if match:
                hdr.append(match)
                if c["match"][1] > 0.003:
                    hdr.append("WARNING: no 4E curve matches this one within 3 mK RMS: it is not visible as a separate curve in 4E.")
            for j, rms, lo, hi in dup[k]:
                hdr.append(f"WARNING: coincides with curve c{rank_of[j] + 1:02d} of this panel (RMS dT {rms * 1000:.1f} mK over "
                           f"B = {lo:.2f}-{hi:.2f} T, pass A): not independent there (same run plotted twice, or runs that converge in this range).")
            if name == "D" and Ts > 1.0 and c["B"][0] < 0.3:
                hdr.append("Note: the first markers of some curves form a near-vertical step at B ~ 0.2 T (start transient); "
                           "the regression smooths it in the first grid points.")
            write_csv(os.path.join(OUT, fname), hdr, ["B_T", "T_K_passA", "T_K_passB", "T_K_mean"],
                      [grid, TA, TB, mean_ab(TA, TB)])
            s = compare(TA, TB, FS[name], fname)
            s.update(n_grid=len(grid), start_B=float(Bs), start_T=float(Ts), Tmin=float(c["T"].min()),
                     B_at_Tmin=float(c["B"][imin]), n_markers=c["n"])
            if c.get("match"):
                s["match_E"] = c["match"][2]; s["match_rms_mK"] = c["match"][1] * 1000
            s["coincides_with"] = [f"c{rank_of[j] + 1:02d}" for j, *_ in dup[k]]
            stats.append(s)
            c["file"] = fname
            c["grid"], c["TA"], c["TB"] = grid, TA, TB
            files.append((fname, len(grid)))
        if name == "E":
            Ecurves = curves
        extra = {}
        if name == "G":
            sa = stars_a(dr, axA, ayA, frameA)
            # pass B: dark-red star blobs in the raster
            from scipy import ndimage as ndi
            a = img.astype(int)
            sm = (a[:, :, 0] > 120) & (a[:, :, 0] < 200) & (a[:, :, 1] < 40) & (a[:, :, 2] < 40)
            lab, n = ndi.label(sm)
            sb = []
            for j in range(1, n + 1):
                yy, xx = np.nonzero(lab == j)
                if len(yy) > 150:
                    sb.append((float(axB(xx.mean())), float(ayB(yy.mean()))))
            sb = sorted(sb, key=lambda t: (t[1], t[0]))
            labels = {0: "'50 mK' / 'Bc3^1' (lower-left star)", 1: "'52 mK' / 'Bc3^2' (lower-right star)",
                      2: "unlabelled star (origin of both dashed arrows, top curve)"}
            # order: by T then B; the two low stars first
            assert len(sa) == 3 and len(sb) == 3, (sa, sb)
            sa = sorted(sa[:2], key=lambda t: t[0]) + [sa[2]]
            sb = sorted(sb[:2], key=lambda t: t[0]) + [sb[2]]
            hdr = [
                "Source: refs/Lin2026_Innovation_VoR_CC-BY.pdf, PDF page 6, Figure 4G: the three dark-red five-pointed stars.",
                "Adapted from [Lin 2026], CC BY 4.0. Machine digitisation.",
                "Printed annotations: '50 mK' + 'Bc3^1' below the lower-left star; '52 mK' + 'Bc3^2' below the lower-right star;",
                "  dashed arrows run from the top star to the two lower stars. Text: 'two minima appear, indicated by red star",
                "  markers in Figure 4G'.",
                "Pass A = centroid of the 10 vertices of the vector star; pass B = centroid of the dark-red pixel blob (600 dpi).",
                "Pass A calibration (PDF pt): " + axA.describe("pt") + " | " + ayA.describe("pt"),
                "Pass B calibration (600 dpi px): " + axB.describe() + " | " + ayB.describe(),
                "label column: 1 = lower-left, 2 = lower-right, 3 = top.",
            ]
            for k in range(3):
                hdr.append(f"star {k + 1}: {labels[k]}")
            write_csv(os.path.join(OUT, "Fig4G_minima_stars.csv"), hdr,
                      ["star", "B_T_passA", "B_T_passB", "B_T_mean", "T_K_passA", "T_K_passB", "T_K_mean"],
                      [np.arange(1, 4), [s[0] for s in sa], [s[0] for s in sb], mean_ab([s[0] for s in sa], [s[0] for s in sb]),
                       [s[1] for s in sa], [s[1] for s in sb], mean_ab([s[1] for s in sa], [s[1] for s in sb])], fmt="%.5g")
            extra["stars_passA"] = sa
            extra["stars_passB"] = sb
            files.append(("Fig4G_minima_stars.csv", 3))
        nb = [s["n_both"] for s in stats]
        mx = [s["max_pct_FS"] for s in stats if s["max_pct_FS"] is not None]
        rm = [s["rms_pct_FS"] for s in stats if s["rms_pct_FS"] is not None]
        all_stats["Fig4" + name] = dict(curves=stats, full_scale_K=FS[name], files=files,
                                        calib_A=[axA.describe("pt"), ayA.describe("pt")],
                                        calib_B=[axB.describe(), ayB.describe()], D_px=float(D), **extra)
        print(f"== 4{name}: {len(curves)} curves; n_both {min(nb)}-{max(nb)}; max %FS {max(mx):.3f}; "
              f"RMS range {min(rm):.3f}-{max(rm):.3f}; D={D:.1f}px")
        print("   ", axA.describe("pt")); print("   ", ayA.describe("pt"))
        print("   ", axB.describe()); print("   ", ayB.describe())
        for s in stats:
            print("   ", s["curve"], s.get("n_A"), s.get("n_B"), s["n_both"],
                  None if s["max_pct_FS"] is None else round(s["max_pct_FS"], 3),
                  None if s["rms_pct_FS"] is None else round(s["rms_pct_FS"], 3),
                  "Tmin %.4f @ %.3f" % (s["Tmin"], s["B_at_Tmin"]), s.get("match_E", ""), s["coincides_with"],
                  "%.1f" % s.get("match_rms_mK", -1))
        if extra:
            print("   stars A", extra["stars_passA"], "\n   stars B", extra["stars_passB"])
        # overlay: faded render; pass-A grid curve as a coloured polyline, pass-B grid values as black dots
        fade = (0.45 * img.astype(float) + 0.55 * 255).astype(np.uint8)
        ov = Image.fromarray(fade).convert("RGB")
        drw = ImageDraw.Draw(ov)
        cols = [(0, 0, 200), (0, 150, 0), (150, 0, 150)]
        for ci, c in enumerate(curves):
            ok = np.isfinite(c["TA"])
            pts = list(zip(axB.inv(c["grid"][ok]), ayB.inv(c["TA"][ok])))
            if len(pts) > 1:
                drw.line(pts, fill=cols[ci % 3], width=1)
            okb = np.isfinite(c["TB"])
            for x, y in zip(axB.inv(c["grid"][okb]), ayB.inv(c["TB"][okb])):
                drw.rectangle([x - 1, y - 1, x + 1, y + 1], fill=(0, 0, 0))
        ov.save(os.path.join(CHECK, f"Fig4{name}.png"))
        for zi, (b0, b1, t0, t1) in enumerate(ZOOMS.get(name, [])):
            x0, x1 = int(axB.inv(b0)), int(axB.inv(b1)); y0, y1 = int(ayB.inv(t1)), int(ayB.inv(t0))
            ov.crop((x0, y0, x1, y1)).resize(((x1 - x0) * 2, (y1 - y0) * 2), Image.NEAREST).save(
                os.path.join(CHECK, f"Fig4{name}_zoom{zi + 1}.png"))
        all_stats["Fig4" + name]["overlay"] = f"check/Fig4{name}.png"
        globals()["_last_" + name] = (curves, axB, ayB, ov)
    for k, v in all_stats.items():
        save_stats4(k, v)
    return all_stats


if __name__ == "__main__":
    main()
