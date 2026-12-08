# Digitised Lin et al. (2026) magnetisation and susceptibility panels

**This is a machine digitisation of published figures. It is not the authors' data.** No raw data will be requested
from Lin et al. (project decision, 2026-12-07), so these files are the comparison data. Use them only within the
uncertainties given below.

Source: Lin et al., *The Innovation* 7, 101254 (2026), CC BY 4.0. Adapted panels must carry "adapted from [Lin 2026],
CC BY 4.0".

- Only two PDFs were used: `refs/Lin2026_Innovation_VoR_CC-BY.pdf` (Fig. 3A, 3B; second batch: Fig. 2A, 2B, 2D,
  3C–F, 4B, 4D–G) and `refs/Lin2026_Innovation_SI_CC-BY.pdf` (Fig. S6, S7; second batch: S9, S10, S12).
- The arXiv v1 preprint was **not** used.

Direction convention, following Lin: **B∥ = in-plane**; **B⊥ = out of plane, along (001) = c\***.

## Files

| File(s) | Panel | Content | Rows |
|---|---|---|---|
| `Fig3A_chi_Bpar.csv`, `Fig3A_chi_Bperp.csv` | VoR Fig. 3A (PDF p. 5) | χ(T), 2–50 K, B = 0.2 T, ZFC; one row per measured point | 733 / 724 |
| `Fig3A_invchi_Bpar.csv`, `Fig3A_invchi_Bperp.csv` | VoR Fig. 3A | (χ−χ0)⁻¹ at the same temperatures | 733 / 724 |
| `Fig3B_{Bpar,Bperp}_{2,4,…,26}K.csv` (26 files) | VoR Fig. 3B (PDF p. 5) | M(B), 0–7 T, every marker; ∥ = circles, ⊥ = triangles | 36 / 35 each |
| `FigS6_chi_{Bpar,Bperp}.csv`, `FigS6_invchi_{Bpar,Bperp}.csv` | SI Fig. S6 (PDF p. 4) | χ(T) and (χ−χ0)⁻¹, 1.8–300 K, B = 0.2 T, on a grid | 206–411 |
| `FigS7_{Bpar,Bperp}_M.csv` | SI Fig. S7 (PDF p. 5) | M(B) at 2 K, 0–14 T, 0.05 T grid | 192 / 275 |
| `FigS7_{Bpar,Bperp}_dMdB.csv` | SI Fig. S7 | dM/dB (right axis), dense dot chain 0.15–8.2 T, 0.05 T grid | 150 / 158 |
| `FigS7_{Bpar,Bperp}_dMdB_sparse.csv` | SI Fig. S7 | isolated dM/dB dots (B < 0.15 T and B > 8.2 T), blob centroids | 19 / 16 |
| `check/*.png` | — | verification overlays; all were inspected | 12 |
| `scripts/*.py`, `scripts/pass_stats.json` | — | extraction code and per-curve pass statistics | — |
| `scripts/_work/SI_xref{12,15}.png` | — | the losslessly extracted SI bitmaps (pass-A source for S6/S7) | — |
| `Fig2A_{0T,0p5T,1T,1p5T}.csv` | VoR Fig. 2A (PDF p. 4) | Cp(T), 0.1–5 K, weak B⊥ = 0, 0.5, 1, 1.5 T; one row per marker; y = Cp in J mol⁻¹ K⁻¹ per Gd (printed "J mol⁻¹K⁻¹Gd") | 117 / 43 / 33 / 34 |
| `Fig2A_LuBO3.csv` | VoR Fig. 2A | Cp(T) of non-magnetic LuBO3 (open squares), 1.8–5 K | 25 |
| `Fig2A_inset_0T.csv` | VoR Fig. 2A inset | Cp(T) at B = 0 T, 0.1–2.5 K (peaks 1, 2, 3 = TN1, TN2, TN3) | 109 |
| `Fig2B_{1p5T,2T,2p5T,3T,5T,9T}.csv` | VoR Fig. 2B (PDF p. 4) | Cp(T), 0.1–5 K, strong B⊥; one row per marker | 34 / 40 / 28 / 37 / 41 / 17 |
| `Fig2D_boundary_points.csv` | VoR Fig. 2D (PDF p. 4) | the 29 white five-pointed stars (Cp/T peaks) as (B⊥, T) points; contour ignored | 29 |
| `Fig2D_other_symbols.csv` | VoR Fig. 2D | red stars (∂²Cp/∂T²), yellow circles (M(B,T)), grey triangles (dT/dB_min); **pass A only** | 2 + 10 + 37 |
| `Fig3C_0p01T_ZFC_{cyan,dark}.csv` | VoR Fig. 3C (PDF p. 5) | M(T) at B⊥ = 0.01 T, ZFC; light-cyan 0.40–1.99 K, dark 1.80–9.99 K | 81 / 138 |
| `Fig3C_inset_{ZFC,FC}.csv` | VoR Fig. 3C inset | M(T) at 0.01 T, ZFC and FC, 0.40–2.0 K | 80 / 79 |
| `Fig3D_0p5T_{cyan,dark}.csv` | VoR Fig. 3D (PDF p. 5) | M(T) at B⊥ = 0.5 T; cyan 0.40–1.98 K, dark 1.80–8.0 K | 87 / 72 |
| `Fig3E_1p5T_{cyan,dark}.csv` | VoR Fig. 3E (PDF p. 5) | M(T) at B⊥ = 1.5 T; cyan 0.40–1.98 K, dark 1.80–7.85 K (170 dark markers piled at 1.80–1.93 K) | 52 / 220 |
| `Fig3F_M_0p4K.csv` | VoR Fig. 3F (PDF p. 5) | M(B⊥) at 0.4 K, 0.05–7 T, left axis | 140 |
| `Fig3F_dMdB_0p4K.csv` | VoR Fig. 3F | dM/dB at 0.4 K, right axis (μB T⁻¹) | 140 |
| `Fig4D_cNN_Bi<B>_Ti<T>K.csv` (25 files) | VoR Fig. 4D (PDF p. 6) | ADR sample T(B), B⊥ sweep up 0.2→7 T, 0.02 T grid. No labels printed: curves ranked by starting T; Bi/Ti in the name = first marker | 304–338 each |
| `Fig4E_cNN_Bi<B>_Ti<T>K.csv` (27 files) | VoR Fig. 4E | T(B), B⊥ sweep down 7→0.2 T, 0.02 T grid, same naming | 333–338 each |
| `Fig4F_cNN_Tmin<T>K.csv` (7 files) | VoR Fig. 4F | T(B) near Bc1, 0.4–1.6 T, 0.005 T grid, ranked by T_min | 225–239 each |
| `Fig4G_cNN_Tmin<T>K.csv` (8 files) | VoR Fig. 4G | T(B) near Bc3, 3.0–5.0 T, T ≤ 0.18 K, 0.005 T grid | 167–399 each |
| `Fig4G_minima_stars.csv` | VoR Fig. 4G | the 3 dark-red stars ("50 mK B_c3¹", "52 mK B_c3²", and the top one) | 3 |
| `Fig4B_dS_Bi{0,2,3,4,5,6}T.csv` | VoR Fig. 4B (PDF p. 6) | −ΔS_mag(T), B_f = 3.5 T, J mol⁻¹ K⁻¹ (left axis), one row per marker | 45–50 each |
| `FigS9_{0p4,0p6,0p8,1p0,1p4,1p8}K.csv` | SI Fig. S9 (PDF p. 6) | M(B⊥), 0–7 T, 0.05 T grid; centre line of the marker chain; `hidden_frac_A` | 116 / 133 / 132 / 127 / 138 / 140 |
| `FigS10_S_{0,0p5,1,1p5,2,2p5,3,5,7,9}T.csv` | SI Fig. S10 (PDF p. 6) | S_mag(T), J mol⁻¹ K⁻¹ (left axis); detected ring centres; `T_K_passB`, `ring_cover_A` | 34 / 27 / 17 / 27 / 32 / 25 / 33 / 31 / 10 / 9 |
| `FigS12_dS_Bi{0p5,1,2,3,5,7,9}T.csv` | SI Fig. S12 (PDF p. 7) | −ΔS_mag(T, B_i, B_f = 0), J mol⁻¹ K⁻¹; 0.1–5 K, 0.025 K grid; `hidden_frac_A` | 181 / 190 / 187 / 190 / 194 / 192 / 174 |
| `check/Fig2*.png`, `check/Fig3[C-F]*.png`, `check/Fig4*.png`, `check/FigS9*.png`, `check/FigS10*.png`, `check/FigS12*.png` | — | second-batch verification overlays; all inspected | 34 |
| `scripts/{vor_common,fig2A,fig2B,fig2D,fig3CDE,fig3F,fig4_common,fig4,fig4B,si_series,figS9,figS10,figS12}.py`; `scripts/_stats_fig4.json`, `scripts/_stats_figS9_S10_S12.json` | — | second-batch code and statistics (both JSONs are also merged into `pass_stats.json`) | — |
| `scripts/_work/SI_xref{19,20,24}.*` | — | losslessly extracted SI bitmaps (S9 PNG; S10 and S12 are **JPEG** in the PDF) | — |

**CSV format.**
- Every CSV starts with `# ` header lines giving:
  - the source PDF, page and panel;
  - the axis labels as printed and the printed annotations;
  - the full calibration of both passes (every tick: pixel or pt → value, with the max residual);
  - curve-specific caveats.
- Columns: `<x>`, `<y>_passA`, `<y>_passB`, `<y>_mean`. The mean is the average of the two passes where both exist,
  else the one available.
  - Fig. 3B also has `B_T_passB`, the matched pass-B marker field.
  - The partly covered curves have `hidden_frac_A`, the fraction of pass-A samples near that x taken from the visible
    edge of a partly covered band.
- Empty cell = no reliable value.
- Read with `pandas.read_csv(path, comment='#')`. Column names contain `^`, so `np.genfromtxt(names=True)` mangles them.

Fit lines (the CW fits in 3A and the white dashed S6 fits) and Fig. S8 were not digitised.

## Method

Two independent passes per curve. Each pass has its own calibration from the tick marks; no pass reuses the other's
numbers.

**Fig. 3A and 3B (VoR, vector figures).**
- **Pass A: vector extraction** (PyMuPDF `page.get_drawings()`).
  - Calibration comes from the vector tick marks (residual ≤ 1e-3 data units).
  - **3B:**
    - Circle centre = bounding-box centre of the 12-segment circle path.
    - Triangle anchor = centroid of the inner outline, with the apex rebuilt from the side lines. A δ = 0.004 pt
      offset was fitted to the dotted connecting line.
    - The series (temperature) comes from the stroke colour runs in drawing order: 2 K first, then 4 … 26 K, matching
      the "2 K … 26 K, ΔT = 2 K" annotation.
  - **3A:**
    - χ = centres of the ring markers.
    - The (χ−χ0)⁻¹ markers are semi-transparent and were flattened in the PDF into tens of thousands of fragments. Their
      value is the midline of the fragment envelope in 0.1 pt bins, interpolated at the χ-marker temperatures.
  - **Use pass A as the exact values for 3A and 3B**; pass B is the independent check.
- **Pass B: raster at 600 dpi** (MuPDF).
  - Calibration is independent, from the detected tick runs.
  - **3B:**
    - Markers are located as white-interior blobs.
    - Partly hidden circles get a fixed-radius RANSAC refit.
    - Where markers are fully covered, values come from line segments fitted in the gaps between marker columns.
    - The ring colour gives the series.
  - **3A:**
    - Colour-family masks are traced column by column.
    - Occluded bands use the free edge ± half the band thickness.
    - At low T, isolated ring blobs are used.

**Fig. S6 and S7 (SI, embedded bitmaps; S6 771×583 px, S7 797×610 px, about 200–220 ppi on the page).**
- **Pass A: native bitmap.**
  - The image is extracted losslessly. Binary colour masks are used, and the band centre is the run mid-point.
  - Shallow parts are scanned by columns, steep parts by rows.
- **Pass B: page render at 600 dpi** (resampled; independent tick calibration).
  - Soft colour membership; the band centre is the membership-weighted centroid.
- **Hidden bands.** Where a band is partly hidden under the other series, the centre is placed half a clean band width
  from the free edge.
- **Guides.** A rough guide picks which run belongs to which curve and sets the scan direction:
  - S6: Curie–Weiss with C = 8.35/8.65, Θ = −5.7/−7.4;
  - S7: the smoothed column median of the series' own mask.
  - No value is taken from a guide.
- **Grid values** come from a local quadratic/linear fit to the band-centre samples:
  - S6: window ±max(grid step, 0.82 K);
  - S7: window ±0.05 T.

## Pass A vs pass B disagreement

Percentages are of full-scale y. No curve exceeds 3%.

| Curve | Full scale | n (both) | max % FS | RMS % FS |
|---|---|---|---|---|
| Fig3A χ∥ / χ⊥ | 1.2 emu mol⁻¹ Oe⁻¹ | 668 / 656 | 0.38 / 0.21 | 0.11 / 0.06 |
| Fig3A (χ−χ0)⁻¹ ∥ / ⊥ | 9 | 669 / 658 | 0.23 / 0.13 | 0.03 / 0.02 |
| Fig3B M∥, 13 temperatures | 8 μB/Gd | 15–33 each | 0.06–0.69 (worst 18 K) | 0.02–0.17 |
| Fig3B M⊥, 13 temperatures | 8 μB/Gd | 11–34 each | 0.04–0.06 | 0.02–0.03 |
| S6 χ∥ / χ⊥ | 1.5 | 190 / 409 | **1.94** / 1.10 | 0.47 / 0.11 |
| S6 (χ−χ0)⁻¹ ∥ / ⊥ | 40 | 371 / 404 | 0.47 / 0.36 | 0.14 / 0.07 |
| S7 M∥ / M⊥ | 8 μB/Gd | 168 / 274 | 0.52 / 0.65 | 0.13 / 0.06 |
| S7 dM/dB ∥ / ⊥ (dense) | 3 μB/T | 143 / 149 | 1.02 / 0.74 | 0.32 / 0.21 |
| S7 dM/dB sparse ∥ / ⊥ | 3 μB/T | 16 / 15 | 0.05 / 0.05 | 0.03 / 0.03 |
| Fig2A Cp, 0 / 0.5 / 1 / 1.5 T, LuBO3 | 35 J mol⁻¹ K⁻¹ | 46 / 34 / 24 / 34 / 16 | 0.21 / 0.14 / 0.04 / 0.04 / 0.03 | 0.07 / 0.03 / 0.02 / 0.01 / 0.01 |
| Fig2A inset Cp, 0 T | 17 | 61 | 0.33 | 0.10 |
| Fig2B Cp, 1.5 / 2 / 2.5 / 3 / 5 / 9 T | 33.2 J mol⁻¹ K⁻¹ | 34 / 15 / 17 / 33 / 32 / 12 | 0.09–0.21 (worst 5 T) | 0.04–0.06 |
| Fig2D white stars, T / B | 2.4 K / 5 T | 28 | 0.10 / 0.11 | 0.04 / 0.03 |
| Fig3C M(T) 0.01 T cyan / dark; inset ZFC / FC | 0.110 μB/Gd | 60 / 134; 15 / 78 | 0.16 / 0.12; 0.12 / 0.11 | 0.08 / 0.02; 0.06 / 0.05 |
| Fig3D M(T) 0.5 T cyan / dark | 1.31 μB/Gd | 40 / 70 | 0.12 / 0.05 | 0.06 / 0.02 |
| Fig3E M(T) 1.5 T cyan / dark | 0.90 μB/Gd | 35 / 58 | 0.08 / 0.12 | 0.05 / 0.03 |
| Fig3F M / dM/dB, 0.4 K | 7.22 μB/Gd / 9 μB T⁻¹ | 137 / 107 | 0.15 / 0.12 | 0.04 / 0.07 |
| Fig4D T(B), 25 curves | 3 K | 0–117 per curve (c01, c04, c05, c07: none, buried in the low-T bundle) | 0.20 | 0.010–0.045 |
| Fig4E T(B), 27 curves | 3 K | 26–329 | 0.15 | 0.018–0.10 |
| Fig4F T(B), 7 curves | 0.2 K | 19–236 | 0.69 | 0.018–0.47 |
| Fig4G T(B), 8 curves | 0.16 K (0.02–0.18) | 153–342 | **1.78** | 0.014–0.22 |
| Fig4G stars | 0.16 K | 3 | 0.02 | 0.02 |
| Fig4B −ΔS, 6 curves | 6 J mol⁻¹ K⁻¹ | 33–49 | 0.03 | 0.007–0.009 |
| S9 M⊥, 0.4 / 0.6 / 0.8 / 1.0 / 1.4 / 1.8 K | 7 μB/Gd | 115 / 133 / 125 / 124 / 138 / 136 | 0.66 / 0.61 / 1.02 / 1.57 / 0.95 / **1.82** | 0.11 / 0.10 / 0.12 / 0.20 / 0.20 / 0.33 |
| S10 S_mag, 10 fields (0 … 9 T) | 18 J mol⁻¹ K⁻¹ | 9–34 each | 0.16–0.44 (worst 0 T) | 0.07–0.15 |
| S12 −ΔS, B_i 0.5 / 1 / 2 / 3 / 5 / 7 / 9 T | 15 J mol⁻¹ K⁻¹ | 168 / 179 / 186 / 188 / 194 / 170 / 172 | 0.73 / 0.46 / 0.29 / 0.20 / 0.28 / 1.17 / 0.26 | 0.11 / 0.15 / 0.08 / 0.05 / 0.06 / 0.12 / 0.07 |

- **Second batch, per panel (max / RMS, % of full scale):** Fig2A 0.33 / 0.07; Fig2B 0.21 / 0.05; Fig2D 0.11 / 0.04;
  Fig3C–E 0.16 / 0.05; Fig3F 0.15 / 0.05; Fig4B 0.03 / 0.01; Fig4D 0.20 / ≤ 0.05; Fig4E 0.15 / ≤ 0.10; Fig4F 0.69 /
  ≤ 0.47; Fig4G **1.78** / ≤ 0.22; S9 1.82 / ≤ 0.33; S10 0.44 / ≤ 0.15; S12 1.17 / ≤ 0.15. No curve exceeds 3%.
  (VoR panels: RMS pooled over the paired markers; Fig. 4 and SI: worst-curve RMS.)

- **Fig. 3B pass-B coverage.** Pass B covers fewer markers than pass A (11–34 of 35–36). At higher T the ∥ circles are
  buried under the other series. The missing pass-B cells are left empty, not filled from pass A.
- **S6 χ∥ worst case (1.9%).** It is in the steep part below 10 K, where the pink band is partly under the blue one and
  one native pixel is about 0.5 K.

## Sanity checks (reported as found, not adjusted)

**Curie–Weiss, Fig. 3A.**
- Linear fit of the digitised (χ−χ0)⁻¹, 10–50 K:
  - Θ∥ = −4.83 K and Θ⊥ = −7.04 K (printed −4.8 and −7.0);
  - μeff = 8.05 and 8.11 μB (printed 8.0 and 8.2).
- 20–50 K gives −4.89 and −7.11 K.
- The digitisation reproduces Lin's printed values.

**Curie–Weiss, S6.**
- Linear fit of the digitised inverse, 100–250 K: Θ∥ = −0.9 K and Θ⊥ = −6.6 K (printed −5.7 and −7.4), C = 8.23 and
  8.58.
- If the plotted curve is read as plain 1/χ and the printed χ0 is then subtracted, Θ∥ = −4.4 K and Θ⊥ = −7.3 K.
- So the S6 right axis may be 1/χ despite its (χ−χ0)⁻¹ label. At 100–250 K, Θ is set by a ~0.3-unit intercept
  (≈3 px), so S6 cannot pin Θ to better than a few K anyway.

**Saturation, M at 7 T, 2 K.**

| Source | M∥ | M⊥ | Notes |
|---|---|---|---|
| Fig. 3B | 7.05 μB/Gd | 6.99 μB/Gd | main text: Msat ≈ 6.99 μB; gS = 7 |
| S7 (PPMS) | 6.77 | 6.70 | high-field plateau (11–13.5 T) 6.84 / 6.87 |

- S7 M⊥(7.5 T) = 6.75, which matches the printed annotation "B⊥ = 7.5 T, M⊥ = 6.75 μB".

**Field at which M reaches 95% of the high-field value (applied field, no demagnetisation correction).**

| Source | Reference value | B∥ | B⊥ |
|---|---|---|---|
| Fig. 3B | 95% of M(7 T) | 4.92 T | 5.38 T |
| Fig. 3B | 95% of 7 μB | 4.78 T | 5.40 T |
| S7 | 95% of its 11–13.5 T plateau | 5.14 T | 6.02 T |

Even at 7 T, S7 M is still 1–2.5% below its plateau.

**S7 dM/dB⊥** has a local minimum at 1.35 T (printed annotation "B⊥ = 1.4 T") and a local maximum at 2.3 T.

**Transitions at 1.77, 0.88 and 0.52 K.** These lie below the temperature range of all four panels (≥ 1.8 K), so they
cannot be checked here.

## Known issues

1. **Fig. 3B and S7 disagree.** At 2 K, S7 M is 3–5% below Fig. 3B at 2–4 T:
   - ∥: 3.70 vs 3.81 at 2 T; 6.02 vs 6.27 at 4 T;
   - ⊥: 2.87 vs 3.03 at 2 T; 5.47 vs 5.77 at 4 T.
   
   S7 also saturates at 6.84–6.87 μB instead of ≈7. These are different measurements (S7: PPMS), probably on different
   crystals with different demagnetisation and mass errors. Do not merge them without a scale factor.
2. **S6 and Fig. 3A disagree.** S6 χ is 4–14% above Fig. 3A between 3 and 45 K (e.g. χ∥ at 20 K: 0.350 vs 0.325; χ⊥:
   0.321 vs 0.303). Pass A and pass B agree within each figure, so this is in the figures, not the digitisation.
   - **Use Fig. 3A for the 2–40 K fit target.** S6 is coarse there: about 2 px per K natively, and the low-T values are
     smeared by ~±0.3 K.
   - Use S6 only for 50–300 K.
3. **χ0 is inconsistent in Fig. 3A.**
   - The legend prints χ0 = −1.23×10⁻⁵ (∥) and −0.96×10⁻⁵ (⊥).
   - The plotted inverse agrees with the plotted χ only if χ0 ≈ −1.7×10⁻³: 1/inv = 1.0008χ + 1.66×10⁻³ (∥) and
     1.0005χ + 1.65×10⁻³ (⊥).
   - So the printed exponent is probably wrong. S6 prints −1×10⁻³ and −2×10⁻⁴.
4. **Units.** χ is in emu mol⁻¹ Oe⁻¹ per mole of Gd (one Gd per GdBO3 formula unit). The digitised C ≈ 8.1–8.2 emu K
   mol⁻¹, against 7.88 for free Gd³⁺.
   - At the measuring field B = 0.2 T, χ = 1 emu mol⁻¹ Oe⁻¹ corresponds to M = 2000 emu/mol = 0.358 μB/Gd
     (M[μB/Gd] = M[emu/mol]/5585).
   - M is in μB/Gd³⁺ in Fig. 3B. S7 prints "μB Gd", read as μB/Gd.
   - All fields are applied fields with no demagnetisation correction.
5. **Overlaps and occlusion.** In S6 and S7 the B⊥ (blue) series is drawn over B∥ (pink).
   - Pink values next to blue are edge-based (`hidden_frac_A` > 0).
   - The S7 M∥ line is fully covered from 8.35 to 11.8 T and from 13.1 to 13.65 T (no values there).
   - Above 7.5 T, the visible M∥ values rest on a thin edge (±0.03 μB).
6. **Gaps where curves cross.**
   - Fig. 3A χ and its inverse share a colour and cross at about 13–20 K. Pass B is empty there; pass A (vector) is
     complete.
   - S6 χ and inverse cross at 30–50 K; both passes are dropped there.
   - The S7 dM/dB∥ dot chain passes under the ⊥ chain at 2.35–2.85 T, where the colours blend. Both passes are blanked
     there. Before blanking, the pass-A sample at 2.75 T had locked onto the blue chain (3.8% FS).
   - S7 M∥ has a 2.00–2.15 T gap where the dot chains cross the line.
7. **S7 dM/dB.**
   - The values are semi-transparent dots. Above 8.2 T they are isolated, and one blob may contain 2–3 overlapping dots.
   - Dots touching the x axis are clipped by the axis line (±0.03 μB/T near zero).
   - The low-field dots below 0.15 T are in the `_sparse` files: ∥ 1.69 and 1.94 μB/T; ⊥ 0.03, 1.16, 1.34 and 1.50 μB/T.
8. **Log axes and insets.** There are none in these four panels. Legends and coloured parameter labels were masked
   out (S6, S7) or excluded by position (3B).
9. **Fig. 3B high-T, high-field markers.** The pass-B coverage of these markers relies on the gap-line fallback; the
   error is still ≤ 0.7% FS.

## Second batch: Fig. 2A, 2B, 2D, 3C–F (VoR, vector)

**Method.** Same two-pass protocol (`scripts/vor_common.py`, `fig2A.py`, `fig2B.py`, `fig2D.py`, `fig3CDE.py`,
`fig3F.py`).
- **Pass A (vector).** Every Origin marker is one filled path. Open circles are a ring path (outer + inner circle):
  centre = bbox centre. Five-pointed stars: mean of the 10 vertices (Origin's star bbox centre is 0.13 pt too high).
  Ticks are black filled rectangles or 3-segment polygons; every tick of each axis is used. Series come from the exact
  fill colour, matched to the legend symbol of the same colour (legend symbols are drawn last and were checked
  top-to-bottom). One row per plotted marker; no resampling.
- **Pass B (raster, 600 dpi).** Independent tick calibration from dark runs below/left/right of the axis lines; marker
  centres from a ring (LuBO3: square) template correlation on a soft colour-membership map of the series colour,
  sub-pixel by a 3×3 quadratic; stars as pure-white blobs. Each pass-B peak is paired with the nearest pass-A marker
  within 3 px (0.36 pt; stars 4 px). Markers covered by later-drawn series or piled up in dense chains get no pass-B
  value (empty cell), so pass-B coverage is 25–100% per curve.
- Overlays: `check/Fig2A.png`, `Fig2A_zoom_peak.png`, `Fig2A_zoom_inset.png`, `Fig2B.png`, `Fig2B_zoom_lowT.png`,
  `Fig2D.png`, `Fig3C.png`, `Fig3D.png`, `Fig3E.png`, `Fig3E_zoom_lowT.png`, `Fig3F.png`, `Fig3F_zoom_plateau.png`
  (magenta + = pass A, green dot = paired pass B); all were inspected.

**Units and labels (as printed).**
- Fig. 2A/2B y label: "C_p (J mol⁻¹K⁻¹Gd)", i.e. Cp per mole of Gd (= per formula unit), **not** Cp/T. The 2A inset
  prints only "C_p" and "T" (no units); its values coincide with the main 0 T curve (median difference 0.004, max
  0.14 J mol⁻¹ K⁻¹), so the units are the same.
- Fig. 3C–F: M in μB/Gd³⁺; 3F right axis dM/dB in μB T⁻¹ (calibrated from the right-axis ticks 0, 3, 6, 9). 3C inset
  axes print "M" and "T" without units (same as main).
- Fig. 2D: B (T), T (K); the Cp/T colour scale is in J mol⁻¹ K⁻² (not digitised).

**Sanity checks (as found).**
- Fig. 2A inset, 0 T: λ peak 15.14 J mol⁻¹ K⁻¹ at 1.770 K (printed TN3 = 1.77 K); kink at 0.52–0.54 K (TN1 = 0.52);
  local maximum 7.71 at 0.883 K (TN2 = 0.88).
- Fig. 2A peak heights: 0 T 15.1 (1.77 K), 0.5 T 23.4 (1.84 K), 1 T 26.9 (1.87 K), 1.5 T 30.3 (1.78 K). The tallest
  peak belongs to the lightest blue (1.5 T); the assignment is by exact vector colour and legend order, so it is as
  printed. Fig. 2B 1.5 T is the same data set (34 markers, |ΔCp| ≤ 0.011).
- Entropy from the digitised Fig. 2A 0 T curve, ∫Cp/T dT from 0.11 K (plus C(Tmin)/3 below): S(2 K) = 12.8,
  S(4.5 K) = 15.4 J mol⁻¹ K⁻¹ = 89% of R ln 8 = 17.29.
- Fig. 3F: M(1.3 T) = 2.23, M(1.5 T) = 2.28, M(2.0 T) = 2.38, M(2.5 T) = 2.78 μB/Gd; M(7 T) = 7.00. The printed dashed
  lines sit at M = 6.97 ("M_sat") and 2.285 ("1/3 M_sat"; 3 × 2.285 = 6.86). dM/dB minimum 0.17 μB T⁻¹ at 1.70 T,
  maximum 6.01 at 2.75 T. The numerical derivative of the digitised M agrees with the printed dM/dB (1.69 vs 1.69 at
  0.5 T; 6.17 vs 6.01 at 2.75 T; 0.14 vs 0.17 at 1.7 T).
- Fig. 3C main light-cyan ZFC and inset ZFC are the same data (max difference 0.00015 μB/Gd).

**Known issues / ambiguities.**
1. **Fig. 3C–E caption vs data.** The caption says light cyan = MPMS and dark blue = MPMS + ³He. As plotted, the
   light-cyan series covers 0.40–2.0 K and the dark series 1.8–10 K; only the ³He insert reaches 0.4 K, so the
   colour-to-instrument assignment in the caption looks swapped. The files are named by colour (`_cyan`, `_dark`).
2. **Fig. 2D vs Fig. 2A/2B transition temperatures.** The white star on the B = 0 axis is at T = 1.93 K (and one at
   0.51 K), while the zero-field λ peak of Fig. 2A is at 1.77 K. The upper-boundary stars at 0.4, 1.0 and 1.6 T
   (2.00, 2.09, 1.95 K) lie 0.15–0.25 K above the Cp peaks of Fig. 2A at 0.5, 1 and 1.5 T (1.84, 1.87, 1.78 K); at 2 T
   the star is at 1.71 K vs the 2B peak at 1.62 K. This is in the figures (both passes agree to < 0.003 K). Fig. 2D
   stars mark Cp/T peaks of possibly different scans (Fig. 2C/S4); do not mix them with the Fig. 2A/2B peaks without
   checking.
3. **Hidden markers.** Pass-B coverage is low where series are drawn on top of each other: Fig. 2A 0 T (46/117: overlapping
   markers in a dense chain, partly under the later-drawn series), Fig. 2B 2 T (15/40, drawn first), Fig. 3C inset ZFC (15/80, under FC),
   Fig. 3E dark (58/220: 170 markers piled at 1.80–1.93 K, M 2.18–2.28). Pass A is complete in all of them.
4. **Clipped and odd-coloured markers.** Markers centred just beyond T = 5 K (Fig. 2A/2B) are clipped by the frame;
   pass A gives their full-path centre. The first marker of a series is sometimes drawn in a different colour (3F: both
   series; 3C inset FC: magenta end marker at 2.0 K; 3E dark: grey marker at 7.85 K); these are kept. Excluded: one
   3C dark marker beyond the right frame (T ≈ 10.08 K), one grey 3E marker below the frame (M < 1.5), and a black star
   path under the B = 0, T = 0.51 K white star in 2D.
5. **Fig. 2D other symbols** (`Fig2D_other_symbols.csv`) are pass A only. Triangle centres are vertex centroids
   (the Fig. 3B analysis found Origin's triangle anchor within 0.004 pt of the centroid).

## Second batch: Fig. 4B, 4D–4G (VoR, vector)

Scripts `fig4_common.py`, `fig4.py`, `fig4B.py`; statistics in `scripts/_stats_fig4.json` (also merged into
`pass_stats.json`); overlays `check/Fig4{B,D,E,F,G}*.png` (12, all inspected).
- **Pass A** = vector markers from `page.get_drawings()` (4D filled red squares, 4E–G open blue circles), curves
  separated as consecutive runs in drawing order (each panel uses one colour), resampled per curve onto a common B
  grid by local quadratic/linear regression (4D/4E 0.02 T; 4F/4G 0.005 T). **Pass B** = 600-dpi raster with
  independent tick calibration; the colour band of each curve is traced and resampled on the same grid; empty where
  a curve touches or merges with a neighbour. 4B: one row per marker; pass B = pure-white marker interiors, series
  from the surrounding ring colour, partly hidden markers dropped.
- **No (Bi, Ti) labels are printed** in 4D–4G. Curves are named by rank (`cNN`) and their first marker (4D/4E) or
  minimum temperature (4F/4G); every header gives the first, last and lowest point.
- **Axes are all linear.** 4G runs 0.03–0.18 K with equal tick spacing; the frame bottom is an unlabelled 0.02 K.
- **Duplicates in 4E.** c23/c24/c25 agree within 5 mK and c26/c27 within 1 mK over 0.26–6.9 T: treat them as one run
  or repeats, not independent data (flagged in their headers).
- **4F and 4G are zooms of 4E** (matching curves agree to 0.5–0.6 mK RMS; each header names its 4E partner). 4F
  c01–c03 lie within 1–2 mK of each other (pass B sparse and biased by about 1 mK there). 4G c02 (T_min 53.1 mK)
  matches no 4E curve (7 mK RMS from the nearest).
- **4D start steps.** Three of the four curves starting above 1 K begin with a near-vertical jump at B ≈ 0.2 T; the
  regression smooths it in the first grid points. 4D c02 starts at 0.88 T.
- **4G worst disagreement (1.78% FS)** is on the steep left wing (3.2–3.4 T) where markers are sparse and c01/c02
  touch: up to 2.8 mK in T (≈0.006 T in B).
- **4B units.** Values are from the left axis (J mol⁻¹ K⁻¹). The right axis ("J Kg⁻¹ K⁻¹") maps at 4.6283 × left,
  exactly 1000/216.06 (molar mass of GdBO3). The Bi = 3 T curve leaves the frame at 0.55 K (negative values not
  shown); the 4 T markers below 0.2 K sit on the axis and are partly clipped.
- All temperatures are the sample temperature of the 10 mg crystal (caption 4D/E).
- **Sanity checks.** 4F minima at 1.03–1.085 T (text: "around 1.1 T"), T_min 0.208–0.268 K. 4G lowest curve: minimum
  49.6 mK at 3.84 T (printed 50 mK) and second minimum 52.5 mK at 4.27 T (printed 52 mK); the stars digitise to
  (3.852 T, 49.5 mK), (4.317 T, 53.0 mK), (3.868 T, 158.7 mK). 4E c27 starts at 6.96 T, 2.72 K and bottoms out at
  0.741 K (ΔT = 1.98 K; text "as much as 2 K, Bi = 7 T, Ti = 2.7 K"). 4B: Bi = 0 T peaks at 2.15 at 0.49 K; Bi = 6 T
  reaches 5.40 at 0.6 K.

## Second batch: SI Fig. S9, S10, S12 (embedded bitmaps)

Scripts `si_series.py`, `figS9.py`, `figS10.py`, `figS12.py`; statistics in `scripts/_stats_figS9_S10_S12.json`
(merged into `pass_stats.json`); overlays `check/FigS9*.png` (4), `FigS10*.png` (3), `FigS12*.png` (3), all
inspected. Image mapping confirmed by eye: S9 = xref 19 (PNG), S10 = xref 20 (**JPEG**), S12 = xref 24 (**JPEG**).
- **Pass A** = native bitmap with its own tick calibration; **pass B** = SI page at 600 dpi with independent ticks,
  legend colours and marker radius (S6/S7 protocol).
- **S9** (M(B⊥), 0.4–1.8 K): band centre of each marker chain on a 0.05 T grid (local fit, ±0.1 T). Drawing order =
  legend order (1.8 K on top, 0.4 K at the bottom); where chains overlap (0–1.6 T and 2.8–7 T) a lower-T series is
  edge-based (free edge minus half a marker diameter, `hidden_frac_A` > 0). No 0.4 K values at 1.55–1.95 T (fully
  covered). The sparse 1.4 and 1.8 K chains zig-zag slightly: derivatives from them are noisy.
- **S10** (S_mag(T), 10 fields): ring centres per legend colour, not a grid. A detection is dropped if another
  series' colour covers more of its ring or if it breaks monotonicity (S_mag is a cumulative integral). Coverage is
  partial: the dense chains below ≈ 0.5–0.7 K are missing, and 7 T / 9 T are missing below ≈ 0.9 / 1.6 K (S ≈ 0).
  Close colour pairs: 0.5 T / 3 T (the 3 T blue is ≈ a 70% tint of the 0.5 T navy), 1 T / 1.5 T (greys), 7 T / 9 T
  (yellow / olive); every assignment visible in a series-coloured overlay was correct.
- **S12** (−ΔS_mag(T, B_i, B_f = 0)): thick lines, band centres on a 0.025 K grid, 0.1–5 K. The legend symbols are
  too washed out to sample, so each band's colour was sampled at 4.5 K and matched to the legend by hue order. **Check
  0.5 T vs 1 T (both red):** the darker crimson band, negative above 2 K, was taken as 0.5 T, which agrees with S10.
  The 9 T trace starts at 0.60 K; a single ring chain at 0.37–0.6 K classifies as 7 T and is in the 7 T file, so 9 T
  values below 0.6 K may be missing.
- **Units.** S10 left axis printed "J mole⁻¹K⁻¹", S12 "J mol⁻¹ K⁻¹": per mole of GdBO3 = per mole of Gd. The right
  axes (J kg⁻¹ K⁻¹) imply M = 215.8 (S10) and 216.2 g/mol (S12), vs 216.06 for GdBO3. **Sign:** the text defines
  ΔS = S(B_i) − S(B_f), so the plotted −ΔS = S(0 T) − S(B_i); the 0.5 T curve is negative above 2 K.
- **Sanity checks.** S9 0.4 K: M(1.3 T) = 2.23, M(2.0 T) = 2.37 (M_sat/3 = 2.33); minimum dM/dB 0.20 μB/T at 1.45 T;
  M(7 T) = 7.00. S9 0.4 K and Fig. 3F (0.4 K) agree within 0.03 μB/Gd except on the steep step (3.0 T: 4.95 vs 5.11,
  a 0.025 T shift at a slope of ≈ 6 μB/T); they are probably the same measurement. S10 0 T: 15.42 J mol⁻¹ K⁻¹ at
  4.65 K (89% of R ln 8), matching the ∫Cp/T of the digitised Fig. 2A 0 T curve (15.4 at 4.5 K); 0.5 T: 15.96 at
  4.60 K. Independent S10 and S12 extractions agree: at 2.67 K, S10 S(0 T) − S(9 T) = 12.42 vs S12 12.40 J mol⁻¹ K⁻¹
  (= 57.4 J kg⁻¹ K⁻¹, the main-text value); the 5 T and 0.5 T differences agree within 0.02.

## What a human should double-check

- The temperature assignment of the 13 Fig. 3B series. It comes from drawing order, and is consistent with M/B
  decreasing with T.
- The S6 inverse-axis question (1/χ or (χ−χ0)⁻¹) and the χ0 exponent in Fig. 3A. Both should be settled by the raw data.
- The S6 vs 3A and S7 vs 3B normalisation differences, before any combined fit.
- Second batch: the S12 0.5 T / 1 T colour assignment; the S10 0.5 T / 3 T and 7 T / 9 T assignments at low T; the
  Fig. 3C–E caption's light-cyan/dark instrument attribution; the Fig. 2D vs Fig. 2A/2B transition-temperature offset;
  the curve identities in Fig. 4D–G (no labels printed; 4E c23–c25 and c26–c27 are duplicates).

## Regenerating

From `data/digitised/scripts/`, run `python3 fig3A.py`, `python3 fig3B.py`, `python3 figS6.py` and `python3 figS7.py`.
They need PyMuPDF, numpy, scipy, Pillow and pandas. Each script rewrites its CSVs, its overlays and its entry in
`pass_stats.json`.

Second batch: `python3 fig2A.py`, `fig2B.py`, `fig2D.py`, `fig3CDE.py`, `fig3F.py` (each updates its own
`pass_stats.json` entry); `python3 fig4.py` then `fig4B.py` (≈ 40 s; write `_stats_fig4.json`); `python3 figS9.py`,
`figS10.py`, `figS12.py` (write `_stats_figS9_S10_S12.json`). The two `_stats_*.json` files must then be merged into
`pass_stats.json` by hand (the forked runs kept them separate to avoid concurrent writes). PyMuPDF is installed for
`python3`, not for the umlip venv.
