# Data and code: classical dipolar Monte Carlo of GdBO3

Companion archive to

> T. Rojas, *Dipolar interactions, sample shape and the classical cooling baseline of the S = 7/2 triangular-lattice
> refrigerant GdBO3: a Monte Carlo study* (submitted to Journal of Superconductivity and Novel Magnetism).

It holds:
- the Monte Carlo engine and spin-wave code;
- every simulation output behind the figures and tables of the paper and its supplement;
- the digitised experimental curves of Lin *et al.* used for comparison;
- the scripts that turn these into the numbers and figures of the paper.

## Experimental data: read this first

The experimental curves in `data/digitised/` are a **machine digitisation of published figures**. They are not the
authors' raw data.

- **Source:** W.-J. Lin *et al.*, *The Innovation* 7, 101254 (2026), https://doi.org/10.1016/j.xinn.2026.101254, and
  its supplementary information.
- **Licence:** both are published under CC BY 4.0. The digitised files are adapted from them under the same licence.
  Cite Lin *et al.* when you use them.
- **Provenance:** `data/digitised/README.md` documents the procedure. Each CSV header records:
  - the source page and panel;
  - the axis calibration of each digitisation pass;
  - the residuals.
  `data/digitised/check/` holds the verification overlays, and `data/digitised/scripts/` the extraction code.
- **Source PDFs:** not included. The extraction scripts expect the two Lin PDFs under `refs/`; download them from the
  DOI above.

## Layout

| Path | Content |
|---|---|
| `mc/engine.py` | GPU Monte Carlo engine (PyTorch): heat bath, over-relaxation, parallel tempering, exact Ewald dipoles (tin-foil boundary) on the real C2/c Gd lattice; checkpointing. `python mc/engine.py run mc/configs/<cfg>.json --out runs/<tag>` |
| `mc/analysis.py` | Entropy by thermodynamic integration from 60 K, susceptibility and heat-capacity estimators, demagnetising conversion |
| `mc/lswt.py`, `mc/lswt_entropy.py`, `mc/lswt_entropy_band.py` | Linear spin waves about the T → 0 states; harmonic Bose entropy correction and its spin-7/2 outer bound |
| `mc/lt_split_selected.py` | Luttinger–Tisza decomposition of the dipolar anisotropy at the selected point (in-plane vs interlayer bonds) |
| `mc/stage2_make.py`, `mc/stage2_multi_make.py`, `mc/prod_make.py`, `mc/si_make.py` | Generate the run configurations (fit grid, production, supplementary runs) in `mc/configs/` |
| `mc/stage2_score.py`, `mc/report_stage1.py` | Fit scoring (χ⊥, χ∥, T_N3) and the go/no-go gate |
| `mc/shape_from_S1.py` | Demagnetising-factor bound from the crystal photograph (Lin SI Fig. S1) |
| `mc/cutoff_vs_ewald.py`, `mc/validate_static.py` | Ewald validation and truncated-sum comparison |
| `pilot/` | Pilot calculations, including `lt_hsat.py` and the other Luttinger–Tisza analyses, the kill-panel benchmarks (`pilot/killpanel/`) and the superposition-model zero-field splitting (`pilot/spm_zfs/`) |
| `runs/<tag>/` | Outputs of every run: `results.npz`/`*.json` (observables per temperature and field), `n_final.npy` (final spin configurations), logs. Restart checkpoints are not included |
| `runs/*.sh`, `runs/*.out` | Launch scripts and console logs, kept verbatim as records; they contain the original machine's paths |
| `manuscript/scripts/results.py` | Computes every number quoted in the paper (`manuscript/numbers.json`) and draws Figs. 2–6 and the supplementary figures |
| `manuscript/scripts/fig1_structure.py`, `fig2_fit.py`, `figS1_shape.py`, `si_tables.py` | Fig. 1 (OVITO render of the Gd lattice), Fig. 2, Supplementary Fig. S1 (schematic of the demagnetising-factor bound), and the bodies of Supplementary Tables S8–S10 |
| `manuscript/scripts/cw_shared_c.py` | Curie–Weiss fits of the measured and the model susceptibility, with a separate and with a common Curie constant per field direction; writes `manuscript/cw_shared_c.json`, which `fig2_fit.py` reads |
| `manuscript/numbers.json` | All quoted numbers, as produced by `results.py` |
| `manuscript/figures/` | The figures as published in the submitted version |

Run tags:
- `stage2*`: the 576-spin fit grid.
- `prod576`: production at the selected point, J′/J = −0.10 and Θ_exch = −4.7 K.
- `branch576`: up and down field sweeps.
- `fss1296`, `fss2304`: finite-size runs.
- `fss1152_446`: zero-field ladder in a 4×4×6 box (twelve layers) at the selected point, the check on box thickness.
- `si_oxide`, `si_borate`: the two single-ion parameter sets.
- `val_*`, `validation`: engine validation.

## Reproducing the numbers and figures

```bash
pip install numpy scipy pandas matplotlib torch   # versions used: see below
cd manuscript/scripts
python results.py          # writes ../numbers.json and ../figures/*.pdf from runs/ and data/digitised/
python cw_shared_c.py      # writes ../cw_shared_c.json (Curie-Weiss fits, Fig. 2c)
python fig2_fit.py         # Fig. 2
python figS1_shape.py      # Supplementary Fig. S1
python fig1_structure.py ../figures/fig1_structure   # Fig. 1; needs OVITO 3.17.0 (pip install ovito)
```

- **Run location:** the scripts locate the archive root from their own path. Set `GDBO3_ROOT` to override it.
- **Hardware:** `results.py` runs on a CPU in a few minutes. New Monte Carlo runs need a CUDA GPU; the paper's runs
  used one NVIDIA RTX 3050 (6 GB).
- **Reproducibility check:** the archive was tested by re-running `results.py` from this copy and comparing the
  output with the published `numbers.json`.

## Versions

- **v1.3:** adds two runs requested in a pre-submission review. `stage2_ext2` extends the fit grid to Θ_exch = −5.3
  and −5.5 K and shows that the fit region is closed there; `fss1152_446` is a zero-field ladder in a 4×4×6 box
  (twelve layers) at the selected point. `results.py` gains `slab` (the thicker box against 4×4×3) and
  `lin_isentropes` (isentropes computed from the measured entropy of Lin's Fig. S10, compared with their
  demagnetisation traces and with the model), which write the new `numbers.json` keys `slab_446` and
  `lin_isentropes`. `fig2_fit.py` adds the new grid points to Fig. 2b. Fig. 1 is now an OVITO render of the Gd lattice
  (`fig1_structure.py`), and `figS1_shape.py` draws Supplementary Fig. S1. All other numbers and simulation outputs are
  unchanged from v1.2.
- **v1.2:** `results.py` no longer interpolates an isentrope across fields where it falls below 0.2 K, the lowest
  ladder temperature. In `numbers.json` (`compare_all.isentropes_all`), 28 Bose-corrected ratios at 0.5, 1.8 and 3.5 T
  that came from such interpolation are now null. The demagnetising-factor sensitivity of the 1.8 T ratio
  (`ratio_1p8T_Nm0.2_Np0.2`) is added. `si_tables.py` adds the 1.8 T column of Supplementary Table S10 and prints the
  table bodies when the LaTeX source is absent, as in this archive. Fig. 4b labels the T → 0 curve as a 0.05 K anneal.
  All other numbers and every simulation output are unchanged from v1.1.
- **v1.1:** adds `cw_shared_c.py` and its output `manuscript/cw_shared_c.json`. Every figure is redrawn for the journal's
  two-column layout. Fig. S2 gains the in-plane curve of the J′/J = −0.05, Θ = −5.1 K point. `numbers.json` and all
  simulation outputs are unchanged from v1.0.
- **v1.0:** first release.

## Software versions

Python 3.11.15, NumPy 2.4.6, SciPy 1.17.1, pandas 3.0.5, Matplotlib 3.11.1, PyTorch 2.13.0 (CUDA 13.0); OVITO 3.17.0
(Fig. 1 only).

## Licences

- **Code** (`*.py`, `*.sh`): MIT licence; see `LICENSE`.
- **Simulation outputs and figures:** CC BY 4.0; see `LICENSE-DATA`.
- **Digitised experimental curves** (`data/digitised/`): adapted from Lin *et al.* (2026), CC BY 4.0. Credit the
  original authors.

## Contact

Tomas Rojas (ORCID 0000-0001-5745-4255), CICIMA and Sede de Occidente, Universidad de Costa Rica,
tomas.rojas_s@ucr.ac.cr.
