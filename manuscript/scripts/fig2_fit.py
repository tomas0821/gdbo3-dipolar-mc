"""Fig. 2: (a) chi(T) along B_perp and B_par: Lin Fig. 3A vs model (best point, applied with fitted N);
(b) fit-grid map: chi rms and T_N3 over (J'/J, Theta_exch); (c) Theta_perp - Theta_par from CW fits (10-40 K) of the
demagnetisation-converted model vs N_perp, with Lin's value, the fitted N_perp, the photo bound and a ZFS band."""
import json, sys
import numpy as np
from scipy.optimize import curve_fit
from common import *
sys.path.insert(0, ROOT + '/mc')
import stage2_score as S2

S2.DIG = ROOT + '/data/digitised'
scores = json.load(open(ROOT + '/runs/stage2_multi/pts/scores.json'))
best = scores[0]
scores = scores + json.load(open(ROOT + '/runs/stage2_ext/pts/scores.json'))   # grid extension to -4.5, -4.3 K
ACCEPT = [x for x in scores if x['score'] <= 0.9]                                 # within the run-to-run scatter of the minimum
import glob
PROD = glob.glob(ROOT + '/runs/prod576/pts/main_*')[0]          # production run at the selected point
r = A.load(PROD)
cm = S2.chi_model(r)
sc = S2.score_run(PROD, S2.lin_chi())
Np, s = sc['chi']['N_perp'], sc['chi']['scale']
Np1 = sc['chi']['perp_only']['N_perp']
Nq = (1 - Np) / 2
fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.8), gridspec_kw=dict(wspace=0.72, width_ratios=[0.85, 1.75, 1.0]))
# (a)
a = ax[0]
for d, col, lab, N, comp in (('Bperp', C1, 'B⊥ (c*)', Np, 'c'), ('Bpar', C2, 'B∥', Nq, 'ab')):
    T, y = dig(f'Fig3A_chi_{d}.csv')
    sel = (T >= 1.9) & (T <= 21)
    a.plot(T[sel][::4], 1 / y[sel][::4], 'o', ms=2.4, mfc='none', mec=col, mew=0.5, zorder=1)
    if comp == 'c':
        Tm, x = cm['c'][0], cm['c'][1]
    else:
        Tm = cm['a'][0]; x = 0.5 * (cm['a'][1] + cm['b'][1])
    ok = Tm <= 21
    a.plot(Tm[ok], 1 / (s * A.chi_applied(x[ok], N)), '-', color=col, lw=1.5, label=lab, zorder=3)
a.set_xlim(0, 20); a.set_ylim(0, 3.4)
a.set_xlabel('T (K)'); a.set_ylabel('1/χ (mol Oe emu⁻¹)')
a.legend(loc='upper left', fontsize=7.5, handlelength=1.5)
a.text(0.97, 0.05, 'symbols: Lin Fig. 3A\nlines: model, applied', transform=a.transAxes, ha='right', fontsize=6.5, color=INK2)
panel_label(a, 'a')
# (b) score map
b = ax[1]
JP = sorted(set(x['jp'] for x in scores)); TH = sorted(set(x['th'] for x in scores))
M = np.full((len(TH), len(JP)), np.nan); TT = np.full_like(M, np.nan)
for x in scores:
    M[TH.index(x['th']), JP.index(x['jp'])] = 100 * x['chi']['rms']
    TT[TH.index(x['th']), JP.index(x['jp'])] = x['TN3']
im = b.imshow(M, origin='lower', aspect='auto', cmap='Blues_r', vmin=np.nanmin(M), vmax=min(np.nanmax(M), 6),
              extent=[-0.5, len(JP) - 0.5, -0.5, len(TH) - 0.5])
for i in range(len(TH)):
    for j in range(len(JP)):
        if not np.isfinite(TT[i, j]): continue
        b.text(j, i, f'{TT[i, j]:.2f}', ha='center', va='center', fontsize=6.5,
               color='white' if M[i, j] < np.nanmin(M) + 0.5 * (min(np.nanmax(M), 6) - np.nanmin(M)) else INK)
b.set_xticks(range(len(JP))); b.set_xticklabels([f'{v:g}' for v in JP], fontsize=6.5, rotation=60)
b.set_yticks(range(len(TH))); b.set_yticklabels([f'{v:g}' for v in TH], fontsize=7)
b.set_xlabel("J′/J"); b.set_ylabel(r'$\Theta_\mathrm{exch}$ (K)')
cb = fig.colorbar(im, ax=b, fraction=0.05, pad=0.02); cb.ax.set_title('χ rms\n(%)', fontsize=6.5, pad=3); cb.ax.tick_params(labelsize=6.5)
bi, bj = TH.index(best['th']), JP.index(best['jp'])
for x in ACCEPT:
    b.add_patch(plt.Rectangle((JP.index(x['jp']) - 0.5, TH.index(x['th']) - 0.5), 1, 1, fill=False, ec=C3, lw=1.0, ls='--'))
b.add_patch(plt.Rectangle((bj - 0.5, bi - 0.5), 1, 1, fill=False, ec=C4, lw=1.4))
b.set_title(r'numbers: $T_\mathrm{N3}$ (K), 576 spins', fontsize=7, color=INK2)
panel_label(b, 'b', x=-0.30)
# (c) Theta split vs N_perp, Eq. (3): intrinsic dipolar split (exact high-T -0.91 K; -0.84 ... -1.10 K over CW windows,
# Stage 1) minus the shape term (1.5 N_perp - 0.5) C_vol; outer band adds the two SPM single-ion sets (-0.08, +0.13 K).
c = ax[2]
Ns = np.linspace(0.3, 0.9, 61)
shape = (1.5 * Ns - 0.5) * CVOL
c.fill_between(Ns, -1.27 - 0.08 - shape, -0.84 + 0.13 - shape, color=C1, alpha=0.12, lw=0, label='+ single-ion\n(superposition model)')
c.fill_between(Ns, -1.27 - shape, -0.84 - shape, color=C1, alpha=0.30, lw=0, label='dipoles, Curie–Weiss\nwindows')
c.plot(Ns, -0.91 - shape, '-', color=C1, lw=1.3, label='dipoles, exact high-T')
c.axhline(-2.2, color=DATA, lw=1.0, ls='--'); c.text(0.32, -2.12, 'Lin: −2.2 K', fontsize=7, color=DATA, va='bottom')
NLO, NHI = 0.51, 0.63   # joint and chi_perp-only fits over three independent runs (576 grid, 576 production, 1296)
c.axvspan(NLO, NHI, color=C4, alpha=0.18, lw=0); c.axvline(Np, color=C4, lw=1.0)
c.text(NHI + 0.01, -3.45, f'χ(T) fits:\nN⊥ = {NLO:.2f}–{NHI:.2f}', fontsize=6.8, color=C4)
c.axvspan(0.3, 0.40, color='#d0d4da', alpha=0.6, lw=0); c.text(0.305, -3.3, 'excluded\nby photo', fontsize=6.8, color=INK2)
c.set_xlim(0.3, 0.9); c.set_ylim(-3.6, 1.7)
c.set_xlabel('N⊥ (N∥ = (1 − N⊥)/2)'); c.set_ylabel('apparent Θ⊥ − Θ∥, Eq. (3) (K)')
c.legend(loc='upper right', fontsize=6.5, handlelength=1.2, framealpha=0.9, borderaxespad=0.3)
panel_label(c, 'c', x=-0.24)
save(fig, 'fig2_fit')
print('prod', PROD, 'N_perp', Np, 'perp-only', Np1, 'scale', s, 'rms', sc['chi']['rms'])
print('Eq.3 split at fitted N (exact intrinsic):', -0.91 - (1.5 * Np - 0.5) * CVOL)
