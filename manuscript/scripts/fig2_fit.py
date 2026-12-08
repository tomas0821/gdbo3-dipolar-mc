"""Fig. 2: (a) chi(T) along B_perp and B_par: Lin Fig. 3A vs model (best point, applied with fitted N);
(b) fit-grid map: chi rms and T_N3 over (J'/J, Theta_exch); (c) Theta_perp - Theta_par vs N_perp, Eq. (3): exact
intrinsic split, the model's common-Curie-constant CW fits (cw_shared_c.json), the measured split with separate and with
a common Curie constant, the fitted N_perp, the photo bound and a ZFS band."""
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
scores = scores + json.load(open(ROOT + '/runs/stage2_ext2/pts/scores.json'))  # extension to -5.3, -5.5 K (Deep Review c-10)
ACCEPT = [x for x in scores if x['score'] <= 0.9]                                 # within the run-to-run scatter of the minimum
import glob
PROD = glob.glob(ROOT + '/runs/prod576/pts/main_*')[0]          # production run at the selected point
r = A.load(PROD)
cm = S2.chi_model(r)
sc = S2.score_run(PROD, S2.lin_chi())
Np, s = sc['chi']['N_perp'], sc['chi']['scale']
Np1 = sc['chi']['perp_only']['N_perp']
Nq = (1 - Np) / 2
fig = plt.figure(figsize=(6.2, 4.9))
gs = fig.add_gridspec(2, 2, width_ratios=[1.0, 1.55], height_ratios=[1, 1], wspace=0.42, hspace=0.62)
ax = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 0])]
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
a.legend(loc='upper left', fontsize=8.5, handlelength=1.5)
a.text(0.97, 0.05, 'symbols: measured\nlines: model', transform=a.transAxes, ha='right', fontsize=8.5, color=INK2)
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
        b.text(j, i, f'{TT[i, j]:.2f}', ha='center', va='center', fontsize=8.5,
               color='white' if M[i, j] < np.nanmin(M) + 0.5 * (min(np.nanmax(M), 6) - np.nanmin(M)) else INK)
b.set_xticks(range(len(JP))); b.set_xticklabels([f'{v:g}' for v in JP], fontsize=8.5, rotation=60)
b.set_yticks(range(len(TH))); b.set_yticklabels([f'{v:g}' for v in TH], fontsize=8.5)
b.set_xlabel("J′/J"); b.set_ylabel(r'$\Theta_\mathrm{exch}$ (K)')
cb = fig.colorbar(im, ax=b, fraction=0.05, pad=0.02); cb.ax.set_title('χ rms\n(%)', fontsize=8.5, pad=3); cb.ax.tick_params(labelsize=8.5)
bi, bj = TH.index(best['th']), JP.index(best['jp'])
for x in ACCEPT:
    b.add_patch(plt.Rectangle((JP.index(x['jp']) - 0.5, TH.index(x['th']) - 0.5), 1, 1, fill=False, ec=C3, lw=1.0, ls='--'))
b.add_patch(plt.Rectangle((bj - 0.5, bi - 0.5), 1, 1, fill=False, ec=C4, lw=1.4))
b.set_title(r'numbers: $T_\mathrm{N3}$ (K), 576 spins', fontsize=8.5, color=INK2)
panel_label(b, 'b', x=-0.22)
# (c) Theta split vs N_perp, Eq. (3): intrinsic dipolar split (exact high-T -0.91 K; -0.84 ... -1.10 K over CW windows,
# Stage 1) minus the shape term (1.5 N_perp - 0.5) C_vol; outer band adds the two SPM single-ion sets (-0.08, +0.13 K).
c = ax[2]
CW = json.load(open(ROOT + '/manuscript/cw_shared_c.json'))
NPC = 0.5104
intr = [o['shared']['split'] + (1.5 * NPC - 0.5) * CVOL for run in CW['model_at_Nperp_0.5104'].values()
        for w, o in run.items() if w in ('10-40K', '10-50K')]
ILO, IHI = min(intr), max(intr)                        # intrinsic split, common-C fits of the model (3 runs, 2 windows)
DLO = min(CW[w]['mean']['shared']['split'] for w in ('10-40K', '10-50K'))
DHI = max(CW[w]['mean']['shared']['split'] for w in ('10-40K', '10-50K'))
Ns = np.linspace(0.3, 0.9, 61)
shape = (1.5 * Ns - 0.5) * CVOL
c.fill_between(Ns, ILO - 0.08 - shape, IHI + 0.13 - shape, color=C1, alpha=0.12, lw=0, label='+ single-ion term')
c.fill_between(Ns, ILO - shape, IHI - shape, color=C1, alpha=0.30, lw=0, label='model, CW fits, common C')
c.plot(Ns, -0.91 - shape, '-', color=C1, lw=1.3, label='dipoles, exact high-T')
c.axhspan(DLO, DHI, color=DATA, alpha=0.35, lw=0, label='measured, common C')
c.axhline(-2.2, color=DATA, lw=1.0, ls='--', label='measured, separate C')
NLO, NHI = 0.51, 0.63   # joint and chi_perp-only fits over three independent runs (576 grid, 576 production, 1296)
c.axvspan(NLO, NHI, color=C4, alpha=0.18, lw=0); c.axvline(Np, color=C4, lw=1.0)
c.text(NHI + 0.01, 1.2, f'χ(T) fits:\nN⊥ = {NLO:.2f}–{NHI:.2f}', fontsize=8.5, color=C4, va='top')
c.axvspan(0.3, 0.40, color='#d0d4da', alpha=0.6, lw=0); c.text(0.305, -3.45, 'excluded\nby photo', fontsize=8.5, color=INK2)
c.set_xlim(0.3, 0.9); c.set_ylim(-3.6, 1.7)
c.set_xlabel('N⊥ (N∥ = (1 − N⊥)/2)'); c.set_ylabel('Θ⊥ − Θ∥ (K)')
c.legend(loc='upper left', bbox_to_anchor=(1.06, 1.0), fontsize=8.5, handlelength=1.6, borderaxespad=0)
panel_label(c, 'c', x=-0.22)
save(fig, 'fig2_fit')
print('prod', PROD, 'N_perp', Np, 'perp-only', Np1, 'scale', s, 'rms', sc['chi']['rms'])
print('Eq.3 split at fitted N (exact intrinsic):', -0.91 - (1.5 * Np - 0.5) * CVOL)
