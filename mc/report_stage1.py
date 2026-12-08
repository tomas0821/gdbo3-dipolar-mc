"""Stage-1 validation report: compares engine runs in runs/val_* with the pilots, and writes figures/stage1_*.png plus
runs/validation/stage1_report.txt.   Usage (project root): ~/.venvs/umlip/bin/python mc/report_stage1.py
"""
import os, sys, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analysis as A

C1, C2, C3, C4 = '#257de0', '#f47230', '#00b894', '#f2a600'
INK, INK2, GRID = '#191919', '#666666', '#e6e6e6'
plt.rcParams.update({'font.size': 9.5, 'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2,
                     'ytick.color': INK2, 'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.8,
                     'axes.spines.top': False, 'axes.spines.right': False, 'lines.linewidth': 2,
                     'legend.frameon': False, 'savefig.dpi': 200, 'savefig.bbox': 'tight'})
OUT = []


def say(s=''):
    print(s); OUT.append(s)


def eb(ax, x, y, e, c, lab=None, **kw):
    ax.errorbar(x, y, yerr=e, fmt='-o', color=c, ms=4, mec='white', mew=0.8, elinewidth=1, capsize=0, label=lab, **kw)


def group(r, g):
    return np.where(r.group == g)[0]


def title(ax, s):
    ax.set_title(s, fontsize=9.5, color=INK, loc='left')


# ------------------------------------------------------------------ 1. pilot reproduction + box effect
rp, rb = A.load('runs/val_repro_real_pilot'), A.load('runs/val_box443_pilot')
pil = np.load('pilot/real_pilot_realm015.npz')
Bs = float(rp.d['Bsat_cl'])
say('== 1. real_pilot reproduction (engine, 4x6x2, pilot conventions) and box effect (4x4x3)')
say(f'   engine run {rp.meta["elapsed_min"]:.1f} min vs pilot 28.4 min (1706 s); box443 {rb.meta["elapsed_min"]:.1f} min')
fig, ax = plt.subplots(1, 3, figsize=(13.5, 3.6))
for r, lab, c in [(rp, 'engine 4×6×2 (repro)', C1), (rb, 'engine 4×4×3 (commensurate)', C3)]:
    g = group(r, 0); C, Ce = r.C()
    eb(ax[0], r.T[g], C[g], Ce[g], c, lab)
ax[0].plot(pil['T0'], pil['C'][:len(pil['T0'])], 's', color=C2, ms=4.5, mec='white', label='pilot 4×6×2')
ax[0].axvline(1.77, color=INK2, lw=1, ls='--'); ax[0].set_xlabel('T (K)'); ax[0].set_ylabel('C / N k_B (B = 0)')
ax[0].legend(fontsize=8, loc='lower left'); title(ax[0], 'Zero-field C(T), independent anneals')
g = group(rp, 0); C, Ce = rp.C(); Cp = pil['C'][:len(pil['T0'])]
hi = rp.T[g] >= 0.6
z = (C[g] - Cp) / np.maximum(Ce[g], 1e-9)
say(f'   C(T>=0.6 K): engine-pilot z-scores (engine jackknife error only): median |z| = {np.median(np.abs(z[hi])):.1f}, '
    f'max |z| = {np.abs(z[hi]).max():.1f}; mean |dC| = {np.abs(C[g]-Cp)[hi].mean():.3f}')
for lab, (r, gi) in {'repro 4x6x2': (rp, 0), 'box 4x4x3': (rb, 0)}.items():
    C, Ce = r.C(); gg = group(r, gi); sel = (r.T[gg] >= 1.2)
    k = np.argmax(C[gg][sel]); say(f'   upper C peak ({lab}): T = {r.T[gg][sel][k]:.2f} K, C = {C[gg][sel][k]:.2f} +- {Ce[gg][sel][k]:.2f}')
m_p = pil['m'][len(pil['T0']):]
for j, (Tq, axq, lab, c) in enumerate([(0.4, 2, 'c*, 0.4 K', C1), (0.7, 2, 'c*, 0.7 K', C2), (0.4, 0, 'a, 0.4 K', C3)]):
    for r, ls, mk, rl in [(rp, '-', 'o', 'repro'), (rb, ':', 'D', '4×4×3')]:
        idx = np.where((r.group > 0) & (np.isclose(r.T, Tq)) & (r.axis == axq))[0]
        idx = idx[np.argsort(r.B[idx])]
        m, me = r.m()
        ax[1 if axq == 2 else 2].errorbar(r.B[idx] / Bs, m[idx], yerr=me[idx], fmt=ls + mk, color=c, ms=3.5, mec='white', mew=0.6,
                                          label=f'{lab} {rl}', lw=1.6)
        if rl == 'repro':
            mp = m_p[j * 19:(j + 1) * 19]
            ax[1 if axq == 2 else 2].plot(r.B[idx] / Bs, mp, 'x', color=INK2, ms=5, label='pilot' if j in (0, 2) else None)
            d = m[idx] - mp
            say(f'   m(b) {lab}: engine-pilot max |dm| = {np.abs(d).max():.3f} (at b={r.B[idx][np.argmax(np.abs(d))]/Bs:.2f}); '
                f'median |dm| = {np.median(np.abs(d)):.4f}')
        pl = (r.B[idx] / Bs > 0.25) & (r.B[idx] / Bs < 0.46)
        if axq == 2:
            say(f'   plateau {lab} [{rl}]: m(b=0.25..0.46) = {m[idx][pl].min():.3f}..{m[idx][pl].max():.3f}; '
                f'step (first b with m>0.45) = {r.B[idx][np.argmax(m[idx] > 0.45)]/Bs:.2f}')
for a_ in ax[1:]:
    a_.axhline(1 / 3, color=INK2, lw=1, ls='--'); a_.set_xlabel('b = B / B_sat,cl'); a_.set_ylabel('m / m_sat'); a_.legend(fontsize=7.5)
title(ax[1], 'M(B ∥ c*): engine vs pilot, two boxes'); title(ax[2], 'M(B ∥ a), 0.4 K')
fig.savefig('figures/stage1_repro_box.png'); plt.close(fig)

# ------------------------------------------------------------------ 2. T -> 0 reproduction + box effect
say('\n== 2. real_T0 reproduction and box effect (0.05 K, energetic plateau edges)')
r0, r0b = A.load('runs/val_repro_real_T0'), A.load('runs/val_box443_T0')
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
for r, lab, c in [(r0, '4×6×2', C1), (r0b, '4×4×3', C3)]:
    idx = np.where((np.isclose(r.T, 0.05)) & (r.axis == 2) & (r.group == 1))[0]; idx = idx[np.argsort(r.B[idx])]
    m, me = r.m(); e, ee = r.e(); b = r.B[idx] / Bs
    eb(ax[0], b, m[idx], me[idx], c, f'B ∥ c*, 0.05 K, {lab}')
    pl = (b > 0.24) & (b < 0.49) & (np.abs(m[idx] - 1 / 3) < 0.02)
    cf = np.polyfit(b[pl], e[idx][pl], 1)
    de = e[idx] - np.polyval(cf, b)
    hi = m[idx] > 0.45
    ax[1].plot(b, de, 'o', color=c, ms=4.5, mec='white', label=f'{lab}')
    # upper edge: where the high-m branch crosses the uud line (linear interpolation of de on the high-m replicas)
    bh, dh = b[hi], de[hi]
    cross = np.nan
    for k in range(len(bh) - 1):
        if dh[k] > 0 >= dh[k + 1]:
            cross = bh[k] + dh[k] * (bh[k + 1] - bh[k]) / (dh[k] - dh[k + 1])
    lo = b[np.argmax(m[idx] > 0.32)]
    say(f'   {lab}: plateau m = {m[idx][pl].min():.3f}..{m[idx][pl].max():.3f} for b in {b[pl].min():.2f}..{b[pl].max():.2f}; '
        f'jump at b = {b[np.argmax(hi)]:.2f}; dE(high-m - uud) at first high-m b: {dh[0]:+.3f} K; '
        f'energy-crossing upper edge b = {cross:.3f}; lower edge (m>0.32) b ~ {lo:.2f}')
    say(f'      dE per b (high-m replicas): ' + ' '.join(f'{x:.2f}:{y:+.3f}' for x, y in zip(bh, dh)))
    idxa = np.where((np.isclose(r.T, 0.05)) & (r.axis == 0))[0]; idxa = idxa[np.argsort(r.B[idxa])]
    ax[0].plot(r.B[idxa] / Bs, m[idxa], ':', color=c, lw=1.5, label=f'B ∥ a, {lab}')
pil0 = np.load('pilot/real_pilot_T0m015.npz')
ax[0].plot(pil0['Bf'] / Bs, pil0['m'][2:2 + 25], 'x', color=INK2, ms=5, label='pilot 4×6×2')
ax[0].axhline(1 / 3, color=INK2, lw=1, ls='--'); ax[0].set_xlabel('b'); ax[0].set_ylabel('m / m_sat'); ax[0].legend(fontsize=7.5)
ax[1].axhline(0, color=INK2, lw=1); ax[1].set_xlim(0.40, 0.82); ax[1].set_xlabel('b'); ax[1].set_ylabel('E/N − E_uud(b) (K)')
ax[1].legend(fontsize=8)
title(ax[0], 'T → 0 plateau, two boxes'); title(ax[1], 'Upper edge: high-m branch vs uud line')
fig.savefig('figures/stage1_T0_box.png'); plt.close(fig)

# ------------------------------------------------------------------ 3. idealised lattice limit
say('\n== 3. idealised-lattice limit vs pilot/dip_pilot (J\'/J = -0.25)')
ri = A.load('runs/val_ideal_dip'); pd = np.load('pilot/dip_pilot_rm025dip.npz')
Bsi = float(ri.d['Bsat_cl'])
C, Ce = ri.C(); g = group(ri, 0)
Cp = pd['C'][:len(pd['T0'])]
say(f'   zero-field C: max |dC| = {np.abs(C[g]-Cp).max():.3f}, median |z| = {np.median(np.abs((C[g]-Cp)/Ce[g])):.1f}; '
    f'upper peak (T > 1.2 K) engine T = {ri.T[g][ri.T[g] > 1.2][np.argmax(C[g][ri.T[g] > 1.2])]:.2f} K '
    f'(pilot {pd["T0"][pd["T0"] > 1.2][np.argmax(Cp[pd["T0"] > 1.2])]:.2f} K)')
m, me = ri.m(); mp = pd['m'][len(pd['T0']):]
fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
eb(ax[0], ri.T[g], C[g], Ce[g], C1, 'engine'); ax[0].plot(pd['T0'], Cp, 'x', color=INK2, ms=6, label='pilot')
ax[0].set_xscale('log'); ax[0].set_xticks([0.3, 0.5, 1, 2, 3]); ax[0].set_xticklabels(['0.3', '0.5', '1', '2', '3']); ax[0].minorticks_off()
ax[0].set_xlabel('T (K)'); ax[0].set_ylabel('C / N k_B'); ax[0].legend()
for j, (Tq, c) in enumerate([(0.35, C1), (0.5, C2), (0.7, C3)]):
    idx = np.where((ri.group == 1) & np.isclose(ri.T, Tq))[0]; idx = idx[np.argsort(ri.B[idx])]
    eb(ax[1], ri.B[idx] / Bsi, m[idx], me[idx], c, f'{Tq} K engine')
    ax[1].plot(ri.B[idx] / Bsi, mp[j * 17:(j + 1) * 17], 'x', color=INK2, ms=5, label='pilot' if j == 0 else None)
    d = m[idx] - mp[j * 17:(j + 1) * 17]
    say(f'   m(b) {Tq} K: max |dm| = {np.abs(d).max():.3f}, median |dm| = {np.median(np.abs(d)):.4f}')
ax[1].axhline(1 / 3, color=INK2, lw=1, ls='--'); ax[1].set_xlabel('b'); ax[1].set_ylabel('m / m_sat'); ax[1].legend(fontsize=7.5)
title(ax[0], "Ideal lattice, J′/J = −0.25: engine vs pilot"); title(ax[1], 'M(B ∥ c*)')
fig.savefig('figures/stage1_ideal.png'); plt.close(fig)

def section4():
    global rb
    # ------------------------------------------------------------------ 4. production features
    say('\n== 4. production-feature run (4x4x3, accurate Ewald, MH on-site, 2 OR, PT)')
    rf = A.load('runs/val_features')
    say(f'   {rf.meta["Rn"]} replicas, {rf.meta["elapsed_min"]:.1f} min, sweeps {rf.meta["sweeps"]}')
    pairs, att, acc = rf.d['pt_pairs'], rf.d['pt_att'], rf.d['pt_acc']
    pa = acc / np.maximum(att, 1)
    for g in (0, 1, 2):
        sel = np.isin(pairs[:, 0], group(rf, g))
        low = sel & (rf.T[pairs[:, 0]] <= 0.6)
        say(f'   PT group {g}: acceptance min {pa[sel].min():.2f}, median {np.median(pa[sel]):.2f}; T<=0.6 K min {pa[low].min() if low.any() else np.nan:.2f}')
    C, Ce = rf.C()
    Ozl, Ozle = rf.mean('Ozl'); Oxyl, Oxyle = rf.mean('Oxyl'); Oz, _ = rf.mean('Oz'); Oxy, _ = rf.mean('Oxy')
    Uz, Uze = rf.binder('Oz'); Uxy, Uxye = rf.binder('Oxy')   # coherent order parameters (layer-rms Binder self-averages to 2/3)
    mabs = rf.mean('mabs')[0]
    fig, ax = plt.subplots(2, 3, figsize=(14, 7.2))
    for cp, c in [(0, C1), (1, C3)]:
        g = np.where((rf.group == 0) & (rf.copy == cp))[0]; lo = rf.T[g] <= 3.0
        eb(ax[0, 0], rf.T[g][lo], C[g][lo], Ce[g][lo], c, f'PT ladder copy {cp}')
        ax[0, 1].plot(rf.T[g][lo], Oz[g][lo], '-', color=c, label=f'O_z, copy {cp}')
        ax[0, 1].plot(rf.T[g][lo], Oxy[g][lo], '--', color=c, label=f'O_xy, copy {cp}')
        ax[0, 1].plot(rf.T[g][lo], mabs[g][lo], ':', color=c, label=f'|m|, copy {cp}')
        ax[0, 2].plot(rf.T[g][lo], Uz[g][lo], '-', color=c, label=f'U(O_z), copy {cp}')
        ax[0, 2].plot(rf.T[g][lo], Uxy[g][lo], '--', color=c, label=f'U(O_xy), copy {cp}')
    gb = group(rb, 0); Cb, Cbe = rb.C()
    ax[0, 0].plot(rb.T[gb], Cb[gb], 'x', color=INK2, ms=5, label='independent anneals (4×4×3)')
    ax[0, 0].axvline(1.77, color=INK2, lw=1, ls='--'); ax[0, 0].set_xlabel('T (K)'); ax[0, 0].set_ylabel('C / N k_B (B = 0)'); ax[0, 0].legend(fontsize=7.5)
    ax[0, 1].set_xlabel('T (K)'); ax[0, 1].set_ylabel('order parameter'); ax[0, 1].legend(fontsize=7)
    ax[0, 2].set_xlabel('T (K)'); ax[0, 2].set_ylabel('Binder U = 1 − ⟨O⁴⟩/3⟨O²⟩²'); ax[0, 2].legend(fontsize=7, loc='upper right', bbox_to_anchor=(1.0, 0.94))
    for yv, tx in [(2/3, 'ordered 2/3'), (0.5, 'O_xy disordered 1/2'), (1/3, 'O_z disordered 1/3')]:
        ax[0, 2].axhline(yv, color=INK2, lw=0.8, ls=':'); ax[0, 2].text(2.95, yv + 0.008, tx, ha='right', fontsize=7.5, color=INK2)
    title(ax[0, 0], 'Zero field, parallel tempering'); title(ax[0, 1], 'Three-sublattice order (coherent) and |m|'); title(ax[0, 2], 'Binder cumulants (576 spins)')
    for cp in (0, 1):
        g = np.where((rf.group == 0) & (rf.copy == cp))[0]
        pk = (rf.T[g] > 1.2) & (rf.T[g] < 2.5)
        say(f'   copy {cp}: upper C peak T = {rf.T[g][pk][np.argmax(C[g][pk])]:.3f} K (C = {C[g][pk].max():.2f}); '
            f'C(0.3..0.6 K) = ' + ' '.join(f'{t:.2f}:{x:.2f}' for t, x in zip(rf.T[g], C[g]) if t <= 0.61 and abs((t * 100) % 5) < 1.5))
        for Tq in (0.3, 0.5, 0.88, 1.2, 1.5, 1.77, 2.0, 2.5):
            k = g[np.argmin(np.abs(rf.T[g] - Tq))]
            say(f'      T={rf.T[k]:.3f}: C={C[k]:.3f}+-{Ce[k]:.3f} Ozl={Ozl[k]:.3f} Oxyl={Oxyl[k]:.3f} Oz(coh)={Oz[k]:.3f} '
                f'Oxy(coh)={Oxy[k]:.3f} Uz={Uz[k]:.3f} Uxy={Uxy[k]:.3f} |m|={rf.mean("mabs")[0][k]:.4f}')
    # chi along a, b, c*
    g = group(rf, 1)
    T = rf.T[g]
    Tu = np.unique(T)
    say('   chi from zero-field fluctuations (8 PT copies, 2-40 K), CW fits of 1/chi_int:')
    expected = {}
    sys.path.insert(0, 'mc'); import engine as E
    lat = E.make_lattice({'kind': 'real', 'cells': [4, 4, 3]})
    mod = E.Model(lat, dict(theta_exch=-4.9, jp_over_j=-0.15, ewald='accurate'), 'cpu')
    Wf = mod.W.copy()
    for i in range(lat.N):
        Wf[i, :, i, :] = 0
    for a, nm in enumerate('abc'):
        expected[nm] = -np.einsum('iaja->a', Wf)[a] / (3 * lat.N)
    for nm, c in [('a', C2), ('b', C3), ('c', C1)]:
        x, xe = rf.chi(nm)
        chi = np.array([A.chi_emu_per_mol(x[g][T == t]).mean() for t in Tu])
        chie = np.array([np.sqrt((A.chi_emu_per_mol(xe[g][T == t]) ** 2).sum()) / (T == t).sum() for t in Tu])
        th_eff = Tu - A.CURIE_EMU / chi   # effective Curie-Weiss temperature, T - C/chi
        ax[1, 0].errorbar(Tu, th_eff, yerr=A.CURIE_EMU * chie / chi ** 2, fmt='o', color=c, ms=3.5, mec='white', mew=0.6, elinewidth=1,
                          label=f'{nm}{"*" if nm == "c" else ""}')
        ax[1, 0].axhline(expected[nm], color=c, lw=1, ls='--')
        for (t1, t2), ls in [((10, 40), '-'), ((20, 40), ':')]:
            s = (Tu >= t1) & (Tu <= t2)
            p = np.polyfit(Tu[s], 1 / chi[s], 1, w=chi[s] ** 2 / chie[s])
            th = -p[1] / p[0]
            say(f'      {nm}{"*" if nm == "c" else " "}: CW {t1}-{t2} K: Theta = {th:+.3f} K, C = {1/p[0]:.3f} emu K/mol '
                f'(exact high-T Theta_int = {expected[nm]:+.3f} K; quantum Curie C = {A.CURIE_EMU:.3f})')
    say(f'      expected intrinsic anisotropy Theta_a - Theta_c* = {expected["a"]-expected["c"]:+.3f} K, Theta_b - Theta_c* = {expected["b"]-expected["c"]:+.3f} K')
    ax[1, 0].set_xlabel('T (K)'); ax[1, 0].set_ylabel('Θ_eff = T − C/χ_int (K), tin-foil'); ax[1, 0].legend(fontsize=8, title='axis (dashed: exact high-T Θ)', title_fontsize=7.5, loc='upper left'); ax[1, 0].set_ylim(-6.4, -1.6); ax[1, 0].set_xscale('log'); ax[1, 0].set_xticks([2, 5, 10, 20, 40]); ax[1, 0].set_xticklabels(['2', '5', '10', '20', '40']); ax[1, 0].minorticks_off()
    title(ax[1, 0], 'Intrinsic χ anisotropy along a, b, c*')
    # entropy
    for g, lab, c in [(0, 'B = 0 (copy 0)', C1), (2, 'B ∥ c*, b = 0.35', C2)]:
        idx = group(rf, g); idx = idx[rf.copy[idx] == 0]
        e, ee = rf.e()
        h = 2 * 0.67171 * rf.B[idx][0] * np.sqrt(15.75)
        Ts, S = A.entropy_ladder(rf.T[idx], e[idx], h, float(rf.d['w2_per_spin']))
        ax[1, 1].plot(Ts, S, '-', color=c, label=lab)
        say(f'   entropy {lab}: S(60 K) = {S[-1]:.4f} (ln 4pi = {np.log(4*np.pi):.4f}); S(10 K) = {np.interp(10, Ts, S):.3f}; '
            f'S(1.77 K) = {np.interp(1.77, Ts, S):.3f}; S(0.9 K) = {np.interp(0.9, Ts, S):.3f}; S(0.3 K) = {S[0]:.3f} k_B per spin')
    ax[1, 1].set_xscale('log'); ax[1, 1].set_xlabel('T (K)'); ax[1, 1].set_ylabel('S / N k_B (classical, from 60 K)'); ax[1, 1].legend(fontsize=8)
    ax[1, 1].set_xticks([0.3, 1, 3, 10, 60]); ax[1, 1].set_xticklabels(['0.3', '1', '3', '10', '60']); ax[1, 1].minorticks_off()
    title(ax[1, 1], 'Entropy from E/T² integration')
    # branches
    m, me = rf.m()
    for kind, lab, c in [(2, 'up', C1), (3, 'down', C2)]:
        idx = np.where(rf.kind == kind)[0]
        bb = np.unique(rf.B[idx])
        mm = np.array([m[idx][rf.B[idx] == x].mean() for x in bb]); ms_ = np.array([m[idx][rf.B[idx] == x].std() for x in bb])
        ax[1, 2].errorbar(bb / Bs, mm, yerr=ms_, fmt='-o', color=c, ms=4, mec='white', mew=0.6, elinewidth=1, label=f'{lab} branch (4 chains)')
        say(f'   branch {lab} at 0.4 K: ' + ' '.join(f'{x/Bs:.2f}:{y:.3f}' for x, y in zip(bb, mm)))
    gi = np.where((rf.group == 5))[0]
    if len(gi):
        gi = gi[np.argsort(rf.B[gi])]
        ax[1, 2].plot(rf.B[gi] / Bs, m[gi], ':', color=INK2, lw=1.4, label='independent anneals, 0.05 K')
    ax[1, 2].axhline(1 / 3, color=INK2, lw=1, ls='--'); ax[1, 2].set_xlabel('b'); ax[1, 2].set_ylabel('m / m_sat'); ax[1, 2].legend(fontsize=7.5)
    ax[1, 2].set_xlim(0.35, 0.75)
    title(ax[1, 2], 'Field branches at 0.4 K (hysteresis)')
    fig.tight_layout(); fig.savefig('figures/stage1_features.png'); plt.close(fig)


if os.path.exists("runs/val_features/results.npz"):
    section4()
open('runs/validation/stage1_report.txt', 'w').write('\n'.join(OUT) + '\n')
