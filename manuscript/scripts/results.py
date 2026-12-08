import os, json
"""Production analysis: every number quoted in the Results comes from here (-> manuscript/numbers.json) and every
results figure is drawn here.  Runs (mc/multi.py, split per point):
  runs/prod576/pts/main_*    576 spins: zero-field ladders, 23 fixed-internal-field ladders B || c*, T->0 / 2 K / finite-T grids
  runs/prod576/pts/j2*_*, alt_*  sensitivity points (chi, C, T->0, 2 K)
  runs/fss1296/pts/*, runs/fss2304/pts/main_*   finite size
  runs/branch576/pts/main_*  up/down field branches at 0.4 and 0.15 K
Conventions: internal fields B_int (tin-foil Ewald); applied B_app = f B_int + N mu0 Ms m with f = 1 (S_C mapping) or
S/S_C (S-scaled bracket); mu0 Ms = 1.444 T for 7 muB/Gd; N_par = (1 - N_perp)/2.  Entropy S_q = S_cl + ln 8 - ln 4 pi."""
import glob, json, sys
import numpy as np
from common import *
sys.path.insert(0, ROOT + '/mc')
import stage2_score as S2
S2.DIG = DIG

R = 8.314462618
OUT = {}


def one(pat):
    g = sorted(glob.glob(ROOT + '/runs/' + pat))
    return g[0] if g else None


def groups(r):
    """[(gid, cfg-group dict)] in order, from the split summary."""
    reps = r.meta['config']['replicas']
    gids = sorted(set(int(g) for g in r.group))
    assert len(reps) == len(gids), (len(reps), len(gids))
    return list(zip(gids, reps))


def gsel(r, kind, axis=None, B=None, T=None, tkey=None):
    out = []
    for gid, g in groups(r):
        if g['kind'] != kind: continue
        if axis is not None and g.get('axis', 'c') != axis: continue
        if B is not None and not np.isclose(float(g.get('B', -1)), B): continue
        if T is not None and list(np.atleast_1d(g['T'])) != list(np.atleast_1d(T)): continue
        if tkey is not None and (not isinstance(g['T'], dict) or tkey not in g['T']): continue
        out.append(gid)
    return out


def hK(B):
    return 2 * 0.67171 * B * sqrt(15.75)


def Bapp(Bint, m, N, scl='SC'):
    """S_C mapping: moment g muB S_C (demag field N mu0 Ms m / F_S), unscaled fields; S scaling: moment g muB S,
    fields x F_S = S/S_C."""
    if scl == 'SC':
        return Bint + N * MU0MS * m / F_S
    return Bint * F_S + N * MU0MS * m


def Mmu(m, scl='SC'):
    """Magnetisation in muB per Gd: g muB S_C m (S_C mapping) or g muB S m (S scaling)."""
    return 7.0 * m / (F_S if scl == 'SC' else 1.0)


# ------------------------------------------------------------------------------------------------ load
MAIN = one('prod576/pts/main_*')
rM = A.load(MAIN)
OUT['main_point'] = MAIN.split('/')[-1]
OUT['J_mK'] = float(rM.d['J']) * 1e3; OUT['Jp_mK'] = float(rM.d['Jp']) * 1e3; OUT['Bsat_cl'] = float(rM.d['Bsat_cl'])
cfgm = rM.meta['config']['model'] if 'model' in rM.meta['config'] else {}
data = S2.lin_chi()
sc = S2.score_run(MAIN, data)
Np = sc['chi']['N_perp']; Nq = (1 - Np) / 2; scale = sc['chi']['scale']
OUT['prod_fit'] = dict(N_perp=Np, scale=scale, rms=sc['chi']['rms'], rms_perp=sc['chi']['rms_perp'],
                       rms_par=sc['chi']['rms_par'], perp_only=sc['chi']['perp_only'], TN3_576=sc['TN3'],
                       edges_int=sc['edges_int'], edges_app_SC=sc['edges_app_SC'], edges_app_S=sc['edges_app_S'],
                       plateau_a=sc['plateau_a'])
print('main', OUT['main_point'], 'N_perp', Np, 'TN3', sc['TN3'], 'edges', sc['edges_int'], sc['edges_app_S'], sc['edges_app_SC'])
e_, _ = rM.e(); m_, me_ = rM.m(); C_, Ce_ = rM.C()

# ------------------------------------------------------------------------------------------------ field ladders -> S, m, C(T, B_int)
g0 = gsel(rM, 'tladder', B=0.0, tkey='dlnT')[0]
fl = [(float(g['B']), gid) for gid, g in groups(rM) if g['kind'] == 'tladder' and float(g['B']) > 0]
fl.sort()
w2 = float(rM.d['w2_per_spin'])
# Curie-Weiss temperature of the coupling matrix along c* (tin-foil, internal field) for the in-field entropy anchor
import lswt as _LS
_W = np.asarray(_LS.build(MAIN)[3]); _N = _W.shape[0] // 3; _Wzz = _W.reshape(_N, 3, _N, 3)[:, 2, :, 2].copy()
np.fill_diagonal(_Wzz, 0.0); THETA_C = float(-_Wzz.sum() / _N / 3); del _W, _Wzz
OUT['theta_cstar_model_K'] = THETA_C


def ladder_arrays(gid, B):
    T, e, _ = ladder(rM, gid, (e_, np.zeros_like(e_)))
    _, m, _ = ladder(rM, gid, (m_, me_))
    _, C, Ce = ladder(rM, gid, (C_, Ce_))
    Ts, S = A.entropy_ladder(T, e, hK(B), w2, theta=THETA_C if B > 0 else 0.0)
    return T, S, m, C, Ce


Tz, Sz, mz, Cz, Cez = ladder_arrays(g0, 0.0)
Tc = ladder(rM, fl[0][1], (e_, e_))[0]
BINT = np.array([0.0] + [b for b, _ in fl])
SG = np.zeros((len(BINT), len(Tc))); MG = np.zeros_like(SG); CG = np.zeros_like(SG)
lnT = np.log(Tc)
SG[0] = np.interp(lnT, np.log(Tz), Sz); MG[0] = 0.0; CG[0] = np.interp(lnT, np.log(Tz), Cz)
for i, (b, gid) in enumerate(fl):
    T, S, m, C, _ = ladder_arrays(gid, b)
    assert np.allclose(T, Tc)
    SG[i + 1], MG[i + 1], CG[i + 1] = S, m, C
SQ = SG + np.log(8) - np.log(4 * pi)        # quantum-offset entropy per spin (kB)
# harmonic Bose correction dS(T, B_int) from mc/lswt_entropy.py (spin waves about the T -> 0 state at each ladder field)
DG = np.zeros_like(SG)
_lj = MAIN + '/lswt_entropy.json'
if os.path.exists(_lj):
    _L = json.load(open(_lj))
    _LB = np.array(_L['B_int']); _LT = np.array(_L['T']); _LD = np.array(_L['dS'])
    for i, b in enumerate(BINT):
        k = int(np.argmin(np.abs(_LB - b)))
        assert abs(_LB[k] - b) < 1e-6, (b, _LB[k])
        DG[i] = np.interp(lnT, np.log(_LT), _LD[k])
        DG[i][Tc > _LT[-1]] = _LD[k][-1] * (_LT[-1] / Tc[Tc > _LT[-1]]) ** 2   # high-T tail (omega/T)^2 (round-3 R1)
    OUT['bose_dS_at'] = {f'{b:g}T': {f'{t:g}K': float(np.interp(np.log(t), np.log(_LT), _LD[int(np.argmin(np.abs(_LB - b)))]))
                                      for t in (0.5, 0.9, 1.5, 2.5)} for b in (0.0, 1.0, 2.0, 3.0, 5.0, 7.0, 9.0) if np.min(np.abs(_LB - b)) < 1e-6}
SQc = SQ + DG                                 # quantum-corrected (harmonic) entropy per spin (kB)
# low-temperature edge of the harmonic correction (spin-S spectrum at the physical field; mc/lswt_entropy_band.py)
# Used only above saturation (B_int >= 4 T): below it the spin-S state at the same field is a different phase, and the
# text brackets the entropy by the classical and corrected values instead.
SQclo = None
_parts = sorted(glob.glob(MAIN + '/lswt_entropy_band_part*.json'))
if _parts:
    _BB = dict(B_int=[], dS_lo=[], dS_hi=[], w_min_cl=[], w_min_q=[])
    for _f in _parts:
        _d = json.load(open(_f)); _BB['T'] = _d['T']
        for _k in ('B_int', 'dS_lo', 'dS_hi', 'w_min_cl', 'w_min_q'):
            _BB[_k] += _d[_k]
    _BBB = np.array(_BB['B_int']); _BBT = np.array(_BB['T']); _BBL = np.array(_BB['dS_lo'])
    _BBH = np.array(_BB['dS_hi'])
    DGlo = DG.copy()
    for i, b in enumerate(BINT):
        if b < 4.0 - 1e-9:
            continue
        k = int(np.argmin(np.abs(_BBB - b)))
        assert abs(_BBB[k] - b) < 1e-6, (b, _BBB[k])
        DGlo[i] = np.interp(lnT, np.log(_BBT), _BBL[k], right=_BBL[k][-1])
    SQclo_full = SQ + DGlo                         # unrestricted: carries the non-vanishing high-T offset (outer bound)
    SQclo = SQclo_full.copy()
    SQclo[np.ix_(BINT >= 4.0 - 1e-9, Tc > 2.5)] = np.nan   # the band is a low-T limit: 0.9-2.5 K only (SI S9; round 3)
    OUT['bose_band_at'] = {f'{b:g}T': {f'{t:g}K': [float(np.interp(np.log(t), np.log(_BBT), _BBH[k])),
                                                    float(np.interp(np.log(t), np.log(_BBT), _BBL[k]))]
                                        for t in (0.9, 1.5, 2.0, 3.0)}
                           for b in (4.0, 4.5, 5.0, 6.0, 7.0, 8.0, 9.0)
                           for k in [int(np.argmin(np.abs(_BBB - b)))] if abs(_BBB[k] - b) < 1e-6}
    OUT['bose_band_wmin'] = {f'{b:g}T': [float(_BB['w_min_cl'][k]), float(_BB['w_min_q'][k])]
                             for b in (4.0, 4.5, 5.0, 6.0, 7.0, 8.0, 9.0)
                             for k in [int(np.argmin(np.abs(_BBB - b)))] if abs(_BBB[k] - b) < 1e-6}
OUT['S_top_check'] = dict(S_cl_60K_B0=float(Sz[-1]), ln4pi=float(np.log(4 * pi)))
OUT['S_B0'] = {f'{t:g}K': float(R * np.interp(np.log(t), np.log(Tz), Sz + np.log(8) - np.log(4 * pi))) for t in (0.5, 0.9, 1.77, 3, 5, 10)}


def at_applied(Ba, N, scl='SC', Q=SQ):
    """Per T index: quantity Q at applied field Ba (B_int found from B_app(B_int) = Ba, monotone in B_int)."""
    out = np.full(len(Tc), np.nan)
    for k in range(len(Tc)):
        ba = Bapp(BINT, MG[:, k], N, scl)
        if Ba < ba[0] or Ba > ba[-1]: continue
        out[k] = np.interp(Ba, ba, Q[:, k])
    return out


def T_of_S(Starget, Ba, N, Q=None, Tmin=0.2):
    s = at_applied(Ba, N, Q=SQ if Q is None else Q)
    ok = np.isfinite(s) & (Tc >= Tmin)
    if ok.sum() < 3: return np.nan
    s, T = s[ok], Tc[ok]
    if Starget < s[0] or Starget > s[-1]: return np.nan
    return float(np.exp(np.interp(Starget, np.maximum.accumulate(s), np.log(T))))


# ------------------------------------------------------------------------------------------------ Fig. 3: zero-field order
def fig3():
    fig, ax = plt.subplots(1, 3, figsize=(6.2, 2.35), gridspec_kw=dict(wspace=0.5))
    a = ax[0]
    T, Cp = dig('Fig2A_0T.csv'); TL, CL = dig('Fig2A_LuBO3.csv')
    Cm = Cp - np.interp(T, TL, CL, left=0, right=np.nan) if len(TL) else Cp
    a.plot(T, Cm, 'o', ms=2.6, mfc='none', mec=DATA, mew=0.6, label='measured')
    runs = [('576', MAIN, C1)]
    f1 = one('fss1296/pts/main_*'); f2 = one('fss2304/pts/main_*')
    if f1: runs.append(('1296', f1, C2))
    if f2: runs.append(('2304', f2, C3))
    tn = {}
    for lab, d, col in runs:
        r = A.load(d); fg = S2.find_groups(r)
        T_, C, Ce = ladder(r, fg['C'], r.C())
        s = (T_ <= 6) & (T_ > T_.min())             # the lowest replica of each ladder is an edge artefact: not drawn
        a.plot(T_[s & (T_ >= 0.9)], R * C[s & (T_ >= 0.9)], '-', color=col, lw=1.2, label=f'{lab}')
        a.plot(T_[s & (T_ < 0.9)], R * C[s & (T_ < 0.9)], ':', color=col, lw=1.0)
        tn[lab] = S2.tn3(r)[0]
        o_ = np.argsort(T); Td, Cd = T[o_], Cm[o_]
        for lo_, hi_, nm in ((2.5, 5.0, 'rms'), (1.9, 2.5, 'range')):
            w_ = (Td >= lo_) & (Td <= hi_) & np.isfinite(Cd)
            rel = (np.interp(Td[w_], T_, R * C) - Cd[w_]) / Cd[w_]
            OUT.setdefault('C0_model_vs_lin', {})[f'{lab}_{nm}_{lo_:g}-{hi_:g}K'] = (
                float(np.sqrt(np.mean(rel ** 2))) if nm == 'rms' else [float(rel.min()), float(rel.max())])
    OUT['TN3_sizes'] = tn
    dC0 = np.gradient(DG[0], lnT)                     # zero-field Bose correction to C, from the 576-spin T -> 0 state
    Cq0 = np.interp(Tc, Tz, Cz) + dC0
    w = (Tc >= 0.5) & (Tc <= 1.5)
    a.plot(Tc[w], R * Cq0[w], '--', color=INK, lw=1.0, label='576, Bose')
    o = np.argsort(T); w2 = (T[o] >= 0.5) & (T[o] <= 1.5)
    OUT['C0_bose_rms_0p5_1p5'] = dict(q=float(np.sqrt(np.mean((np.interp(T[o][w2], Tc, R * Cq0) - Cm[o][w2]) ** 2))),
                                      cl=float(np.sqrt(np.mean((np.interp(T[o][w2], Tz, R * Cz) - Cm[o][w2]) ** 2))),
                                      mean_data=float(Cm[o][w2].mean()))
    a.axvline(1.77, color=INK2, lw=0.6, ls=':')
    a.set_xlim(0, 5); a.set_ylim(0, 17); a.set_xlabel('T (K)'); a.set_ylabel('C (J mol⁻¹ K⁻¹)')
    a.legend(fontsize=8, loc='upper right', bbox_to_anchor=(1.1, 1.03), handlelength=1.0, handletextpad=0.4, labelspacing=0.25, borderaxespad=0)
    panel_label(a, 'a')
    # (b) order parameters
    b = ax[1]
    for lab, d, col in runs[:2]:
        r = A.load(d); fg = S2.find_groups(r)
        for op, ls, nm in (('Oz', '-', r'$O_z$'), ('Oxyl', '--', r'$O_{xy}$')):
            T_, v, _ = ladder(r, fg['C'], r.mean(op + '2'))
            s = T_ <= 4
            sp = s & (T_ > T_.min())                  # lowest replica not drawn (edge artefact)
            b.plot(T_[sp], np.sqrt(np.maximum(v[sp], 0)), ls, color=col, lw=1.2, label=f'{nm}, {lab}')
            OUT.setdefault('order_T', {})[f'{op}_{lab}'] = dict(T=T_[s].tolist(), rms=np.sqrt(np.maximum(v[s], 0)).tolist())
    b.axvline(1.77, color=INK2, lw=0.6, ls=':')
    b.set_xlim(0, 4); b.set_ylim(0, 1); b.set_xlabel('T (K)'); b.set_ylabel('rms order parameter')
    b.legend(fontsize=8.5, loc='upper right'); panel_label(b, 'b')
    # (c) Binder cumulant of O_z near T_N3
    c = ax[2]
    bc = {}
    for lab, d, col in runs:
        r = A.load(d); fg = S2.find_groups(r)
        T_, U, Ue = ladder(r, fg['C'], r.binder('Oz'))
        s = (T_ >= 1.3) & (T_ <= 2.6)
        c.errorbar(T_[s], U[s], yerr=Ue[s], fmt='-', color=col, lw=1.1, elinewidth=0.6, label=f'{lab}')
        bc[lab] = (T_[s].tolist(), U[s].tolist())
    OUT['binder'] = bc
    c.axvline(1.77, color=INK2, lw=0.6, ls=':')
    c.set_xlabel('T (K)'); c.set_ylabel(r'Binder cumulant $U(O_z)$'); c.legend(fontsize=8.5, title='spins', title_fontsize=8.5)
    panel_label(c, 'c')
    save(fig, 'fig3_order')


def crossing(xa, ya, xb, yb):
    x = np.linspace(max(min(xa), min(xb)), min(max(xa), max(xb)), 400)
    d = np.interp(x, xa, ya) - np.interp(x, xb, yb)
    k = np.where(np.sign(d[1:]) != np.sign(d[:-1]))[0]
    return [float(x[i] - d[i] * (x[i + 1] - x[i]) / (d[i + 1] - d[i])) for i in k]


# ------------------------------------------------------------------------------------------------ Fig. 4: magnetisation
def mcurve(r, gid, T):
    B, m, me = grid_curve(r, gid, T, (m_ if r is rM else r.m()[0], me_ if r is rM else r.m()[1]))
    return B, m, me


def fig4():
    fig, ax = plt.subplots(1, 2, figsize=(6.2, 3.3), gridspec_kw=dict(wspace=0.3))
    fig.subplots_adjust(bottom=0.36)
    MSAT = 7.0
    # (a) 2 K, three axes, M in muB per Gd
    a = ax[0]
    for d, col in (('Bperp', C1), ('Bpar', C2)):
        B, M = dig(f'Fig3B_{d}_2K.csv')
        a.plot(B, M, 'o', ms=2.6, mfc='none', mec=col, mew=0.6,
               label={'Bperp': 'measured ∥ c*', 'Bpar': 'measured, in plane'}[d])
    res2 = {}
    for axn, col, N, ls in (('c', C1, Np, '-'), ('a', C2, Nq, '-'), ('b', C2, Nq, '--')):
        gid = gsel(rM, 'grid', axis=axn, T=[2.0])[0]
        B, m, _ = grid_curve(rM, gid, 2.0, (m_, me_))
        a.plot(Bapp(B, m, N), Mmu(m), ls, color=col, lw=1.2, label=f'model ∥ {"c*" if axn == "c" else axn}')
        res2[axn] = dict(B_app=Bapp(B, m, N).tolist(), M=Mmu(m).tolist())
    Bp, Mp = dig('Fig3B_Bperp_2K.csv'); Bq, Mq = dig('Fig3B_Bpar_2K.csv')
    o = np.argsort(Bp); Bp, Mp = Bp[o], Mp[o]; o = np.argsort(Bq); Bq, Mq = Bq[o], Mq[o]
    for key, (Bd, Md, axs, N) in {'perp': (Bp, Mp, 'c', Np), 'par': (Bq, Mq, 'ab', Nq)}.items():
        if axs == 'c':
            gid = gsel(rM, 'grid', axis='c', T=[2.0])[0]; Bm, mm, _ = grid_curve(rM, gid, 2.0, (m_, me_))
        else:
            ga, gb = gsel(rM, 'grid', axis='a', T=[2.0])[0], gsel(rM, 'grid', axis='b', T=[2.0])[0]
            Bm, m1, _ = grid_curve(rM, ga, 2.0, (m_, me_)); _, m2, _ = grid_curve(rM, gb, 2.0, (m_, me_)); mm = 0.5 * (m1 + m2)
        for scl in ('SC', 'S'):
            for lo, hi in ((0.2, 3.0), (0.2, 7.0)):
                sel = (Bd >= lo) & (Bd <= hi)
                pred = np.interp(Bd[sel], Bapp(Bm, mm, N, scl), Mmu(mm, scl))
                OUT.setdefault('M2K_rel_rms', {})[f'{key}_{scl}_{lo:g}-{hi:g}T'] = float(np.sqrt(np.mean(((pred - Md[sel]) / Md[sel]) ** 2)))
    mod = {k: np.interp([1.0, 1.5, 3.0, 6.0], res2[k]['B_app'], res2[k]['M']) for k in res2}
    OUT['M2K'] = dict(B=[1.0, 1.5, 3.0, 6.0], lin_perp=np.interp([1.0, 1.5, 3.0, 6.0], Bp, Mp).tolist(),
                      lin_par=np.interp([1.0, 1.5, 3.0, 6.0], Bq, Mq).tolist(), model_c=mod['c'].tolist(),
                      model_a=mod['a'].tolist(), model_b=mod['b'].tolist())
    a.set_xlim(0, 7.2); a.set_ylim(0, 8.2); a.set_xlabel('B applied (T)'); a.set_ylabel('M (μB / Gd)')
    a.legend(fontsize=8, loc='upper center', bbox_to_anchor=(0.5, -0.24), ncol=2, handlelength=1.4, columnspacing=0.9, borderaxespad=0)
    a.text(0.04, 0.93, '2 K', transform=a.transAxes, fontsize=8.5)
    panel_label(a, 'a')
    # (b) 0.4 K along c* (and a), M / M_sat
    b = ax[1]
    B, M = dig('Fig3F_M_0p4K.csv'); s = B <= 5
    b.plot(B[s][::2], M[s][::2] / MSAT, 'o', ms=2.4, mfc='none', mec=DATA, mew=0.6, label='measured, 0.4 K')
    gT = gsel(rM, 'grid', axis='c', T=[0.2, 0.4, 0.8, 1.2, 1.6])[0]
    B4, m4, _ = grid_curve(rM, gT, 0.4, (m_, me_))
    b.plot(Bapp(B4, m4, Np), m4, '-', color=C1, lw=1.2, label='model ∥ c*, 0.4 K')
    mPT = np.array([np.exp(np.interp(np.log(0.4), np.log(Tc), np.log(np.maximum(MG[i], 1e-9)))) if i else 0.0
                    for i in range(len(BINT))])
    b.plot(Bapp(BINT, mPT, Np), mPT, 'o', ms=3.0, mfc=C1, mec='white', mew=0.5, label='model, tempering')
    OUT['M0p4K_PT'] = dict(B_int=BINT.tolist(), B_app_SC=Bapp(BINT, mPT, Np).tolist(), B_app_S=Bapp(BINT, mPT, Np, 'S').tolist(), m=mPT.tolist())
    g0c = gsel(rM, 'grid', axis='c', T=[0.05])[0]
    B0, m0, _ = grid_curve(rM, g0c, 0.05, (m_, me_))
    b.plot(Bapp(B0, m0, Np, 'S'), m0, '-', color=C4, lw=0.9, alpha=0.85, label='model, 0.05 K anneal (S)')
    gTa = gsel(rM, 'grid', axis='a', T=[0.4, 1.2])[0]
    Ba, ma, _ = grid_curve(rM, gTa, 0.4, (m_, me_))
    b.plot(Bapp(Ba, ma, Nq), ma, '-', color=C2, lw=1.1, label='model ∥ a, 0.4 K')
    b.axhline(1 / 3, color=INK2, lw=0.6, ls=':')
    b.set_xlim(0, 5); b.set_ylim(0, 1.04); b.set_xlabel('B applied (T)'); b.set_ylabel(r'$M/M_\mathrm{sat}$')
    b.legend(fontsize=8, loc='upper center', bbox_to_anchor=(0.5, -0.24), ncol=2, handlelength=1.4, columnspacing=0.9, borderaxespad=0); panel_label(b, 'b')
    # same-tolerance plateau bands at 0.4 K: Lin's curve and the model (S_C), |m - 1/3| < 0.02 and 0.03
    _o = np.argsort(B); _Bl, _ml = B[_o], M[_o] / MSAT
    bands = {}
    for tol in (0.02, 0.03):
        il = np.abs(_ml - 1 / 3) < tol
        Bx_, mx_, _ = grid_curve(rM, gT, 0.4, (m_, me_)); im = np.abs(mx_ - 1 / 3) < tol
        bands[f'{tol:g}'] = dict(lin=[float(_Bl[il].min()), float(_Bl[il].max())],
                                 model_SC=[float(Bapp(Bx_[im].min(), 1 / 3, Np)), float(Bapp(Bx_[im].max(), 1 / 3, Np))] if im.any() else None)
    OUT['plateau_0p4K_same_tol'] = bands
    save(fig, 'fig4_mag')
    # finite-T plateau band |m - 1/3| < 0.03 from the annealed grids (applied field, both mappings)
    edges = {}
    for T in (0.2, 0.4, 0.8, 1.2, 1.6):
        Bx, mx, _ = grid_curve(rM, gT, T, (m_, me_))
        pl = np.abs(mx - 1 / 3) < 0.03
        if pl.sum() >= 2:
            edges[f'{T:g}'] = dict(SC=[float(Bapp(Bx[pl].min(), 1 / 3, Np)), float(Bapp(Bx[pl].max(), 1 / 3, Np))],
                                   S=[float(Bapp(Bx[pl].min(), 1 / 3, Np, 'S')), float(Bapp(Bx[pl].max(), 1 / 3, Np, 'S'))],
                                   int=[float(Bx[pl].min()), float(Bx[pl].max())])
    OUT['plateau_band_finiteT'] = edges
    # dM/dB minimum (plateau centre) and maximum (upper edge) at 0.4 K, model vs Lin (1.70, 2.75 T)
    Bx, mx, _ = grid_curve(rM, gT, 0.4, (m_, me_))
    ba = Bapp(Bx, mx, Np); mm = np.convolve(mx, np.ones(3) / 3, mode='same'); dd = np.gradient(mm, ba)
    w = (ba > 0.8) & (ba < 3.6)
    OUT['dMdB_0p4K'] = dict(model_min_B=float(ba[w][np.argmin(dd[w])]), model_max_B_above=float(ba[w][np.argmax(np.where(ba[w] > ba[w][np.argmin(dd[w])], dd[w], -1))]),
                            lin_min_B=1.70, lin_max_B=2.75)
    slope = np.gradient(ma, Bapp(Ba, ma, Nq))
    win = (ma > 0.2) & (ma < 0.45)
    OUT['a_axis_0p4K_min_dmdB'] = float(np.min(slope[win])) if win.any() else None
    OUT['c_axis_0p4K_min_dmdB'] = float(np.min(dd[w]))


# ------------------------------------------------------------------------------------------------ Fig. 5: phase diagram
def fig5():
    fig, ax = plt.subplots(1, 2, figsize=(6.2, 2.6), gridspec_kw=dict(wspace=0.5, width_ratios=[1.3, 1]))
    a = ax[0]
    oz, oze = rM.mean('Oz2')
    OZ = np.zeros_like(SG)
    _, z0, _ = ladder(rM, g0, (oz, oze)); OZ[0] = np.interp(lnT, np.log(Tz), z0)
    for i, (b, gid) in enumerate(fl):
        _, z, _ = ladder(rM, gid, (oz, oze)); OZ[i + 1] = z
    Bgrid = np.linspace(0, 5.5, 111)
    Zmap = np.array([at_applied(b, Np, Q=np.sqrt(np.maximum(OZ, 0))) for b in Bgrid]).T
    Tm = (Tc <= 2.6) & (Tc >= 0.2)
    im = a.pcolormesh(Bgrid, Tc[Tm], Zmap[Tm], shading='auto', cmap='Blues', vmin=0, vmax=1, rasterized=True)
    cb = fig.colorbar(im, ax=a, fraction=0.05, pad=0.02); cb.set_label(r'model $O_z$ (rms)', fontsize=8.5)
    cb.ax.tick_params(labelsize=8.5)
    # principal C(T) maximum per ladder field (T > 0.45 K), mapped to applied field
    pts = []
    for i, b in enumerate(BINT):
        C = CG[i]; s = (Tc > 0.45) & (Tc < 2.6)
        Ts, Cs = Tc[s], np.convolve(C[s], np.ones(3) / 3, mode='same')
        k = int(np.argmax(Cs[1:-1])) + 1
        if Cs[k] > 1.3 * np.median(Cs):
            mk = np.interp(Ts[k], Tc, MG[i])
            pts.append((float(Bapp(b, mk, Np)), float(Ts[k]), float(Bapp(b, mk, Np, 'S')), float(mk)))
    pts = np.array(pts) if pts else np.zeros((0, 4))
    a.plot(pts[:, 0], pts[:, 1], 's', ms=3.4, mfc=C4, mec='white', mew=0.5, label='model, C(T) maximum')
    import pandas as pd
    df = pd.read_csv(DIG + '/Fig2D_boundary_points.csv', comment='#')
    a.plot(df['B_T_mean'], df['T_K_mean'], '*', ms=5.5, mfc='white', mec=INK, mew=0.6, label=r'measured $C_p/T$ peaks')
    a.axhline(0.9, color=INK2, lw=0.6, ls='--'); a.text(5.4, 0.94, '0.9 K', fontsize=8.5, color=INK2, ha='right')
    a.set_xlim(0, 5.5); a.set_ylim(0.2, 2.6); a.set_xlabel('B⊥ applied (T)'); a.set_ylabel('T (K)')
    a.legend(fontsize=8.5, loc='upper right', framealpha=0.85); panel_label(a, 'a')
    OUT['phase_model_pts'] = pts.tolist()
    # (b) order parameters at 0.4 K vs field from the finite-T grid
    b = ax[1]
    gT = gsel(rM, 'grid', axis='c', T=[0.2, 0.4, 0.8, 1.2, 1.6])[0]
    for T, ls in ((0.4, '-'), (1.2, '--')):
        for op, col, lab in (('Oz', C1, r'$O_z$'), ('Oxyl', C2, r'$O_{xy}$')):
            v, ve = rM.mean(op + '2')
            Bx, y, _ = grid_curve(rM, gT, T, (v, ve))
            _, mx, _ = grid_curve(rM, gT, T, (m_, me_))
            b.plot(Bapp(Bx, mx, Np), np.sqrt(np.maximum(y, 0)), ls, color=col, lw=1.2 if T < 1 else 0.9, label=f'{lab}, {T:g} K')
    b.set_xlim(0, 5.5); b.set_ylim(0, 1); b.set_xlabel('B⊥ applied (T)'); b.set_ylabel('order parameter (rms)')
    b.legend(fontsize=8, loc='center right', bbox_to_anchor=(1.04, 0.47), handlelength=1.2, handletextpad=0.4, labelspacing=0.3); panel_label(b, 'b')
    save(fig, 'fig5_phase')


# ------------------------------------------------------------------------------------------------ Fig. 6: entropy, isentropes, dS
def fig6():
    fig, ax = plt.subplots(1, 3, figsize=(6.2, 2.8), gridspec_kw=dict(wspace=0.6))
    MK = {0: 'o', 3: 's', 5: '^', 7: 'D', 9: 'v'}     # marker per field (identity not by colour alone)
    TLO = 0.5
    a = ax[0]
    cols = {0: C1, 3: C3, 5: C4, 7: C2, 9: C5}
    SL = {}
    for b in (0, 3, 5, 7, 9):
        T, S = dig(f'FigS10_S_{b}T.csv')
        a.plot(T[::2], S[::2], MK[b], ms=2.4, mfc='none', mec=cols[b], mew=0.5)
        sc_ = at_applied(float(b), Np, Q=SQ) if b > 0 else SQ[0]
        sq_ = at_applied(float(b), Np, Q=SQc) if b > 0 else SQc[0]
        ok = np.isfinite(sq_) & (Tc <= 5.2) & (Tc >= TLO)
        okw = ok & (Tc >= 0.9)                       # corrected curve only inside the validity window
        a.plot(Tc[okw], R * sq_[okw], '-', color=cols[b], lw=1.2, marker=MK[b], ms=3.2, mfc='none', markevery=[0], label=f'{b} T')
        a.plot(Tc[ok], R * sc_[ok], ':', color=cols[b], lw=0.9)
        if SQclo is not None and b >= 5:             # order-1/S band of the correction (spin-7/2 spectrum), 0.9-2.5 K
            sl_ = at_applied(float(b), Np, Q=SQclo); okb = okw & np.isfinite(sl_) & (Tc <= 2.5)
            a.fill_between(Tc[okb], R * sl_[okb], R * sq_[okb], color=cols[b], alpha=0.22, lw=0)
        SL[b] = dict(T=Tc[ok].tolist(), S=(R * sq_[ok]).tolist(), S_cl=(R * sc_[ok]).tolist(), lin_T=T.tolist(), lin_S=S.tolist())
    a.axhline(R * np.log(8), color=INK2, lw=0.6, ls='--'); a.text(4.95, R * np.log(8) + 0.3, 'R ln 8', fontsize=8.5, color=INK2, ha='right')
    a.axvline(0.9, color=INK2, lw=0.6, ls='--')
    a.set_xlim(0, 5); a.set_ylim(-1.0, 19); a.axhline(0, color=INK2, lw=0.5); a.set_xlabel('T (K)'); a.set_ylabel('S (J mol⁻¹ K⁻¹)')
    a.legend(fontsize=8.5, loc='lower center', bbox_to_anchor=(0.55, 1.0), ncol=3, columnspacing=0.8, handlelength=1.3, frameon=False); panel_label(a, 'a')
    OUT['S_curves'] = SL
    OUT['S_dev'] = {str(b): {f'{t:g}K': dict(lin=float(np.interp(t, SL[b]['lin_T'], SL[b]['lin_S'])),
                                              model_q=float(np.interp(t, SL[b]['T'], SL[b]['S'])),
                                              model_cl=float(np.interp(t, SL[b]['T'], SL[b]['S_cl'])))
                             for t in (0.9, 1.5, 2.0, 3.0, 4.0)} for b in SL}
    # (b) isentropes vs ADR down sweeps from ~7 T (Lin Fig. 4E)
    b = ax[1]
    files = sorted(glob.glob(DIG + '/Fig4E_c*_Bi*_Ti*K.csv'))
    Tis = np.array([float(f.split('_Ti')[1].split('K')[0].replace('p', '.')) for f in files])
    picks = [files[int(np.argmin(np.abs(Tis - t)))] for t in (1.2, 1.75, 2.2, 2.55)]
    iso = []
    for k, f in enumerate(picks):
        B, T = dig(f.split('/')[-1])
        col = ['#3b0f4f', '#6d2a7f', '#a0529f', '#cf8cc4'][k]   # sequential ramp: starting temperature, not field
        b.plot(B[::4], T[::4], ['o', 's', '^', 'D'][k], ms=2.0, mfc='none', mec=col, mew=0.45)
        Bi, Ti = B[np.argmax(B)], T[np.argmax(B)]
        b.text(Bi + 0.15, Ti, f'{Ti:.2f} K', fontsize=8, color=col, va='center')
        rec = dict(Ti=float(Ti), Bi=float(Bi))
        for Q, ls, lw, key in ((SQc, '-', 1.1, 'q'), (SQ, ':', 0.9, 'cl')):
            Si = np.interp(np.log(Ti), np.log(Tc), at_applied(Bi, Np, Q=Q))
            Bl = np.linspace(min(Bi, 7.0), 0.2, 60)
            Tl = np.array([T_of_S(Si, x, Np, Q=Q, Tmin=(0.9 if key == 'q' else 0.2)) for x in Bl])
            ok = np.isfinite(Tl) & (Tl >= (0.9 if key == 'q' else 0.2))
            b.plot(Bl[ok], Tl[ok], ls, color=col, lw=lw)
            td = np.interp(Bl[ok], B[np.argsort(B)], T[np.argsort(B)])
            sel = Tl[ok] >= 0.9
            rec[f'rms_rel_T>=0.9_{key}'] = float(np.sqrt(np.mean(((Tl[ok][sel] - td[sel]) / td[sel]) ** 2))) if sel.sum() > 3 else None
            rec[f'max_rel_T>=0.9_{key}'] = float(np.max(np.abs((Tl[ok][sel] - td[sel]) / td[sel]))) if sel.sum() > 3 else None
            for bb in (0.5, 1.8, 3.5):
                rec[f'T_at_{bb:g}T_{key}'] = float(np.interp(bb, Bl[ok][::-1], Tl[ok][::-1])) if ok.sum() > 3 and Bl[ok].min() <= bb else None
        for bb in (0.5, 1.8, 3.5):
            rec[f'T_at_{bb:g}T_lin'] = float(np.interp(bb, B[np.argsort(B)], T[np.argsort(B)]))
        iso.append(rec)
    OUT['isentropes'] = iso
    b.axhline(0.9, color=INK2, lw=0.6, ls='--')
    b.set_xlim(0, 9.6); b.set_xticks(range(0, 8, 2)); b.set_ylim(0, 2.9); b.set_xlabel('B⊥ applied (T)'); b.set_ylabel('T (K)')
    panel_label(b, 'b')
    # (c) -dS(T; B_i -> 0) = S(T, 0) - S(T, B_i) vs Lin SI Fig. S12 (B_f = 0)
    c = ax[2]
    dSm = {}
    for bi in (3, 5, 7, 9):
        col = cols[bi]
        T, y = dig(f'FigS12_dS_Bi{bi}T.csv')
        c.plot(T[::2], y[::2], MK[bi], ms=2.4, mfc='none', mec=col, mew=0.5)
        dq = R * (SQc[0] - at_applied(float(bi), Np, Q=SQc)); dc = R * (SQ[0] - at_applied(float(bi), Np, Q=SQ))
        ok = np.isfinite(dq) & (Tc <= 5.2) & (Tc >= TLO)
        okw = ok & (Tc >= 0.9)
        c.plot(Tc[okw], dq[okw], '-', color=col, lw=1.1, marker=MK[bi], ms=3.2, mfc='none', markevery=[0], label=f'{bi} T')
        c.plot(Tc[ok], dc[ok], ':', color=col, lw=0.9)
        if SQclo is not None and bi >= 5:
            dl = R * (SQc[0] - at_applied(float(bi), Np, Q=SQclo)); okb = okw & np.isfinite(dl) & (Tc <= 2.5)
            c.fill_between(Tc[okb], dl[okb], dq[okb], color=col, alpha=0.22, lw=0)
        dSm[bi] = dict(T=Tc[ok].tolist(), mdS=dq[ok].tolist(), mdS_cl=dc[ok].tolist(), lin_T=T.tolist(), lin=y.tolist())
    OUT['dS_B0'] = dSm
    OUT['dS_dev'] = {str(bi): {f'{t:g}K': dict(lin=float(np.interp(t, v['lin_T'], v['lin'])), q=float(np.interp(t, v['T'], v['mdS'])),
                                                cl=float(np.interp(t, v['T'], v['mdS_cl']))) for t in (1.0, 2.0, 3.0, 4.0)}
                     for bi, v in dSm.items()}
    c.axvline(0.9, color=INK2, lw=0.6, ls='--')
    c.set_xlim(0, 5); c.set_xlabel('T (K)'); c.set_ylabel('−ΔS (J mol⁻¹ K⁻¹)')
    c.legend(fontsize=8.5, loc='lower center', bbox_to_anchor=(0.6, 1.0), ncol=2, columnspacing=0.8, handlelength=1.3, frameon=False)
    panel_label(c, 'c')
    save(fig, 'fig6_entropy')


# ------------------------------------------------------------------------------------------------ every digitised curve
def compare_all():
    """Model minus Lin for every digitised field of SI Figs. S10 (S) and S12 (-dS), and the isentropes through all 27
    ADR traces of Fig. 4E (round-2 referees R3/verifier B). Windows: Lin points with T >= 0.9 K."""
    out = {}
    Qs = [('q', SQc), ('cl', SQ)] + ([('lo', SQclo)] if SQclo is not None else [])
    S_all = {}
    for lab, b in (('0', 0.), ('0p5', .5), ('1', 1.), ('1p5', 1.5), ('2', 2.), ('2p5', 2.5), ('3', 3.), ('5', 5.),
                   ('7', 7.), ('9', 9.)):
        T, S = dig(f'FigS10_S_{lab}T.csv')
        row = {}
        for key, Q in Qs:
            s = Q[0] if b == 0 else at_applied(b, Np, Q=Q)
            ok = np.isfinite(s); w = (T >= 0.9) & (T <= min(5.0, Tc[ok].max()))
            d = R * np.interp(np.log(T[w]), np.log(Tc[ok]), s[ok]) - S[w]
            row[key] = [float(d.min()), float(d.max())]
            if key == 'q':
                row['T_range'] = [float(T[w].min()), float(T[w].max())]
        S_all[f'{b:g}'] = row
    out['S_minus_lin'] = S_all
    # demagnetising-factor sensitivity of the corrected entropy above saturation (heat-capacity crystal's N unknown)
    S_N = {}
    for lab, b in (('5', 5.), ('7', 7.), ('9', 9.)):
        T, S = dig(f'FigS10_S_{lab}T.csv')
        for dN in (-0.2, 0.2):
            s = at_applied(b, Np + dN, Q=SQc); ok = np.isfinite(s); w = (T >= 0.9) & (T <= min(5.0, Tc[ok].max()))
            d = R * np.interp(np.log(T[w]), np.log(Tc[ok]), s[ok]) - S[w]
            S_N[f'{lab}_N{dN:+.1f}'] = [float(d.min()), float(d.max())]
    out['S_minus_lin_Npm0.2'] = S_N
    # spin-7/2 band minus the corrected entropy at the Lin points, 0.9-2.5 K (the shift itself, not model minus data)
    sh = {}
    for lab, b in (('5', 5.), ('7', 7.), ('9', 9.)):
        T, S = dig(f'FigS10_S_{lab}T.csv')
        q_ = at_applied(b, Np, Q=SQc); l_ = at_applied(b, Np, Q=SQclo); ok = np.isfinite(q_) & np.isfinite(l_)
        w = (T >= 0.9) & (T <= min(2.5, Tc[ok].max()))
        if w.sum():
            dd = R * (np.interp(np.log(T[w]), np.log(Tc[ok]), l_[ok]) - np.interp(np.log(T[w]), np.log(Tc[ok]), q_[ok]))
            sh[lab] = [float(dd.min()), float(dd.max())]
    out['band_shift_0p9_2p5K'] = sh
    dS_all = {}
    for lab, b in (('0p5', .5), ('1', 1.), ('2', 2.), ('3', 3.), ('5', 5.), ('7', 7.), ('9', 9.)):
        T, y = dig(f'FigS12_dS_Bi{lab}T.csv')
        row = {}
        for key, Q in Qs:
            d = R * (Q[0] - at_applied(b, Np, Q=Q)); ok = np.isfinite(d)
            for lo, hi in (((0.9, 2.5),) if key == 'lo' else ((0.9, 2.0), (2.0, 4.0))):
                w = (T >= lo) & (T <= hi) & (T <= Tc[ok].max())
                if w.sum() == 0: continue
                m = np.interp(np.log(T[w]), np.log(Tc[ok]), d[ok])
                row[f'{key}_{lo:g}-{hi:g}K'] = dict(abs=[float(np.min(m - y[w])), float(np.max(m - y[w]))],
                                                   rel=[float(np.min((m - y[w]) / y[w])), float(np.max((m - y[w]) / y[w]))])
        dS_all[f'{b:g}'] = row
    out['mdS_minus_lin'] = dS_all
    files = sorted(glob.glob(DIG + '/Fig4E_c*_Bi*_Ti*K.csv'))
    tr = []
    for f in files:
        B, T = dig(f.split('/')[-1]); o = np.argsort(B); Bs, Ts = B[o], T[o]
        Bi, Ti = B[np.argmax(B)], T[np.argmax(B)]
        rec = dict(trace=f.split('/')[-1][:9], Ti=float(Ti), Bi=float(Bi))
        Tl_keep = {}
        for key, Q in [('q', SQc), ('cl', SQ)]:
            Si = np.interp(np.log(Ti), np.log(Tc), at_applied(Bi, Np, Q=Q))
            Bl = np.linspace(min(Bi, 7.0), 0.2, 60)
            Tl = np.array([T_of_S(Si, x, Np, Q=Q, Tmin=0.2) for x in Bl])
            ok = np.isfinite(Tl); td = np.interp(Bl[ok], Bs, Ts); tm = Tl[ok]; dev = (tm - td) / td
            Tl_keep[key] = Tl
            a_ = tm >= 0.9; b_ = td >= 0.9
            rec[key] = dict(rms_modelwin=float(np.sqrt(np.mean(dev[a_] ** 2))) if a_.sum() > 3 else None,
                            Bmin_modelwin=float(Bl[ok][a_].min()) if a_.sum() > 3 else None,
                            rms_datawin=float(np.sqrt(np.mean(dev[b_] ** 2))) if b_.sum() > 3 else None,
                            maxdev_datawin=float(dev[b_][np.argmax(np.abs(dev[b_]))]) if b_.sum() > 3 else None,
                            # None where the isentrope cannot be solved at that field (it falls below 0.2 K, the
                            # lowest ladder temperature); interpolating across such gaps gave spurious ratios
                            **{f'ratio_{bb:g}T'.replace('.', 'p'): (float(np.interp(bb, Bl[ok][::-1], tm[::-1]) / np.interp(bb, Bs, Ts))
                                                                     if np.isfinite(T_of_S(Si, bb, Np, Q=Q, Tmin=0.2)) else None)
                               for bb in (0.5, 1.8, 3.5)})
            # demagnetising factor changed by -0.2 / +0.2: model/measured temperature at 1.8 T (inside the plateau)
            r_ = []
            for dN in (-0.2, 0.2):
                Sn = np.interp(np.log(Ti), np.log(Tc), at_applied(Bi, Np + dN, Q=Q))
                tn = T_of_S(Sn, 1.8, Np + dN, Q=Q, Tmin=0.2)
                r_.append(float(tn / np.interp(1.8, Bs, Ts)) if np.isfinite(tn) else None)
            rec[key]['ratio_1p8T_Nm0.2_Np0.2'] = r_
        rec['Bmin_datawin'] = float(Bs[Ts >= 0.9].min()) if (Ts >= 0.9).any() else None
        # classical rms on the corrected model's own window (the high-field leg), for a like-for-like comparison
        if rec['q']['Bmin_modelwin'] is not None:
            Bl = np.linspace(min(Bi, 7.0), 0.2, 60); tq, tc = Tl_keep['q'], Tl_keep['cl']
            leg = np.isfinite(tq) & np.isfinite(tc) & (tq >= 0.9) & (Bl >= rec['q']['Bmin_modelwin'])
            td = np.interp(Bl[leg], Bs, Ts)
            rec['cl']['rms_qleg'] = float(np.sqrt(np.mean(((tc[leg] - td) / td) ** 2))) if leg.sum() > 3 else None
            # N +- 0.2: largest relative move of the isentrope inside the model window
            for key, Q in (('q', SQc), ('cl', SQ)):
                mv = []
                for dN in (-0.2, 0.2):
                    Si = np.interp(np.log(Ti), np.log(Tc), at_applied(Bi, Np + dN, Q=Q))
                    Tn = np.array([T_of_S(Si, x, Np + dN, Q=Q, Tmin=0.2) for x in Bl])
                    t0 = Tl_keep[key]; w_ = np.isfinite(Tn) & np.isfinite(t0) & (t0 >= 0.9) & (Bl >= rec['q']['Bmin_modelwin'])
                    if w_.sum() > 3: mv.append(float(np.max(np.abs(Tn[w_] / t0[w_] - 1))))
                rec[key]['N_pm0.2_maxmove'] = max(mv) if mv else None
            # outer bound of the correction (spin-7/2 spectrum, unrestricted): model temperature at 5.5 and 6 T vs corrected
            Si = np.interp(np.log(Ti), np.log(Tc), at_applied(Bi, Np, Q=SQclo_full))
            for bb in (5.5, 6.0):
                tl_ = T_of_S(Si, bb, Np, Q=SQclo_full, Tmin=0.2); tq_ = np.interp(bb, Bl[::-1], tq[::-1])
                rec['q'][f'lo_full_ratio_{bb:g}T'] = float(tl_ / tq_) if np.isfinite(tl_) and np.isfinite(tq_) else None
        tr.append(rec)
    out['isentropes_all'] = tr
    if 'phase_model_pts' in OUT:                      # high-field boundary: model B_app at each star's temperature
        import pandas as pd
        P = np.array(OUT['phase_model_pts']); hi = P[P[:, 0] > 1.5]; o = np.argsort(hi[:, 1])
        df = pd.read_csv(DIG + '/Fig2D_boundary_points.csv', comment='#')
        st = df[(df['B_T_mean'] > 1.5) & (df['T_K_mean'] >= 0.9) & (df['T_K_mean'] <= hi[:, 1].max())]
        out['phase_boundary_offsets'] = [dict(T=float(t), B_star=float(bs), B_model=float(np.interp(t, hi[o, 1], hi[o, 0])),
                                              d=float(bs - np.interp(t, hi[o, 1], hi[o, 0])),
                                              dB_N0p2=float(0.2 * MU0MS / F_S * np.interp(t, hi[o, 1], hi[o, 3])))
                                         for bs, t in zip(st['B_T_mean'], st['T_K_mean'])]
    OUT['compare_all'] = out


# ------------------------------------------------------------------------------------------------ thicker box (Deep Review c-8)
def slab():
    """4x4x6 (1152 spins, twelve layers) zero-field ladder at the selected point vs 4x4x3: heat-capacity maximum (same
    definition as T_N3 elsewhere) and the crossing of U(O_z) with the 576-spin box, with the range where they agree within
    one standard error."""
    d = one('fss1152_446/pts/main_*')
    if not d: print('slab: run missing'); return
    r = A.load(d); fg = S2.find_groups(r); T6, U6, E6 = ladder(r, fg['C'], r.binder('Oz'))
    r3 = A.load(MAIN); g3 = S2.find_groups(r3); T3, U3, E3 = ladder(r3, g3['C'], r3.binder('Oz'))
    t = np.linspace(1.6, 1.95, 701); dU = np.interp(t, T6, U6) - np.interp(t, T3, U3)
    e = np.hypot(np.interp(t, T6, E6), np.interp(t, T3, E3))
    i = np.where(np.diff(np.sign(dU)) != 0)[0]; amb = t[np.abs(dU) < e]
    OUT['slab_446'] = dict(TN3=float(S2.tn3(r)[0]), TN3_576=float(S2.tn3(r3)[0]), U_cross_576=[float(t[j]) for j in i],
                           U_agree_range=[float(amb.min()), float(amb.max())] if len(amb) else None)
    print('slab_446:', OUT['slab_446'])


# ------------------------------------------------------------------------------------------------ isentropes from the measured entropy
def lin_isentropes():
    """Data-only check (Deep Review c-24, 2026-12-08): isentropes computed from the measured entropy itself (Lin SI
    Fig. S10), followed from each ADR trace's own start (Fig. 4E, traces starting above 1.9 K) down to 1.8 T, inside the
    plateau, and compared with the trace and with the model. S(T, B) is interpolated linearly in B between the measured
    fields (5/7/9 T at the start, 1.5/2 T at 1.8 T). Sensitivity: the two crystals' internal fields may differ, taken as
    +-0.3 T at the start and +-0.1 T at 1.8 T."""
    C = {}
    for lab, b in (('1p5', 1.5), ('2', 2.0), ('5', 5.0), ('7', 7.0), ('9', 9.0)):
        T, S = dig(f'FigS10_S_{lab}T.csv'); o = np.argsort(T); C[b] = (T[o], S[o])
    def S_at(T, b):                                    # linear in B between the measured curves
        bs = sorted(C); lo = max(x for x in bs if x <= b) if b >= bs[0] else bs[0]
        hi = min(x for x in bs if x >= b) if b <= bs[-1] else bs[-1]
        s_lo = np.interp(T, *C[lo]); s_hi = np.interp(T, *C[hi])
        return s_lo if hi == lo else s_lo + (b - lo) / (hi - lo) * (s_hi - s_lo)
    Tg = np.linspace(max(C[1.5][0][0], C[2.0][0][0]), min(C[1.5][0][-1], C[2.0][0][-1]), 600)
    def T_cal(S0, bt):
        s = np.maximum.accumulate(S_at(Tg, bt))
        return float(np.interp(S0, s, Tg)) if S0 >= s[0] else float('nan')
    comp = OUT.get('compare_all') or json.load(open(ROOT + '/manuscript/numbers.json'))['compare_all']
    model = {r['trace']: r for r in comp['isentropes_all']}
    rows = []
    for f in sorted(glob.glob(DIG + '/Fig4E_c*_Bi*_Ti*K.csv')):
        B, T = dig(f.split('/')[-1]); o = np.argsort(B); Bs, Ts = B[o], T[o]
        Bi, Ti = B[np.argmax(B)], T[np.argmax(B)]
        if Ti <= 1.9: continue
        Td = float(np.interp(1.8, Bs, Ts)); S0 = float(S_at(Ti, Bi)); dSdB = float((S_at(Ti, 9.0) - S_at(Ti, 5.0)) / 4)
        Tc_ = T_cal(S0, 1.8)
        sens = [T_cal(S0 + s * 0.3 * dSdB, bt) / Td for s in (-1, 0, 1) for bt in (1.7, 1.8, 1.9)]
        m = model.get(f.split('/')[-1][:9], {})
        rq = (m.get('q') or {}).get('ratio_1p8T'); rc = (m.get('cl') or {}).get('ratio_1p8T')
        rows.append(dict(trace=f.split('/')[-1][:9], Ti=float(Ti), Bi=float(Bi), T_trace_1p8T=Td, T_from_S10=Tc_,
                         ratio=Tc_ / Td, ratio_sens=[float(np.nanmin(sens)), float(np.nanmax(sens))],
                         model_q_over_S10=(rq * Td / Tc_) if rq else None, model_cl_over_S10=(rc * Td / Tc_) if rc else None))
    def rng(k):
        v = [r[k] for r in rows if r[k] is not None and np.isfinite(r[k])]; return [float(min(v)), float(max(v))]
    OUT['lin_isentropes'] = dict(n=len(rows), T_from_S10=rng('T_from_S10'), ratio=rng('ratio'),
                                 ratio_sens=[float(min(r['ratio_sens'][0] for r in rows)), float(max(r['ratio_sens'][1] for r in rows))],
                                 model_q_over_S10=rng('model_q_over_S10'), model_cl_over_S10=rng('model_cl_over_S10'), rows=rows)
    print('lin_isentropes:', {k: v for k, v in OUT['lin_isentropes'].items() if k != 'rows'})


# ------------------------------------------------------------------------------------------------ dS_M / RCP table (0 -> B, T >= 0.9 K)
def dsm_table():
    """-dS_M(T; 0 -> B) = S(T, 0) - S(T, B) per mole of Gd, quantum-corrected (SQc) and classical (SQ), on T >= 0.9 K.
    RCP = max(-dS_M) x FWHM, the FWHM taken inside 0.9-20 K (flagged if the window cuts it); Lin's -dS from SI Fig. S12."""
    rows = []
    lin = {1: 'FigS12_dS_Bi1T.csv', 2: 'FigS12_dS_Bi2T.csv', 3: 'FigS12_dS_Bi3T.csv', 5: 'FigS12_dS_Bi5T.csv',
           7: 'FigS12_dS_Bi7T.csv', 9: 'FigS12_dS_Bi9T.csv'}
    for Bf in (1, 2, 3, 5, 7, 9):
        row = dict(B=Bf)
        for Q, key in ((SQc, 'q'), (SQ, 'cl')):
            d = R * (Q[0] - at_applied(float(Bf), Np, Q=Q))
            ok = np.isfinite(d) & (Tc >= 0.9) & (Tc <= 20)
            Tk, dk = Tc[ok], d[ok]
            k = int(np.argmax(dk)); h = dk[k] / 2
            Tlo, Thi = Tk[0], Tk[-1]                  # window edges unless a crossing is found (interpolated in ln T)
            for j in range(k, 0, -1):
                if dk[j - 1] < h:
                    Tlo = float(np.exp(np.interp(h, [dk[j - 1], dk[j]], [np.log(Tk[j - 1]), np.log(Tk[j])]))); break
            for j in range(k, len(dk) - 1):
                if dk[j + 1] < h:
                    Thi = float(np.exp(np.interp(h, [dk[j + 1], dk[j]], [np.log(Tk[j + 1]), np.log(Tk[j])]))); break
            row[key] = dict(mdS_max_Jmol=float(dk[k]), mdS_max_Jkg=float(dk[k] / (M_MOL * 1e-3)), T_peak=float(Tk[k]),
                            FWHM=[float(Tlo), float(Thi)], RCP_Jkg=float(dk[k] / (M_MOL * 1e-3) * (Thi - Tlo)),
                            window_cuts=bool(Tlo <= Tk.min() + 1e-9 or Thi >= Tk.max() - 1e-9))
        if Bf in lin:
            T, y = dig(lin[Bf]); w = T >= 0.9
            kk = int(np.argmax(y[w]))
            row['lin'] = dict(mdS_max_Jmol=float(y[w][kk]), mdS_max_Jkg=float(y[w][kk] / (M_MOL * 1e-3)), T_peak=float(T[w][kk]),
                              T_max_data=float(T.max()))
        rows.append(row)
    OUT['dSM_table'] = rows


# ------------------------------------------------------------------------------------------------ SI: C(T) in field, branches, sensitivity
def figS_C():
    fig, ax = plt.subplots(1, 2, figsize=(6.3, 2.6), gridspec_kw=dict(wspace=0.3))
    for a, fl_, files in ((ax[0], (0.5, 1.0, 1.5), ('Fig2A_0p5T.csv', 'Fig2A_1T.csv', 'Fig2A_1p5T.csv')),
                          (ax[1], (2.0, 3.0, 5.0, 9.0), ('Fig2B_2T.csv', 'Fig2B_3T.csv', 'Fig2B_5T.csv', 'Fig2B_9T.csv'))):
        for (b, f), col in zip(zip(fl_, files), (C1, C2, C3, C4)):
            T, Cp = dig(f)
            a.plot(T, Cp, 'o', ms=2.2, mfc='none', mec=col, mew=0.5)
            Cm = at_applied(b, Np, Q=CG); Cq = at_applied(b, Np, Q=CG + np.gradient(DG, lnT, axis=1))
            ok = np.isfinite(Cm) & (Tc <= 5)
            a.plot(Tc[ok & (Tc >= 0.5)], R * Cq[ok & (Tc >= 0.5)], '-', color=col, lw=1.1, label=f'{b:g} T')
            a.plot(Tc[ok], R * Cm[ok], ':', color=col, lw=0.8)
        a.axvline(0.9, color=INK2, lw=0.6, ls='--')
        a.set_xlim(0, 5); a.set_ylim(0, None); a.set_xlabel('T (K)'); a.set_ylabel('C (J mol⁻¹ K⁻¹)')
        a.legend(fontsize=8.5, title='B⊥ applied', title_fontsize=8.5)
    save(fig, 'figS_C_field')
    Cqg = CG + np.gradient(DG, lnT, axis=1); out = {}
    for bb, f in ((0.5, 'Fig2A_0p5T.csv'), (1.0, 'Fig2A_1T.csv'), (1.5, 'Fig2A_1p5T.csv'), (2.0, 'Fig2B_2T.csv'), (3.0, 'Fig2B_3T.csv'), (5.0, 'Fig2B_5T.csv'), (9.0, 'Fig2B_9T.csv')):
        T, Cp = dig(f); o = np.argsort(T); T, Cp = T[o], Cp[o]; w = (T >= 0.5) & (T <= 1.5)
        cq = np.interp(T[w], Tc, R * at_applied(bb, Np, Q=Cqg)); cc = np.interp(T[w], Tc, R * at_applied(bb, Np, Q=CG))
        out[f'{bb:g}'] = dict(q=float(np.sqrt(np.nanmean((cq - Cp[w]) ** 2))), cl=float(np.sqrt(np.nanmean((cc - Cp[w]) ** 2))), n=int(w.sum()))
    OUT['C_field_rms_0p5_1p5'] = out


def figS_branches():
    br = one('branch576/pts/main_*')
    if not br: return
    r = A.load(br); m, me = r.m(); e, _ = r.e()
    fig, ax = plt.subplots(1, 2, figsize=(6.3, 2.6), gridspec_kw=dict(wspace=0.3))
    gl = groups(r)
    hyst = {}
    for gid, g in gl:
        T = g['T']; axn = g['axis']; d = g['direction']
        a = ax[0] if axn == 'c' else ax[1]
        idx = np.where(r.group == gid)[0]
        Bs = np.unique(np.round(r.B[idx], 8))
        mm = np.array([m[idx][np.isclose(r.B[idx], b)].mean() for b in Bs])
        N = Np if axn == 'c' else Nq
        col = {(0.4, 'up'): C1, (0.4, 'down'): C2, (0.15, 'up'): C3, (0.15, 'down'): C4}[(T, d)]
        a.plot(Bapp(Bs, mm, N), mm, '-o', ms=2, color=col, lw=1.0, label=f'{T:g} K, {d}')
        hyst[f'{axn}_{T:g}_{d}'] = dict(B=Bapp(Bs, mm, N).tolist(), m=mm.tolist())
    for a, t in zip(ax, ('B ∥ c*', 'B ∥ a')):
        a.axhline(1 / 3, color=INK2, lw=0.6, ls=':'); a.set_xlabel('B applied (T)'); a.set_ylabel(r'$M/M_\mathrm{sat}$')
        a.legend(fontsize=8.5); a.set_title(t, fontsize=8.5)
    OUT['branches'] = hyst
    save(fig, 'figS_branches')


def sensitivity():
    rows = []
    for d in sorted(glob.glob(ROOT + '/runs/prod576/pts/*')):
        tag = d.split('/')[-1]
        if tag.startswith('main_'): continue
        try:
            x = S2.score_run(d, data)
        except Exception as ex:
            print('sens fail', tag, ex); continue
        rows.append(dict(tag=tag, N_perp=x['chi']['N_perp'], rms=x['chi']['rms'], TN3=x['TN3'], edges_int=x['edges_int'],
                         edges_app_S=x['edges_app_S'], edges_app_SC=x['edges_app_SC'], score=x['score']))
    for d in sorted(glob.glob(ROOT + '/runs/si_*')) + sorted(glob.glob(ROOT + '/runs/fss1296/pts/*')) + sorted(glob.glob(ROOT + '/runs/fss2304/pts/*')):
        if not os.path.isdir(d) or not os.path.exists(d + '/results.npz'):
            continue
        try:
            x = S2.score_run(d, data)
        except Exception as ex:
            print('fss fail', d, ex); continue
        lab = ('1296_' if 'fss1296' in d else '2304_' if 'fss2304' in d else '') + d.split('/')[-1]
        rows.append(dict(tag=lab, N_perp=x['chi']['N_perp'], rms=x['chi']['rms'], TN3=x['TN3'],
                         edges_int=x['edges_int'], edges_app_S=x['edges_app_S'], edges_app_SC=x['edges_app_SC'], score=x['score']))
    OUT['sensitivity'] = rows


def figS_si():
    """T -> 0 magnetisation along c* (and a) for the selected point, the neighbouring fit point and the two
    superposition-model single-ion sets; applied field with S scaling and each run's own fitted N_perp."""
    fig, ax = plt.subplots(1, 2, figsize=(6.3, 3.0), gridspec_kw=dict(wspace=0.3))
    data = S2.lin_chi(); res = {}
    runs = [('selected point', ROOT + '/runs/fss1296/pts/main_jpm0.10_thm4.7', C1, '-'),
            ("J'/J = -0.05, Θ = -5.1 K", ROOT + '/runs/fss1296/pts/alt_jpm0.05_thm5.1', C5, '-'),
            ('+ single-ion, set 1', ROOT + '/runs/si_oxide', C2, '--'),
            ('+ single-ion, set 2', ROOT + '/runs/si_borate', C3, '--')]
    for lab, d, col, ls in runs:
        if not os.path.exists(d + '/results.npz'):
            continue
        r = A.load(d); fg = S2.find_groups(r); sc = S2.score_run(d, data); N = sc['chi']['N_perp']
        m, _ = r.m()
        for key, a, NN in (('t0c', ax[0], N), ('t0a', ax[1], (1 - N) / 2)):
            rr, gg = r, fg.get(key)
            if (gg is None or gg == -1) and key == 't0a' and lab == 'selected point':
                rr = rM; gg = S2.find_groups(rM).get('t0a'); NN = Nq
            if (gg is None or gg == -1) and key == 't0a' and lab.startswith("J'/J"):   # in-plane T->0 sweep: 576-spin grid run
                alt = ROOT + '/runs/stage2_multi/pts/s2_jpm0.05_thm5.1'
                if os.path.exists(alt + '/results.npz'):
                    rr = A.load(alt); gg = S2.find_groups(rr).get('t0a'); NN = (1 - S2.score_run(alt, data)['chi']['N_perp']) / 2
            if gg is None or gg == -1:
                continue
            mmm, _ = rr.m()
            sel = rr.group == gg; B = rr.B[sel]; mm = mmm[sel]
            u = np.unique(np.round(B, 6)); mu = np.array([mm[np.isclose(B, b)].mean() for b in u])
            a.plot(Bapp(u, mu, NN, 'S'), mu, ls, color=col, lw=1.2, label=lab)
            if key == 't0c':
                res[lab] = dict(B_app_S=Bapp(u, mu, NN, 'S').tolist(), m=mu.tolist(), N_perp=N, score=sc['score'], TN3=sc['TN3'],
                                edges_app_S=sc['edges_app_S'], edges_app_SC=sc['edges_app_SC'])
    for a, t in ((ax[0], 'B ∥ c*, T → 0'), (ax[1], 'B ∥ a, T → 0')):
        a.axhline(1 / 3, color=INK2, lw=0.6, ls=':'); a.set_xlim(0, 4); a.set_ylim(0, 1.0)
        a.set_xlabel('B applied (T), S scaling'); a.set_ylabel(r'$M/M_\mathrm{sat}$'); a.text(0.04, 0.92, t, transform=a.transAxes, fontsize=8.5)
    ax[0].axvline(1.1, color=DATA, lw=0.8, ls='--'); ax[0].text(1.15, 0.05, r'$B_{c1}$', fontsize=8.5, color=DATA)
    h, l = ax[0].get_legend_handles_labels()
    fig.subplots_adjust(bottom=0.27)
    fig.legend(h, l, loc='lower center', ncol=4, fontsize=8, handlelength=1.6, columnspacing=1.0, frameon=False,
               bbox_to_anchor=(0.5, -0.02))
    save(fig, 'figS_singleion')
    OUT['figS_si'] = res


if __name__ == '__main__':
    todo = sys.argv[1:] or ['fig3', 'fig4', 'fig5', 'fig6', 'dsm', 'figS_C', 'figS_branches', 'sens', 'figS_si', 'all', 'linisen', 'slab']
    for t in todo:
        try:
            {'fig3': fig3, 'fig4': fig4, 'fig5': fig5, 'fig6': fig6, 'dsm': dsm_table, 'figS_C': figS_C,
             'figS_branches': figS_branches, 'sens': sensitivity, 'figS_si': figS_si, 'all': compare_all,
             'linisen': lin_isentropes, 'slab': slab}[t]()
            print('done', t)
        except Exception as ex:
            import traceback; traceback.print_exc(); print('FAILED', t)
    old = {}
    p = ROOT + '/manuscript/numbers.json'
    if os.path.exists(p) and sys.argv[1:]:          # full run: write fresh (no stale keys)
        old = json.load(open(p))
    old.update(OUT)
    json.dump(old, open(p, 'w'), indent=1, default=float)
