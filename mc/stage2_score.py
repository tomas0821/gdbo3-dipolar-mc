"""Stage-2 scoring (plan §1 "fitted vs predicted", §4 G1).  Written and fixed BEFORE any Stage-2 result was read.

Fitted (enters the score):
  * chi(T) 2-40 K of Lin Fig. 3A along B_perp (= c*) and B_par (in plane; model = mean of a and b), digitised 'mean'
    columns, with the demagnetising correction chi_app = chi_int / (1 + N chi_int^SI) per direction, N_par = (1 - N_perp)/2
    (in-plane isotropy, SI Fig. S1 face) and one common scale factor s (mass/normalisation; Curie constants of the
    digitised data are 3-4% above g = 2).  Free per grid point: N_perp in [0.30, 0.90] and s.  Relative residuals.
  * T_N3: position of the upper zero-field C(T) maximum (T > 1.2 K), target 1.77 K.
  score = (rms_rel_chi / 0.02)^2 + ((T_N3 - 1.77) / (0.05 * 1.77))^2
Predicted (reported, never used to rank):
  * T -> 0 plateau edges for B || c* (energy crossings of the low-m and high-m branches with the m = 1/3 line), in
    internal field and in applied field B_app = B_int + N_perp mu0 Msat m (mu0 Msat = 1.444 T for 7 muB/Gd), for the S_C
    mapping and the S-scaled bracket (B_int x S/S_C);
  * plateau along a (should be absent); M(B) at 2 K along c*, a, b (compared with Fig. 3B/S7 in mc/stage2_report.py).
G1 (judged on the 1296-spin re-check): chi fits with N_perp in 0.5-0.75; T_N3 within 10 %; T->0 edges within 20 % of
1.3 / 2.5 T applied.
Usage: python mc/stage2_score.py [runs/stage2]  -> runs/stage2/scores.json, prints a ranked table.
"""
import glob, json, os, sys
from math import sqrt
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analysis as A

S_OVER_SC = A.S_SPIN / sqrt(A.SS)
TN3, PLATEAU = 1.77, (1.3, 2.5)
DIG = 'data/digitised'


def lin_chi():
    out = {}
    for d in ('Bperp', 'Bpar'):
        df = pd.read_csv(f'{DIG}/Fig3A_chi_{d}.csv', comment='#')
        T = df.iloc[:, 0].values; y = df[[c for c in df.columns if c.endswith('_mean')][0]].values
        s = (T >= 2.0) & (T <= 40.0) & np.isfinite(y)
        out[d] = (T[s], y[s])
    return out


def ladder(r, g, f):
    """mean over copies of a per-slot quantity f (tuple value, err) on ladder group g; returns T, mean, err."""
    idx = np.where(r.group == g)[0]
    val, err = f
    Ts = np.unique(np.round(r.T[idx], 8))
    mv, me = [], []
    for t in Ts:
        j = idx[np.isclose(r.T[idx], t)]
        mv.append(np.nanmean(val[j])); me.append(np.sqrt(np.nansum(err[j] ** 2)) / len(j))
    return Ts, np.array(mv), np.array(me)


def find_groups(r):
    """Group ids by content (configs differ in group order): chi = zero-field geometric ladder, C = zero-field dlnT
    ladder, t0c / t0a = 0.05 K grids along c* / a.  Falls back to the Stage-2 order 0, 1, 2, 3."""
    out = dict(chi=0, C=1, t0c=2, t0a=3)
    reps = r.meta.get('config', {}).get('replicas', [])
    gids = sorted(set(int(g) for g in r.group))
    if len(reps) != len(gids):
        return out
    out['t0a'] = -1
    for gid, g in zip(gids, reps):
        T = g.get('T')
        if g['kind'] == 'tladder' and float(g.get('B', 0)) == 0.0 and isinstance(T, dict):
            if 'geom' in T: out['chi'] = gid
            elif 'dlnT' in T and out.get('_C') is None: out['C'] = gid; out['_C'] = 1
        elif g['kind'] == 'grid' and list(np.atleast_1d(T)) == [0.05]:
            out['t0c' if g.get('axis', 'c') == 'c' else ('t0a' if g.get('axis') == 'a' else 't0b')] = gid
    out.pop('_C', None)
    return out


def chi_model(r):
    out = {}
    g0 = find_groups(r)['chi']
    for ax in 'abc':
        T, x, e = ladder(r, g0, r.chi(ax))
        out[ax] = (T, A.chi_emu_per_mol(x), A.chi_emu_per_mol(e))
    return out


def interp_loglog(T, y, Tq):
    return np.exp(np.interp(np.log(Tq), np.log(T), np.log(y)))


def fit_chi(cm, data):
    Tp, yp = data['Bperp']; Tq, yq = data['Bpar']
    cp = interp_loglog(cm['c'][0], cm['c'][1], Tp)
    cq = 0.5 * (interp_loglog(cm['a'][0], cm['a'][1], Tq) + interp_loglog(cm['b'][0], cm['b'][1], Tq))

    def resid(Np):
        Nq = (1 - Np) / 2
        a = np.concatenate([A.chi_applied(cp, Np) / yp, A.chi_applied(cq, Nq) / yq])
        s = a.sum() / (a ** 2).sum()
        return s, s * a - 1

    res = minimize_scalar(lambda n: (resid(n)[1] ** 2).mean(), bounds=(0.30, 0.90), method='bounded')
    Np = float(res.x); s, rr = resid(Np)
    npp = len(Tp)
    # perp-only fit (N_perp, s) and the N_par prediction from the sum rule, for the out-of-sample check
    def rperp(n):
        a = A.chi_applied(cp, n) / yp; s_ = a.sum() / (a ** 2).sum(); return s_, s_ * a - 1
    rp = minimize_scalar(lambda n: (rperp(n)[1] ** 2).mean(), bounds=(0.05, 0.95), method='bounded')
    s_p, rr_p = rperp(rp.x)
    aq = A.chi_applied(cq, (1 - rp.x) / 2) / yq
    return dict(N_perp=Np, scale=float(s), rms=float(np.sqrt((rr ** 2).mean())),
                rms_perp=float(np.sqrt((rr[:npp] ** 2).mean())), rms_par=float(np.sqrt((rr[npp:] ** 2).mean())),
                maxdev=float(np.abs(rr).max()),
                perp_only=dict(N_perp=float(rp.x), scale=float(s_p), rms=float(np.sqrt((rr_p ** 2).mean())),
                               par_pred_rms=float(np.sqrt(((s_p * aq - 1) ** 2).mean()))))


def tn3(r):
    T, C, Ce = ladder(r, find_groups(r)['C'], r.C())
    s = T > 1.2
    T, C, Ce = T[s], C[s], Ce[s]
    k = int(np.argmax(C))
    lo, hi = max(k - 2, 0), min(k + 3, len(T))
    if hi - lo >= 3:
        cf = np.polyfit(T[lo:hi], C[lo:hi], 2)
        tp = -cf[1] / (2 * cf[0]) if cf[0] < 0 else T[k]
        tp = float(np.clip(tp, T[lo], T[hi - 1]))
    else:
        tp = float(T[k])
    return tp, float(C[k])


def t0_edges(r, g=2):
    """Energetic T->0 plateau edges (internal field, T) from the 0.05 K annealed grid: per field keep the lowest-energy
    copy; uud line = linear fit of e(B) on replicas with |m-1/3|<0.02; edges = crossings of the other branches."""
    idx = np.where(r.group == g)[0]
    if len(idx) == 0:
        return dict(B=[], m=[], e=[], plateau=False, lo=np.nan, hi=np.nan, width=np.nan)
    e, _ = r.e(); m, _ = r.m()
    Bs = np.unique(np.round(r.B[idx], 8))
    best = []
    for B in Bs:
        j = idx[np.isclose(r.B[idx], B)]
        jj = j[np.argmin(e[j])]
        best.append((B, e[jj], m[jj]))
    B, E, M = map(np.array, zip(*best))
    pl = np.abs(M - 1 / 3) < 0.02
    out = dict(B=B.tolist(), m=M.tolist(), e=E.tolist(), plateau=bool(pl.sum() >= 3))
    if pl.sum() < 3:
        out.update(lo=np.nan, hi=np.nan, width=0.0)
        return out
    cf = np.polyfit(B[pl], E[pl], 1)
    dE = E - np.polyval(cf, B)
    Bp = B[pl]
    # lower edge: last low-m field with dE<0 before the plateau, and the first plateau field
    low = (M < 1 / 3 - 0.02) & (B < Bp.min() + 1e-9)
    if low.any():
        bl = B[low]; dl = dE[low]
        # dE of low-m states vs uud line rises through 0 near the edge; linear crossing of the last two low-m points
        k = len(bl) - 1
        if k >= 1 and dl[k] != dl[k - 1]:
            lo = bl[k] - dl[k] * (bl[k] - bl[k - 1]) / (dl[k] - dl[k - 1])
            lo = float(np.clip(lo, bl[k], Bp.min()))
        else:
            lo = float(0.5 * (bl[k] + Bp.min()))
    else:
        lo = float(Bp.min())
    high = (M > 1 / 3 + 0.02) & (B > Bp.max() - 1e-9)
    hi = np.nan
    if high.any():
        bh, dh = B[high], dE[high]
        if dh[0] <= 0:
            hi = float(0.5 * (Bp.max() + bh[0]))
        else:
            for k in range(len(bh) - 1):
                if dh[k] > 0 >= dh[k + 1]:
                    hi = float(bh[k] + dh[k] * (bh[k + 1] - bh[k]) / (dh[k] - dh[k + 1])); break
    out.update(lo=lo, hi=hi, width=(hi - lo) if np.isfinite(hi) else np.nan, plateau_range=[float(Bp.min()), float(Bp.max())])
    return out


def applied(Bint, N, m=1 / 3, scaling='SC'):
    """S_C mapping: moment g muB S_C per spin (mu0 M = 1.444 T x S_C/S x m), fields unscaled.  S scaling: moment
    g muB S (1.444 T x m), internal fields x S/S_C."""
    if scaling == 'SC':
        return Bint + N * A.MU0_MSAT_T * m / S_OVER_SC
    return Bint * S_OVER_SC + N * A.MU0_MSAT_T * m


def score_run(d, data):
    r = A.load(d)
    cfg = r.meta['config']
    cm = chi_model(r)
    fit = fit_chi(cm, data)
    tp, cmax = tn3(r)
    fg = find_groups(r)
    ed = t0_edges(r, fg['t0c'])
    eda = t0_edges(r, fg['t0a']) if fg['t0a'] != fg['t0c'] and 't0a' in fg else dict(plateau=False)
    sc = (fit['rms'] / 0.02) ** 2 + ((tp - TN3) / (0.05 * TN3)) ** 2
    N = fit['N_perp']
    app = {}
    for scl in ('SC', 'S'):
        app[scl] = [applied(ed['lo'], N, scaling=scl), applied(ed['hi'], N, scaling=scl)]
    g1_edges = all(abs(app[s][0] - PLATEAU[0]) / PLATEAU[0] <= 0.2 and abs(app[s][1] - PLATEAU[1]) / PLATEAU[1] <= 0.2
                   for s in ('S',)) if ed['plateau'] and np.isfinite(ed['hi']) else False
    return dict(tag=cfg['tag'], jp=cfg['model']['jp_over_j'], th=cfg['model']['theta_exch'], N=r.N,
                J_mK=float(r.d['J']) * 1e3, Jp_mK=float(r.d['Jp']) * 1e3, Bsat_cl=float(r.d['Bsat_cl']),
                chi=fit, TN3=tp, Cmax=cmax, score=float(sc),
                edges_int=[ed['lo'], ed['hi']], plateau=ed['plateau'], plateau_a=eda['plateau'],
                edges_app_SC=app['SC'], edges_app_S=app['S'],
                G1=dict(N_ok=bool(0.5 <= N <= 0.75), TN3_ok=bool(abs(tp - TN3) <= 0.1 * TN3), edges_ok_S=bool(g1_edges)),
                elapsed_min=r.meta['elapsed_min'])


if __name__ == '__main__':
    root = sys.argv[1] if len(sys.argv) > 1 else 'runs/stage2'
    data = lin_chi()
    rows = []
    for d in sorted(glob.glob(os.path.join(root, '*', 'results.npz'))):
        try:
            rows.append(score_run(os.path.dirname(d), data))
        except Exception as ex:
            print('FAILED', d, ex)
    rows.sort(key=lambda x: x['score'])
    json.dump(rows, open(os.path.join(root, 'scores.json'), 'w'), indent=1, default=float)
    print(f"{'tag':22s} {'jp':>6s} {'th':>5s} {'score':>7s} {'rms%':>5s} {'r_perp':>6s} {'r_par':>6s} {'Nperp':>5s} {'s':>5s} "
          f"{'TN3':>5s} {'lo_int':>6s} {'hi_int':>6s} {'lo_S':>5s} {'hi_S':>5s} {'lo_SC':>5s} {'hi_SC':>5s} pl_a G1(N,T,edges)")
    for x in rows:
        c = x['chi']
        print(f"{x['tag']:22s} {x['jp']:6.2f} {x['th']:5.1f} {x['score']:7.2f} {100*c['rms']:5.2f} {100*c['rms_perp']:6.2f} "
              f"{100*c['rms_par']:6.2f} {c['N_perp']:5.3f} {c['scale']:5.3f} {x['TN3']:5.2f} {x['edges_int'][0]:6.2f} "
              f"{x['edges_int'][1]:6.2f} {x['edges_app_S'][0]:5.2f} {x['edges_app_S'][1]:5.2f} {x['edges_app_SC'][0]:5.2f} "
              f"{x['edges_app_SC'][1]:5.2f} {str(x['plateau_a'])[0]}    {x['G1']['N_ok']*1}{x['G1']['TN3_ok']*1}{x['G1']['edges_ok_S']*1}")
