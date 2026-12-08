"""Linear spin-wave (1/S) corrections on the real C2/c lattice with exact Ewald dipoles (plan §3, M14, M17).

For a run directory with a T -> 0 grid (group g, B || axis), the final 0.05 K spin configurations are read from the
checkpoint, relaxed to the nearest classical minimum (projected gradient with Barzilai-Borwein steps; the on-site
self-image blocks W_ii, 0.011 K at 4x4x3 against J S_C^2 = 2.6 K, are dropped), and expanded to harmonic order in
Holstein-Primakoff bosons for spin S = 7/2:
    H = 1/2 sum_ij S_i.Jt_ij.S_j - g muB B_S sum_i S_i,     Jt = W / S_C^2 (engine couplings carry S_C^2 = S(S+1)),
    S_i ~ sqrt(S/2) (u_i* a_i + u_i a_i^+) + n_i (S - a_i^+ a_i),   u_i = e1_i + i e2_i,
    A_ij = (S/2) u_i^T Jt_ij u_j* + delta_ij n_i.F_i,   B_ij = (S/2) u_i^T Jt_ij u_j,   F_i = g muB B_S - S sum_j Jt_ij n_j,
    E_0 = E_cl(S) + 1/2 sum_k w_k - 1/2 Tr A     (Colpa: w from the Cholesky factor of [[A, B], [B*, A*]]).
A classical state found by the engine at internal field B (S_C mapping) is the S-state at B_S = B S/S_C.
The harmonic zero-point energy shifts the energetic T -> 0 plateau edges (crossings of the m = 1/3 branch with its
neighbours); the harmonic Bose-minus-classical entropy, sum_k [s_q(w_k/T) - s_cl(w_k/T)] / N, is the low-T correction to
the classical Monte Carlo entropy.
Usage: python mc/lswt.py <run_dir> [group] [out.json]
"""
import json, os, sys
from math import sqrt
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import engine as E

S = E.S_SPIN
SC2 = S * (S + 1)
GMU = E.G_FACTOR * E.MU_B          # K/T


def build(run_dir):
    cfg = json.load(open(os.path.join(run_dir, 'summary.json')))['config']
    lat = E.make_lattice(cfg['lattice'])
    model = E.Model(lat, cfg['model'], device='cpu')
    W = model.W.reshape(3 * lat.N, 3 * lat.N).copy()
    for i in range(lat.N):
        W[3 * i:3 * i + 3, 3 * i:3 * i + 3] = 0.0
    return cfg, lat, model, W


def relax(W, n, h, tol=1e-6, itmax=6000):
    """Classical minimum of 1/2 n.W.n - h.sum n (engine units), unit spins, from initial n (N,3)."""
    n = n / np.linalg.norm(n, axis=1, keepdims=True)
    lam = np.abs(W).sum(1).max()
    step = 0.3 / lam
    g_old = x_old = None
    for it in range(itmax):
        F = h[None, :] - (W @ n.reshape(-1)).reshape(-1, 3)
        Ft = F - (F * n).sum(1, keepdims=True) * n
        res = np.abs(Ft).max()
        if res < tol:
            break
        if g_old is not None:
            s = (n - x_old).reshape(-1); y = (-Ft + g_old).reshape(-1)
            sy = s @ y
            step = np.clip((s @ s) / sy, 0.05 / lam, 20 / lam) if sy > 0 else 0.3 / lam
        x_old, g_old = n.copy(), -Ft
        n = n + step * Ft
        n /= np.linalg.norm(n, axis=1, keepdims=True)
    e = 0.5 * n.reshape(-1) @ W @ n.reshape(-1) - (n @ h).sum()
    return n, e / len(n), float(res), it


def frames(n):
    ref = np.where(np.abs(n[:, 2:3]) < 0.9, np.array([[0, 0, 1.0]]), np.array([[1.0, 0, 0]]))
    e1 = np.cross(ref, n); e1 /= np.linalg.norm(e1, axis=1, keepdims=True)
    e2 = np.cross(n, e1)
    return e1 + 1j * e2


def lswt(W, n, B_eng, axis=2):
    """Harmonic spectrum for spin S at B_S = B_eng S/S_C (engine state n). Returns w (K), E_cl(S)/N, E_zp/N, ok."""
    N = len(n)
    Jt = W / SC2
    BS = B_eng * S / sqrt(SC2)
    hb = np.zeros(3); hb[axis] = GMU * BS
    u = frames(n)
    J4 = Jt.reshape(N, 3, N, 3)
    F = hb[None, :] - S * np.einsum('iajb,jb->ia', J4, n)
    diag = (n * F).sum(1)
    Aij = 0.5 * S * np.einsum('ia,iajb,jb->ij', u, J4, u.conj())
    Bij = 0.5 * S * np.einsum('ia,iajb,jb->ij', u, J4, u)
    Aij[np.diag_indices(N)] += diag
    M = np.block([[Aij, Bij], [Bij.conj(), Aij.conj()]])
    M = 0.5 * (M + M.conj().T)
    ok = True
    try:
        K = np.linalg.cholesky(M + 1e-10 * np.eye(2 * N))
    except np.linalg.LinAlgError:
        ok = False
        ev = np.linalg.eigvals(np.diag(np.r_[np.ones(N), -np.ones(N)]) @ M)
        w = np.sort(np.abs(ev.real))[N:]
    if ok:
        Kd = K.conj().T
        eta = np.r_[np.ones(N), -np.ones(N)]
        L = np.linalg.eigvalsh((Kd * eta[None, :]) @ K)
        w = np.sort(L)[N:]
    Ecl = (S * S / SC2) * (0.5 * n.reshape(-1) @ W @ n.reshape(-1) - sqrt(SC2) * GMU * B_eng * n[:, axis].sum()) / N
    Ezp = (0.5 * w.sum() - 0.5 * np.trace(Aij).real) / N
    return w, Ecl, Ezp, ok, BS


def s_bose_minus_classical(w, T):
    w = np.asarray(w)[np.asarray(w) > 1e-6]
    x = w[None, :] / np.asarray(T)[:, None]
    sq = x / np.expm1(x) - np.log(-np.expm1(-x))
    scl = 1 - np.log(x)
    return (sq - scl).sum(1)


def states(run_dir, group, lat):
    import analysis as A
    r = A.load(run_dir)
    if os.path.exists(os.path.join(run_dir, 'n_final.npy')):          # multi-model split dirs: already per slot
        nn = np.load(os.path.join(run_dir, 'n_final.npy')).astype(float); ros = np.arange(len(nn))
    else:
        ck = torch.load(os.path.join(run_dir, 'checkpoint.pt.done'), weights_only=False)
        nn = ck['n'].numpy().astype(float); ros = ck['rep_of_slot'].numpy()
    idx = np.where(r.group == group)[0]
    idx = idx[np.isclose(r.T[idx], r.T[idx].min())]
    return [(float(r.B[i]), int(r.axis[i]), nn[ros[i]]) for i in idx]


def edges_with_zp(run_dir, group=2, out=None, Tgrid=None):
    cfg, lat, model, W = build(run_dir)
    st = states(run_dir, group, lat)
    relaxed = []
    best = {}
    for B, ax, n0 in st:
        if not (0.06 <= B / model.Bsat_cl <= 0.85):
            continue
        h = np.zeros(3); h[ax] = model.h_of_B(B)
        n, e, res, it = relax(W, n0, h)
        m = n[:, ax].mean()
        k = round(B, 8)
        if k not in best or e < best[k][0]:
            best[k] = (e, (B, ax, n, m))
    relaxed = [v[1] for _, v in sorted(best.items())]
    # branch continuation: evaluate every distinct relaxed state at every field of the grid near its own field
    Bs = sorted(set(round(b, 8) for b, _, _, _ in relaxed))
    table = {}
    for B0, ax, n0, m0 in relaxed:
        cls = 'low' if m0 < 1 / 3 - 0.02 else ('uud' if m0 < 1 / 3 + 0.02 else 'high')
        k0 = int(np.argmin(np.abs(np.array(Bs) - B0)))
        for B in Bs[max(k0 - 3, 0):k0 + 4]:
            h = np.zeros(3); h[ax] = model.h_of_B(B)
            n, e, res, it = relax(W, n0, h)
            m = n[:, ax].mean()
            c2 = 'low' if m < 1 / 3 - 0.02 else ('uud' if m < 1 / 3 + 0.02 else 'high')
            if c2 != cls:
                continue
            key = (cls, round(B, 8))
            if key not in table or e < table[key][0] - 1e-9:
                table[key] = (e, n, m)
    res = dict(run=run_dir, Bsat_cl=model.Bsat_cl, branches={})
    for (cls, B), (e, n, m) in sorted(table.items()):
        w, Ecl, Ezp, ok, BS = lswt(W, n, B, axis=2)
        res['branches'].setdefault(cls, []).append(dict(B=B, B_S=BS, m=float(m), E_eng=float(e), E_cl_S=float(Ecl),
                                                        E_zp=float(Ezp), stable=bool(ok), w_min=float(w.min())))
    # crossings: uud vs low (lower edge) and uud vs high (upper edge), classical (S) and with zero point
    def cross(a, b, key):
        da = {round(x['B'], 8): x for x in a}; db = {round(x['B'], 8): x for x in b}
        common = sorted(set(da) & set(db))
        if len(common) < 2:
            return None
        Bc = np.array(common)
        d = np.array([(da[k]['E_cl_S'] + (da[k]['E_zp'] if key == 'q' else 0)) -
                      (db[k]['E_cl_S'] + (db[k]['E_zp'] if key == 'q' else 0)) for k in common])
        for k in range(len(Bc) - 1):
            if d[k] * d[k + 1] <= 0 and d[k] != d[k + 1]:
                return float(Bc[k] + d[k] * (Bc[k + 1] - Bc[k]) / (d[k] - d[k + 1]))
        return None
    br = res['branches']
    fs = S / sqrt(SC2)
    out_e = {}
    for lab, other in (('lower', 'low'), ('upper', 'high')):
        if 'uud' in br and other in br:
            c_cl = cross(br['uud'], br[other], 'cl'); c_q = cross(br['uud'], br[other], 'q')
            out_e[lab] = dict(B_int_SC=c_cl, B_S_classical=None if c_cl is None else c_cl * fs,
                              B_S_lswt=None if c_q is None else c_q * fs, method='overlap crossing')
    # Upper edge without branch overlap: the uud state is rigid (m = 1/3), so its classical energy is exactly linear in B
    # and its zero-point energy smooth; extrapolate both from the last 6 uud fields and cross the interpolated high branch.
    if 'uud' in br and 'high' in br and (out_e.get('upper') or {}).get('B_int_SC') is None:
        u = [x for x in br['uud'] if abs(x['m'] - 1 / 3) < 0.005][-6:]
        hb = sorted(br['high'], key=lambda x: x['B'])
        if len(u) >= 3 and len(hb) >= 3:
            Bu = np.array([x['B'] for x in u])
            pc = np.polyfit(Bu, [x['E_cl_S'] for x in u], 1); pz = np.polyfit(Bu, [x['E_zp'] for x in u], 1)
            Bh = np.array([x['B'] for x in hb]); Eh = np.array([x['E_cl_S'] for x in hb]); Zh = np.array([x['E_zp'] for x in hb])
            Bf = np.linspace(Bh[0], Bh[-1], 2000)
            def xing(q):
                d = np.interp(Bf, Bh, Eh + (Zh if q else 0)) - (np.polyval(pc, Bf) + (np.polyval(pz, Bf) if q else 0))
                k = np.where((d[:-1] > 0) & (d[1:] <= 0))[0]
                return float(Bf[k[0]]) if len(k) else None
            c_cl, c_q = xing(False), xing(True)
            out_e['upper'] = dict(B_int_SC=c_cl, B_S_classical=None if c_cl is None else c_cl * fs,
                                  B_S_lswt=None if c_q is None else c_q * fs, method='uud linear extrapolation')
    # Lower edge, continuous: the field where the uud magnon gap closes (linear extrapolation of w_min from the
    # lowest-field uud points where it rises), and where the low branch's m reaches 1/3 - 0.01.
    if 'uud' in br:
        u = [x for x in sorted(br['uud'], key=lambda x: x['B']) if abs(x['m'] - 1 / 3) < 0.005]
        if len(u) >= 3:
            Bw = np.array([x['B'] for x in u[:3]]); ww = np.array([x['w_min'] for x in u[:3]])
            pw = np.polyfit(Bw, ww, 1)
            Bsoft = float(-pw[1] / pw[0]) if pw[0] > 0 else None
            lo = out_e.get('lower') or {}
            if lo.get('B_int_SC') is None:
                allb = sorted([x for k in ('low', 'uud') for x in br.get(k, [])], key=lambda x: x['B'])
                Bm = np.array([x['B'] for x in allb]); mm = np.array([x['m'] for x in allb])
                Bm13 = float(np.interp(1 / 3 - 0.01, mm, Bm)) if mm.max() >= 1 / 3 - 0.01 else None
                out_e['lower'] = dict(B_int_SC=Bsoft, B_S_classical=None if Bsoft is None else Bsoft * fs,
                                      B_S_lswt=None, B_int_m13=Bm13, method='uud gap closing (continuous edge)')
    res['edges'] = out_e
    # Bose entropy correction at zero field (lowest-field low branch relaxed at B=0) and inside the plateau
    Tg = np.array(Tgrid if Tgrid is not None else [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.2, 1.5])
    low = sorted([(B, n) for B, ax, n, m in relaxed if m < 0.31], key=lambda x: x[0])
    ent = {}
    if low:
        n0, e0, _, _ = relax(W, low[0][1], np.zeros(3))
        w, *_ = lswt(W, n0, 0.0)
        ent['B0'] = dict(T=Tg.tolist(), dS=(s_bose_minus_classical(w, Tg) / len(n0)).tolist(), w_min=float(w.min()),
                         w_med=float(np.median(w)))
    if 'uud' in br:
        mid = br['uud'][len(br['uud']) // 2]
        e_, n_, m_ = table[('uud', round(mid['B'], 8))]
        w, *_ = lswt(W, n_, mid['B'])
        ent['uud'] = dict(B=mid['B'], T=Tg.tolist(), dS=(s_bose_minus_classical(w, Tg) / len(n_)).tolist(),
                          w_min=float(w.min()))
    res['entropy_bose_minus_classical'] = ent
    if out:
        json.dump(res, open(out, 'w'), indent=1)
    return res


if __name__ == '__main__':
    rd = sys.argv[1]
    g = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    out = sys.argv[3] if len(sys.argv) > 3 else os.path.join(rd, 'lswt.json')
    res = edges_with_zp(rd, g, out)
    print(json.dumps(res['edges'], indent=1))
    for k, v in res['entropy_bose_minus_classical'].items():
        print(k, 'dS(T) =', ' '.join(f'{t}:{d:+.3f}' for t, d in zip(v['T'], v['dS'])), 'w_min', round(v['w_min'], 4))
    for cls, L in res['branches'].items():
        print(cls, len(L), 'fields; unstable:', sum(not x['stable'] for x in L),
              'Ezp range', round(min(x['E_zp'] for x in L), 4), round(max(x['E_zp'] for x in L), 4))
