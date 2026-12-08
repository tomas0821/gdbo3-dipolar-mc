"""Part B numbers at the selected fit point (J'/J = -0.10, Theta_exch = -4.7 K; round-3 referee R3).
Which dipolar bonds make the three-sublattice (LT) mode polarised along c*? Same machinery as pilot/lt_inplane.py
(tapered real-space sum to 55 A, which converges at the K point), dipoles kept for all, in-plane only or interlayer only
pairs, evaluated at the LT-minimum wavevector of the full matrix. Energies per spin in the S_C mapping (x S(S+1)).
Writes runs/lt_split_selected.json. Run from pilot/ (it execs pilot/lt_hsat.py's setup)."""
import numpy as np, itertools, json, os
exec(open('lt_hsat.py').read().split("import sys")[0])
SC2 = 3.5 * 4.5
TH, r = -4.7, -0.10
J = -3 * TH / (SC2 * (6 + 2 * r)); Jp = r * J


def Kq_mask(q, mode):
    K = np.zeros((3 * ns, 3 * ns), complex)
    for i in range(ns):
        jj, RR, P, d = pairs[i]
        ex = np.where(d < 3.95, J, 0.0) + np.where((d > 4.3) & (d < 4.6), Jp, 0.0)
        w = np.clip((Rcut - d) / (Rcut - Rtap), 0, 1)
        T = D0 * (np.eye(3)[None] - 3 * np.einsum('pa,pb->pab', P / d[:, None], P / d[:, None])) / d[:, None, None] ** 3 * w[:, None, None]
        inpl = np.abs(P[:, 2]) < 1.0
        keep = {'all': np.ones_like(inpl), 'inplane': inpl, 'interlayer': ~inpl, 'none': np.zeros_like(inpl)}[mode]
        T = T * keep[:, None, None] + ex[:, None, None] * np.eye(3)[None]
        ph = np.exp(1j * (P @ q))
        for j in range(ns):
            s = jj == j; K[3 * i:3 * i + 3, 3 * j:3 * j + 3] += np.einsum('p,pab->ab', ph[s], T[s])
    return (K + K.conj().T) / 2


grid = [f @ Bvec for f in itertools.product(np.arange(12) / 12, np.arange(12) / 12, np.arange(6) / 6) if any(f)]   # includes thirds along c (n_c in 3Z)
best = (1e9, None); allq = []
for q in grid:
    w = np.linalg.eigvalsh(Kq_mask(q, 'all'))[0]
    allq.append((float(w * SC2), np.linalg.solve(Bvec.T, q).round(4).tolist()))
    if w < best[0]: best = (w, q)
allq.sort(); print('lowest LT modes (x S_C^2, q_frac):', allq[:6], flush=True)
q = best[1]; out = dict(J_mK=J * 1e3, Jp_mK=Jp * 1e3, q_frac=np.linalg.solve(Bvec.T, q).round(4).tolist())
for mode in ('all', 'inplane', 'interlayer', 'none'):
    K = Kq_mask(q, mode)
    blk = [float(np.linalg.eigvalsh(K[c::3, c::3])[0] * SC2) for c in range(3)]
    out[mode] = dict(a=blk[0], b=blk[1], cstar=blk[2], cstar_gain=min(blk[0], blk[1]) - blk[2])
    print(mode, {k: round(v, 3) for k, v in out[mode].items()}, flush=True)
out['lowest_modes'] = allq[:10]
json.dump(out, open('../runs/lt_split_selected.json', 'w'), indent=1)
print(out['q_frac'])
