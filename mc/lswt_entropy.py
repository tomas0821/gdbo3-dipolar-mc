"""Harmonic Bose correction to the classical entropy on the field ladders of a production point (plan §3, M17).

For every internal field B_int of the fixed-field temperature ladders (B || c*), the classical ground state is found by
relaxing the T -> 0 grid configurations (group `grid`, T = 0.05 K) of the two nearest grid fields at B_int (lowest energy
kept); above the largest grid field the fully polarised state is used. lswt.lswt returns the harmonic spectrum for spin S
at the S-scaled field B S/S_C, which is exactly S/S_C times the classical precession spectrum w_cl of the simulated
system (spin length S_C at B_int). The Monte Carlo entropy in the harmonic regime is sum_k [1 + ln(T/w_cl,k)] (+0.008
from the ln 8 anchor), so the correction is evaluated on w_cl:
    dS(T, B_int) = (1/N) sum_k [ s_q(w_cl,k/T) - s_cl(w_cl,k/T) ],
(Fixed 2026-12-08: the first version used the S-scaled w in both terms, which leaves -ln(S_C/S) = -0.126 k_B per spin
at low T; referee R3, round 1.)
the leading correction that turns the classical Monte Carlo entropy into the quantum one at low temperature. It vanishes
as (w/T)^2/24 at high temperature and is not reliable near soft modes (critical fields) or close to T_N3, where the
harmonic picture fails.
Usage: python mc/lswt_entropy.py <run_dir> <out.json>
"""
import json, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analysis as A
import lswt as L


def main(run_dir, out):
    cfg, lat, model, W = L.build(run_dir)
    r = A.load(run_dir)
    reps = r.meta['config']['replicas']
    g_t0 = [i for i, g in enumerate(reps) if g['kind'] == 'grid' and g['axis'] == 'c' and min(g['T']) < 0.1][0]
    st = L.states(run_dir, g_t0, lat)
    Bgrid = np.array(sorted(set(round(b, 8) for b, _, _ in st)))
    lad = sorted(set(round(float(b), 8) for gid, g in enumerate(reps) if g['kind'] == 'tladder' and g.get('axis', 'c') == 'c'
                     for b in np.unique(r.B[r.group == gid])))
    if 0.0 not in lad:
        lad = [0.0] + lad
    T = np.unique(r.T[np.isin(r.group, [gid for gid, g in enumerate(reps) if g['kind'] == 'tladder'])])
    T = np.unique(np.r_[T[T <= 6.0], [0.1, 0.15]])
    res = dict(run=run_dir, T=T.tolist(), B_int=[], dS=[], w_min=[], m=[], state=[], e=[])
    N = lat.N
    for B in lad:
        h = np.zeros(3); h[2] = model.h_of_B(B)
        cands = []
        if B > Bgrid.max() * 1.02:
            n0 = np.zeros((N, 3)); n0[:, 2] = 1.0
            cands.append(('polarised', n0))
        else:
            near = Bgrid[np.argsort(np.abs(Bgrid - B))[:2]]
            cands += [(f'grid {b0:.3f}', n.copy()) for b0, ax, n in st if round(b0, 8) in set(np.round(near, 8))]
        best = None
        for lab, n0 in cands:
            n, e, rr, it = L.relax(W, n0, h)
            if best is None or e < best[1]:
                best = (lab, e, n)
        lab, e, n = best
        w, Ecl, Ezp, ok, BS = L.lswt(W, n, B, axis=2)
        w = w * np.sqrt(L.SC2) / L.S          # classical spectrum of the simulated S_C system at B_int
        d = L.s_bose_minus_classical(w, T) / N
        res['B_int'].append(B); res['dS'].append(d.tolist()); res['w_min'].append(float(w.min()))
        res['m'].append(float(n[:, 2].mean())); res['state'].append(lab); res['e'].append(float(e))
        k1 = int(np.argmin(np.abs(T - 1.0)))
        print(f'B_int {B:5.2f}  {lab:14s} m {n[:, 2].mean():.3f}  w_min {w.min():.3f} K  stable {ok}  dS(1 K) {d[k1]:+.3f}  dS(0.5 K) {d[int(np.argmin(np.abs(T - 0.5)))]:+.3f}', flush=True)
    json.dump(res, open(out, 'w'), indent=1)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
