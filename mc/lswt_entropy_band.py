"""Order-1/S ambiguity of the harmonic Bose correction (referee R1, round 2, 2026-12-08).

The production correction (mc/lswt_entropy.py) evaluates both oscillator entropies on the classical spectrum w_cl of the
simulated spins (length S_C, internal field B):
    dS_hi = (1/N) sum_k [ s_q(w_cl,k/T) - s_cl(w_cl,k/T) ],
which vanishes at high T and removes the classical harmonic entropy exactly at low T, leaving the Bose entropy of w_cl.
The physical spin-S system at the same internal field has the spectrum w_q (LSWT for spin S at B, about the classical
ground state of the spin-S model, which is the S_C-model state at B S_C/S). The low-temperature alternative is
    dS_lo = (1/N) sum_k [ s_q(w_q,k/T) - s_cl(w_cl,k/T) ],
which leaves the Bose entropy of the physical spectrum as T -> 0 but tends to (1/N) sum_k ln(w_cl,k/w_q,k) != 0 at high
T, so it is only a low-temperature edge (T below the magnon bandwidth). The two bracket the harmonic correction.
Usage: python mc/lswt_entropy_band.py <run_dir> <out.json>
"""
import json, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analysis as A
import lswt as L


def relax_torch(W, n, h, tol=1e-6, itmax=6000):
    """Same projected-gradient/Barzilai-Borwein minimiser as lswt.relax, on the GPU (float64) when available."""
    import torch
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    Wt = relax_torch.cache.get(id(W))
    if Wt is None:
        Wt = torch.as_tensor(W, dtype=torch.float64, device=dev); relax_torch.cache = {id(W): Wt}
    n = torch.as_tensor(n, dtype=torch.float64, device=dev); n = n / n.norm(dim=1, keepdim=True)
    ht = torch.as_tensor(h, dtype=torch.float64, device=dev)
    lam = float(Wt.abs().sum(1).max())
    step = 0.3 / lam
    g_old = x_old = None
    res = float('inf')
    for it in range(itmax):
        F = ht[None, :] - (Wt @ n.reshape(-1)).reshape(-1, 3)
        Ft = F - (F * n).sum(1, keepdim=True) * n
        if it % 50 == 0 or it == itmax - 1:
            res = float(Ft.abs().max())
            if res < tol:
                break
        if g_old is not None:
            s_ = (n - x_old).reshape(-1); y = (-Ft + g_old).reshape(-1)
            sy = float(s_ @ y)
            step = min(max(float(s_ @ s_) / sy, 0.05 / lam), 20 / lam) if sy > 0 else 0.3 / lam
        x_old, g_old = n.clone(), -Ft
        n = n + step * Ft
        n = n / n.norm(dim=1, keepdim=True)
    e = 0.5 * n.reshape(-1) @ Wt @ n.reshape(-1) - (n @ ht).sum()
    return n.cpu().numpy(), float(e) / len(n), res, it


relax_torch.cache = {}
if os.environ.get('BAND_GPU', '1') == '1':
    L.relax = relax_torch


def ground(W, model, st, Bgrid, B):
    h = np.zeros(3); h[2] = model.h_of_B(B)
    N = len(st[0][2])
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
    return best


def main(run_dir, out, only=None):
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
    N = lat.N
    fs = np.sqrt(L.SC2) / L.S
    res = dict(run=run_dir, T=T.tolist(), B_int=[], dS_hi=[], dS_lo=[], w_min_cl=[], w_min_q=[], state_cl=[], state_q=[])
    if only is not None:
        lad = [b for b in lad if any(abs(b - o) < 1e-6 for o in only)]
    for B in lad:
        lab, e, n = ground(W, model, st, Bgrid, B)
        w, _, _, ok, _ = L.lswt(W, n, B, axis=2)
        wcl = np.sort(w * fs)
        Bq = B * fs                                   # S_C-model field whose ground state is the spin-S state at B
        labq, eq, nq = ground(W, model, st, Bgrid, Bq)
        wq, _, _, okq, BS = L.lswt(W, nq, Bq, axis=2)  # spin-S spectrum at B_S = Bq S/S_C = B
        wq = np.sort(wq)
        keep = (wcl > 1e-6) & (wq > 1e-6)
        hi = L.s_bose_minus_classical(wcl[keep], T) / N
        lo = (L.s_bose_minus_classical(wq[keep], T) + np.sum(np.log(wcl[keep]) - np.log(wq[keep]))) / N
        res['B_int'].append(B); res['dS_hi'].append(hi.tolist()); res['dS_lo'].append(lo.tolist())
        res['w_min_cl'].append(float(wcl.min())); res['w_min_q'].append(float(wq.min()))
        res['state_cl'].append(lab); res['state_q'].append(labq)
        k = [int(np.argmin(np.abs(T - t))) for t in (0.9, 1.5, 2.0, 3.0)]
        print(f'B_int {B:5.2f}  {lab:12s}/{labq:12s} wmin {wcl.min():.2f}/{wq.min():.2f} K  '
              f'hi {np.round(hi[k], 3)}  lo {np.round(lo[k], 3)}  stable {ok}/{okq}', flush=True)
    json.dump(res, open(out, 'w'), indent=1)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], [float(x) for x in sys.argv[3].split(',')] if len(sys.argv) > 3 else None)
