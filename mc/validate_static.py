"""Stage-1 static validation of mc/engine.py (no long MC runs).

 V1  engine W == pilot W: real lattice (pilot/real_pilot.py) and idealised lattice (pilot/dip_pilot.py), with the
     engine's Ewald in 'pilot' mode (same alpha and k set) -> should agree to round-off; 'accurate' mode vs pilot
     quantifies the pilots' k-space truncation.
 V2  Ewald (tin-foil) vs direct Lorentz-sphere sum on the real C2/c lattice (C15 target 0.05%), for uniform x/y/z,
     random, uud(z) and 120-degree states:  e_sphere(R -> inf) = e_ewald + (2 pi / 3) D0 S(S+1) |sum n|^2 / (N V).
 V3  3-sublattice assignment (proper 3-colouring, J' stacking consistency) on 576/1152/2304-spin real lattices.
 V4  sampler exactness: independent spins with an on-site tensor A and field h; heat bath + Metropolis on-site
     correction (and over-relaxation) vs numerical quadrature; onsite='ignore' shown to be biased. Eager and CUDA graph.
Usage: ~/.venvs/umlip/bin/python mc/validate_static.py [V1 V2 V3 V4]
"""
import sys, os, time, itertools, types
from math import pi, sqrt
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import engine as E

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
dev = 'cuda'
SS = E.S_SPIN * (E.S_SPIN + 1)


def pilot_W(script, argv):
    src = open(os.path.join(ROOT, 'pilot', script)).read().split('# ---------- replicas')[0]
    old = sys.argv
    sys.argv = [script] + argv
    ns = {}
    try:
        exec(compile(src, script, 'exec'), ns)
    finally:
        sys.argv = old
    return ns['W'], ns


def V1():
    print('== V1: engine W vs pilot W')
    for script, argv, latspec, r in [('real_pilot.py', ['-0.15', '1', 'x'], {'kind': 'real', 'cells': [4, 6, 2]}, -0.15),
                                     ('dip_pilot.py', ['-0.25', '1', '1', 'x'], {'kind': 'ideal'}, -0.25)]:
        Wp, ns = pilot_W(script, argv)
        Wp = Wp.reshape(Wp.shape[0] * 3, -1)
        lat = E.make_lattice(latspec)
        assert np.allclose(lat.R, ns['R']), 'site order differs from pilot'
        for mode in ('pilot', 'accurate'):
            m = E.Model(lat, dict(theta_exch=-4.9, jp_over_j=r, ewald=mode), dev)
            We = m.W.reshape(Wp.shape)
            d = np.abs(We - Wp)
            print(f'  {script:14s} ewald={mode:8s}: J={m.J*1e3:.2f} (pilot {ns["J"]*1e3:.2f}) mK, '
                  f'max|dW|={d.max():.2e} K (max|W|={np.abs(Wp).max():.3f}), rms dW={np.sqrt((d**2).mean()):.2e}, '
                  f'onsite-block max|dW|={max(np.abs(We.reshape(lat.N,3,lat.N,3)[i,:,i,:]-Wp.reshape(lat.N,3,lat.N,3)[i,:,i,:]).max() for i in range(lat.N)):.2e}, '
                  f'ewald={m.ewald_info}')


def direct_rows(lat, Rlist):
    """Lorentz-sphere direct dipolar tensor rows (nbasis, len(R), N, 3, 3) for cutoffs in Rlist (1/A^3)."""
    rep = [lat.site_index(np.zeros(3, int), b) for b in range(lat.nbasis)]
    Rt = torch.tensor(lat.R, dtype=torch.float64, device=dev)
    rb = Rt[rep]
    h = lat.heights()
    Rmax = max(Rlist)
    nmax = [int(np.ceil(Rmax / h[c])) + 1 for c in range(3)]
    shifts = np.array(list(itertools.product(*[range(-n, n + 1) for n in nmax]))) @ lat.box
    out = torch.zeros(lat.nbasis, len(Rlist), lat.N, 3, 3, dtype=torch.float64, device=dev)
    I3 = torch.eye(3, dtype=torch.float64, device=dev)
    Rl = torch.tensor(Rlist, dtype=torch.float64, device=dev)
    d0 = Rt[None, :, :] - rb[:, None, :]
    for c0 in range(0, len(shifts), 256):
        sh = torch.tensor(shifts[c0:c0 + 256], dtype=torch.float64, device=dev)
        rv = d0[:, None, :, :] + sh[None, :, None, :]                  # nb, ns, N, 3
        rr = rv.norm(dim=-1)
        ok = (rr > 1e-6) & (rr < Rmax)
        rr_ = torch.where(ok, rr, torch.ones_like(rr))
        T = I3 / rr_[..., None, None] ** 3 - 3 * rv[..., :, None] * rv[..., None, :] / rr_[..., None, None] ** 5
        T = torch.where(ok[..., None, None], T, torch.zeros_like(T))
        for q in range(len(Rlist)):
            m = (rr < Rl[q]).to(T.dtype)[..., None, None]
            out[:, q] += (T * m).sum(1)
    return out.cpu().numpy()


def states(lat, sub):
    N = lat.N
    st = {}
    for ax, nm in enumerate('xyz'):
        n = np.zeros((N, 3)); n[:, ax] = 1; st['uniform_' + nm] = n
    rng = np.random.default_rng(3)
    n = rng.normal(size=(N, 3)); st['random'] = n / np.linalg.norm(n, axis=1, keepdims=True)
    n = np.zeros((N, 3)); n[:, 2] = np.where(sub == 2, -1.0, 1.0); st['uud_z'] = n
    ang = 2 * pi * sub / 3
    st['120_xy'] = np.stack([np.cos(ang), np.sin(ang), np.zeros(N)], 1)
    return st


def V2():
    print('== V2: Ewald (tin-foil) vs direct Lorentz-sphere sum, real C2/c lattice 4x6x2 (576 spins)')
    lat = E.make_lattice({'kind': 'real', 'cells': [4, 6, 2]})
    m = E.Model(lat, dict(theta_exch=-4.9, jp_over_j=-0.15, ewald='accurate'), dev)
    Wd = m.Wdip.reshape(3 * lat.N, 3 * lat.N) / (E.D0 * SS)          # 1/A^3 units
    Rlist = list(np.arange(60.0, 241.0, 10.0))
    t0 = time.time()
    rows = direct_rows(lat, Rlist)
    T = lat.translation_table()
    print(f'  direct rows for R = {Rlist[0]:.0f}..{Rlist[-1]:.0f} A in {time.time()-t0:.1f} s')
    full = [E.expand_rows(lat, np.ascontiguousarray(rows[:, q].transpose(0, 2, 1, 3)), T).reshape(3 * lat.N, 3 * lat.N) for q in range(len(Rlist))]
    fac = E.D0 * SS                                                  # K A^3
    print(f'  {"state":10s} {"e_ewald":>10s} {"+(2pi/3)|M|^2":>13s} {"e_direct(R=150..240 mean)":>26s} {"rel.diff":>9s}  e_direct(R)=..')
    worst = 0
    for nm, n in states(lat, m.sub).items():
        v = n.reshape(-1)
        e_ew = fac * v @ Wd @ v / (2 * lat.N)
        corr = fac * (2 * pi / 3) * (n.sum(0) ** 2).sum() / (lat.N * lat.V)
        ed = np.array([fac * v @ F @ v / (2 * lat.N) for F in full])
        sel = np.array(Rlist) >= 150
        edm = ed[sel].mean()
        ref = e_ew + corr
        rel = abs(edm - ref) / max(abs(ref), 1e-3)
        worst = max(worst, rel if abs(ref) > 0.05 else 0)
        print(f'  {nm:10s} {e_ew:10.5f} {corr:13.5f} {edm:12.5f} (spread {ed[sel].std():.1e}) {rel*100:8.3f}%  '
              + ' '.join(f'{x:.4f}' for x in ed[::3]))
    print(f'  worst relative difference (|e| > 0.05 K states): {worst*100:.3f}%  (target <= 0.05%)')


def V3():
    print('== V3: 3-sublattice assignment')
    for cells in ([4, 6, 2], [4, 6, 4], [4, 6, 8], [4, 4, 3], [4, 6, 3], [6, 6, 3], [4, 6, 6], [8, 8, 3]):
        lat = E.make_lattice({'kind': 'real', 'cells': cells})
        cJ = E.shell_rows(lat, 0.1, 3.95); cJp = E.shell_rows(lat, 4.3, 4.6)
        T = lat.translation_table()
        Jf, Jpf = E.expand_rows(lat, cJ, T), E.expand_rows(lat, cJp, T)
        s0, s, info = E.sublattices(lat, list(zip(*np.nonzero(np.triu(Jpf)))), list(zip(*np.nonzero(np.triu(Jf)))))
        print(f'  real {cells} N={lat.N}: {info}, layers={lat.nlayers}, zJ={cJ.sum(1)[0]:.0f}, zJp={cJp.sum(1)[0]:.0f}')
    lat = E.make_lattice({'kind': 'ideal'})
    cJ = E.shell_rows(lat, 0.1, 3.95); cJp = E.shell_rows(lat, 4.3, 4.6); T = lat.translation_table()
    s0, s, info = E.sublattices(lat, list(zip(*np.nonzero(np.triu(E.expand_rows(lat, cJp, T))))),
                            list(zip(*np.nonzero(np.triu(E.expand_rows(lat, cJ, T))))))
    print(f'  ideal 12x12x4: {info}')


def exact_single_spin(A, h, beta, ngrid=400):
    th = (np.arange(ngrid) + 0.5) * pi / ngrid
    ph = (np.arange(2 * ngrid) + 0.5) * pi / ngrid
    TH, PH = np.meshgrid(th, ph, indexing='ij')
    n = np.stack([np.sin(TH) * np.cos(PH), np.sin(TH) * np.sin(PH), np.cos(TH)], -1)
    En = 0.5 * np.einsum('...a,ab,...b->...', n, A, n) - n @ h
    w = np.exp(-beta * (En - En.min())) * np.sin(TH)
    w /= w.sum()
    return dict(nz=(w * n[..., 2]).sum(), nx=(w * n[..., 0]).sum(), nz2=(w * n[..., 2] ** 2).sum(),
                nx2=(w * n[..., 0] ** 2).sum(), e=(w * En).sum())


def V4():
    print('== V4: sampler exactness (independent spins, on-site tensor + field), vs quadrature')
    N, Rn, beta = 96, 64, 1 / 0.4
    A = np.array([[-0.9, 0.25, 0.0], [0.25, 0.3, 0.1], [0.0, 0.1, 0.8]])        # K (E_onsite = 1/2 n.A.n)
    h = np.array([0.15, 0.0, 0.25])
    ex = exact_single_spin(A, h, beta)
    W = np.zeros((N, 3, N, 3))
    for i in range(N):
        W[i, :, i, :] = A
    print(f'  exact: <nx>={ex["nx"]:.4f} <nz>={ex["nz"]:.4f} <nx^2>={ex["nx2"]:.4f} <nz^2>={ex["nz2"]:.4f} <e>={ex["e"]:.4f}')
    for onsite, n_or, graph in [('mh', 0, True), ('mh', 2, True), ('ignore', 0, True), ('mh', 0, False)]:
        torch.manual_seed(1)
        sw = E.Sweeper(W, Rn, block=48, onsite=onsite, device=dev)
        sw.n.copy_(torch.randn(Rn, N, 3, device=dev)); sw.h.copy_(torch.tensor(h, dtype=torch.float32, device=dev).expand(Rn, 3))
        sw.refresh(); sw.beta.fill_(beta)
        if graph:
            sw.capture(); sw.refresh()
        acc = []
        for s in range(1500 if graph else 400):
            sw.sweep(E.Sweeper.HB)
            for _ in range(n_or):
                sw.sweep(E.Sweeper.OR)
            if s % 100 == 0:
                sw.refresh()
            if s >= (300 if graph else 100):
                n = sw.n
                acc.append(torch.stack([n[..., 0].mean(), n[..., 2].mean(), (n[..., 0] ** 2).mean(), (n[..., 2] ** 2).mean(),
                                        (sw.energy() / N).mean()]).cpu().numpy())
        a = np.array(acc)
        mu = a.mean(0)
        nb = 10
        a = a[:len(a) // nb * nb]
        se = a.reshape(nb, -1, 5).mean(1).std(0) / sqrt(nb)
        ref = np.array([ex['nx'], ex['nz'], ex['nx2'], ex['nz2'], ex['e']])
        z = (mu - ref) / se
        print(f'  onsite={onsite:6s} n_or={n_or} graph={graph!s:5s}: ' + ' '.join(f'{v:.4f}' for v in mu)
              + f'  | max |z| = {np.abs(z).max():.1f}  (z: ' + ' '.join(f'{x:+.1f}' for x in z) + ')')


if __name__ == '__main__':
    todo = sys.argv[1:] or ['V1', 'V2', 'V3', 'V4']
    for t in todo:
        t0 = time.time(); globals()[t](); print(f'  [{t}: {time.time()-t0:.1f} s]', flush=True)
