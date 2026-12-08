"""GdBO3 production Monte Carlo engine (Stage 1; seeded from pilot/real_pilot.py).

Model: classical Heisenberg exchange (J on the 6 in-plane bonds < 3.95 A, J' on the 2 eclipsed interlayer bonds
4.3-4.6 A, optional extra shells for the J2 sensitivity term) plus exact Ewald dipoles (tin-foil boundary = internal
field), on the real C2/c Gd lattice (Lin SI, 100 K) or the idealised AA-stacked triangular lattice of pilot/dip_pilot.py.

Classical mapping (El Mendili-Zhitomirsky, default 'SC'): unit vectors n_i; couplings x S(S+1); Zeeman g muB B sqrt(S(S+1)).
'S' scaling (couplings x S^2, Zeeman x S) is available for the S/S_C bracket.  Energies in K, fields in T (internal).
Cartesian axes: x = a, y = b, z = c* (normal to the triangular layers).

Energy: E = 1/2 sum_ij n_i W_ij n_j - sum_i h.n_i, with W (3N x 3N) symmetric and its 3x3 diagonal blocks W_ii holding the
on-site quadratic terms (the dipolar interaction of a spin with its own periodic images, plus any single-ion term).

Sampler (per site, blocked sequential sweeps on the GPU, all replicas in parallel):
  * heat-bath proposal in the local field F_i = h - sum_{j!=i} W_ij n_j (exact for the linear part);
  * over-relaxation: reflection of n_i about F_i (microcanonical for the linear part);
  * both followed by a Metropolis accept/reject on the on-site quadratic part 1/2 n_i.W_ii.n_i, which makes the chain exact
    for the full energy (onsite='mh'; this is also the R3b single-ion D route).  onsite='ignore' reproduces the pilots,
    which dropped W_ii from the sampler but kept it in the measured energy.
  * one 'sweep' = 1 heat-bath pass + n_or over-relaxation passes; a sweep can be captured as a CUDA graph.
Ensembles (any mix in one process; replicas are nearly free on the GPU):
  * 'tladder': fixed field, list of temperatures, optional parallel tempering (beta swaps between neighbours);
  * 'grid'   : T x B grid of independent annealed replicas (pilot style);
  * 'branch' : fixed T, field ladder swept up or down; replica k rides the sweep and parks at B_k (hysteresis branches
               for the Bc2 free-energy crossing).
Observables per measurement (per spin): e, e^2, m_a,b,c*, m^2 per axis (chi along a, b, c* from zero-field fluctuations),
|m|, m along the field axis, 3-sublattice order parameters O_z (c* components; =1 for perfect uud) and O_xy (in-plane;
=1 for the 120-degree state), coherent (in phase along the eclipsed J' columns; needs n_c = multiple of 3 on the real lattice)
and layer-incoherent (rms over layers, any stacking), with 2nd/4th moments (Binder cumulants).
Checkpoint every `checkpoint_every` sweeps (atomic write); a run restarts automatically from its checkpoint.

Usage:  python mc/engine.py run mc/configs/<cfg>.json [--out runs/<tag>] [--no-graph] [--max-minutes M]
"""
import argparse, hashlib, itertools, json, math, os, sys, time
from math import pi, sqrt
import numpy as np
import torch

# ----------------------------------------------------------------------------------------------- constants
S_SPIN = 3.5
G_FACTOR = 2.0
MU_B = 0.67171            # K/T
D0 = 4 * 0.62300          # mu0 (g muB)^2 / (4 pi kB) for g = 2, in K A^3
LIN_CELL = dict(a=11.4684, b=6.6318, c=9.6703, beta=112.842)          # Lin SI Table S1, 100 K
LIN_SITES = [(0.25, 0.25, 0.0), (0.08527, 0.25548, 0.49939)]           # Gd1 4c, Gd2 8f
AXES = {'a': 0, 'x': 0, 'b': 1, 'y': 1, 'c': 2, 'c*': 2, 'z': 2}
OBS = ['e', 'e2', 'mx', 'my', 'mz', 'mx2', 'my2', 'mz2', 'mabs', 'mpar', 'mpar2',
       'Oz', 'Oz2', 'Oz4', 'Oxy', 'Oxy2', 'Oxy4',          # coherent: in-phase along the J' columns
       'Ozl', 'Ozl2', 'Ozl4', 'Oxyl', 'Oxyl2', 'Oxyl4']    # layer-incoherent: rms over layers (any stacking)


def scale_factors(scaling):
    SS = S_SPIN * (S_SPIN + 1)
    if scaling == 'SC':
        return SS, sqrt(SS)          # coupling factor, Zeeman factor
    if scaling == 'S':
        return S_SPIN ** 2, S_SPIN
    raise ValueError(scaling)


# ----------------------------------------------------------------------------------------------- lattices
class Lattice:
    """Sites indexed as cell_index * nbasis + basis, cell_index = (i * n2 + j) * n3 + k (same order as the pilots)."""

    def __init__(self, cell_vecs, basis_cart, cells, kind, K_inplane, layer_dz):
        self.kind = kind
        self.A = np.asarray(cell_vecs, float)
        self.basis = np.asarray(basis_cart, float)
        self.cells = tuple(int(c) for c in cells)
        n1, n2, n3 = self.cells
        cidx = np.array([[i, j, k] for i in range(n1) for j in range(n2) for k in range(n3)])
        self.cell_of = np.repeat(cidx, len(self.basis), axis=0)
        self.basis_of = np.tile(np.arange(len(self.basis)), len(cidx))
        self.R = self.cell_of @ self.A + self.basis[self.basis_of]
        self.N = len(self.R)
        self.nbasis = len(self.basis)
        self.box = np.vstack([n1 * self.A[0], n2 * self.A[1], n3 * self.A[2]])
        self.V = abs(np.linalg.det(self.box))
        self.K = np.asarray(K_inplane, float)
        self.dz = layer_dz
        self.nlayers = int(round(self.box[:, 2].sum() / layer_dz)) if kind == 'ideal' else 2 * n3
        self.layer = np.mod(np.round(self.R[:, 2] / layer_dz).astype(int), self.nlayers)

    def heights(self):
        inv = np.linalg.inv(self.box)
        return 1.0 / np.linalg.norm(inv, axis=0)      # box height along each lattice direction

    def site_index(self, cell, b):
        n1, n2, n3 = self.cells
        c = np.mod(cell, self.cells)
        return ((c[..., 0] * n2 + c[..., 1]) * n3 + c[..., 2]) * self.nbasis + b

    def translation_table(self):
        """T[i, j] = index of the site that j maps to under the translation taking site i's cell to cell 0."""
        T = np.empty((self.N, self.N), dtype=np.int64)
        for i in range(self.N):
            T[i] = self.site_index(self.cell_of - self.cell_of[i], self.basis_of)
        return T


def lattice_real(cells=(4, 6, 2)):
    p = LIN_CELL
    be = np.radians(p['beta'])
    A = np.array([[p['a'], 0, 0], [0, p['b'], 0], [p['c'] * np.cos(be), 0, p['c'] * np.sin(be)]])

    def ops(q):
        x, y, z = q
        out = []
        for t in [(0, 0, 0), (0.5, 0.5, 0)]:
            for v in [(x, y, z), (-x, y, 0.5 - z), (-x, -y, -z), (x, -y, 0.5 + z)]:
                out.append(np.mod(np.array(v) + t, 1.0))
        return out
    F = []
    for q in LIN_SITES:
        for v in ops(q):
            if not any(np.allclose(v, f, atol=1e-4) for f in F):
                F.append(v)
    F = np.array(F)
    # in-plane triangular lattice: NN direction along a with a_t = a/3 -> K = 4 pi/(3 a_t) x = (4 pi / a) x
    return Lattice(A, F @ A, cells, 'real', [4 * pi / p['a'], 0, 0], p['c'] * np.sin(be) / 2)


def lattice_ideal(L=12, Lz=4, a=3.83, dz=4.456):
    A = np.array([[a, 0, 0], [a / 2, a * sqrt(3) / 2, 0], [0, 0, dz]])
    return Lattice(A, np.zeros((1, 3)), (L, L, Lz), 'ideal', [4 * pi / (3 * a), 0, 0], dz)


def make_lattice(spec):
    if spec.get('kind', 'real') == 'real':
        return lattice_real(tuple(spec.get('cells', (4, 6, 2))))
    return lattice_ideal(spec.get('L', 12), spec.get('Lz', 4), spec.get('a', 3.83), spec.get('dz', 4.456))


def sublattices(lat, Jp_pairs, J_pairs):
    """3-colouring of each triangular layer from the in-plane K phase propagated along minimum-image J bonds (s0), and a
    'coherent' colouring s whose layer offsets keep the eclipsed J' partners on the same sublattice (in-phase stacking).
    The coherent colouring is consistent around the periodic box only if the J' columns close on the same sublattice:
    on the C2/c lattice each c translation shifts the J' column by ~one in-plane bond (c cos(beta) = -3.75 A ~ -a/3),
    so in-phase-stacked 3-sublattice order needs n_c to be a multiple of 3."""
    from collections import deque
    inv = np.linalg.inv(lat.box)

    def disp(i, j):
        d = lat.R[j] - lat.R[i]
        f = d @ inv
        f -= np.round(f)
        return f @ lat.box
    unit = 2 * pi / 3
    adj = [[] for _ in range(lat.N)]
    for i, j in J_pairs:
        x = disp(i, j) @ lat.K / unit
        adj[i].append((j, x)); adj[j].append((i, -x))
    s0 = np.full(lat.N, -1)
    resid = 0.0
    for st in range(lat.N):
        if s0[st] >= 0:
            continue
        s0[st] = 0
        q = deque([st])
        while q:
            i = q.popleft()
            for j, x in adj[i]:
                resid = max(resid, abs(x - round(x)))
                if s0[j] < 0:
                    s0[j] = (s0[i] + int(round(x))) % 3
                    q.append(j)
    ok_layer = all((s0[i] + int(round(x))) % 3 == s0[j] for i in range(lat.N) for j, x in adj[i])
    ok_j = all(s0[i] != s0[j] for i, j in J_pairs)
    # layer offsets along J' bonds (in-phase stacking)
    off = np.full(lat.nlayers, -1)
    off[0] = 0
    for _ in range(lat.nlayers):
        for i, j in Jp_pairs:
            li, lj = lat.layer[i], lat.layer[j]
            if off[li] >= 0 and off[lj] < 0:
                off[lj] = (s0[i] + off[li] - s0[j]) % 3
            elif off[lj] >= 0 and off[li] < 0:
                off[li] = (s0[j] + off[lj] - s0[i]) % 3
    s = np.mod(s0 + off[lat.layer], 3)
    bad = sum(s[i] != s[j] for i, j in Jp_pairs)
    return s0, s, dict(phase_residual=float(resid), layers_consistent=bool(ok_layer), proper_colouring=bool(ok_j),
                       stacking_consistent=bool(bad == 0), Jp_bonds_off_sublattice=int(bad), n_Jp=len(Jp_pairs),
                       counts=np.bincount(s, minlength=3).tolist())


# ----------------------------------------------------------------------------------------------- interaction matrix
def _ewald_params(lat, mode):
    if mode == 'pilot':        # exactly pilot/real_pilot.py
        al = 5.6 / min(np.linalg.norm(lat.box, axis=1))
        rec = 2 * pi * np.linalg.inv(lat.box).T
        kmax = [int(np.ceil(2 * al * 3.2 / np.linalg.norm(rec[c]))) for c in range(3)]
        ms = np.array([k for k in itertools.product(*[range(-m, m + 1) for m in kmax]) if any(k)])
        ks = ms @ rec
        k2 = (ks ** 2).sum(1)
        keep = np.exp(-k2 / (4 * al * al)) > 1e-12
        return al, np.array(list(itertools.product([-1, 0, 1], repeat=3))), ks[keep], 1.0
    # 'accurate': real-space cutoff = smallest box height, alpha r_c = 5.6, k_c = 11.2 alpha (exp(-31.4) ~ 2e-14),
    # half-space k vectors with weight 2
    h = lat.heights()
    rc = h.min()
    al = 5.6 / rc
    kc = 2 * al * 5.6
    rec = 2 * pi * np.linalg.inv(lat.box).T
    mmax = [int(np.ceil(kc * np.linalg.norm(lat.box[c]) / (2 * pi))) + 1 for c in range(3)]
    rng = [np.arange(-m, m + 1) for m in mmax]
    ms = np.stack(np.meshgrid(*rng, indexing='ij'), -1).reshape(-1, 3)
    half = (ms[:, 0] > 0) | ((ms[:, 0] == 0) & (ms[:, 1] > 0)) | ((ms[:, 0] == 0) & (ms[:, 1] == 0) & (ms[:, 2] > 0))
    ks = ms[half] @ rec
    ks = ks[(ks ** 2).sum(1) < kc * kc]
    nmax = [int(np.ceil(rc / h[c])) + 1 for c in range(3)]
    shifts = np.stack(np.meshgrid(*[np.arange(-n, n + 1) for n in nmax], indexing='ij'), -1).reshape(-1, 3)
    return al, shifts, ks, 2.0


def ewald_rows(lat, mode='accurate', device='cuda'):
    """Dipolar Ewald tensor rows (nbasis, 3, N, 3) for the basis sites of cell 0, in units of 1/A^3 (multiply by D0 SS)."""
    al, shifts, ks, kw = _ewald_params(lat, mode)
    dt = torch.float64
    tt = lambda x: torch.as_tensor(x, dtype=dt, device=device)
    R = tt(lat.R)
    rep = [lat.site_index(np.zeros(3, int), b) for b in range(lat.nbasis)]
    rb = R[rep]
    out = torch.zeros(lat.nbasis, lat.N, 3, 3, dtype=dt, device=device)
    I3 = torch.eye(3, dtype=dt, device=device)
    d = R[None, :, :] - rb[:, None, :]
    for s in tt(shifts.astype(float) @ lat.box):
        rv = d + s
        rr = rv.norm(dim=-1)
        m = rr > 1e-6
        rr_ = torch.where(m, rr, torch.ones_like(rr))
        x = al * rr_
        Bf = (torch.special.erfc(x) + 2 * x / sqrt(pi) * torch.exp(-x * x)) / rr_ ** 3
        Cf = (3 * torch.special.erfc(x) + 2 * x / sqrt(pi) * (3 + 2 * x * x) * torch.exp(-x * x)) / rr_ ** 5
        T = Bf[..., None, None] * I3 - Cf[..., None, None] * rv[..., :, None] * rv[..., None, :]
        out += torch.where(m[..., None, None], T, torch.zeros_like(T))
    ks_t = tt(ks)
    for c0 in range(0, len(ks), 4096):
        kc = ks_t[c0:c0 + 4096]
        k2 = (kc ** 2).sum(1)
        pref = kw * 4 * pi / lat.V * torch.exp(-k2 / (4 * al * al)) / k2
        phj = R @ kc.T
        phb = rb @ kc.T
        cj, sj, cb, sb = torch.cos(phj), torch.sin(phj), torch.cos(phb), torch.sin(phb)
        for a in range(3):
            for b in range(a, 3):
                w = pref * kc[:, a] * kc[:, b]
                blk = (cb * w) @ cj.T + (sb * w) @ sj.T
                out[:, :, a, b] += blk
                if b != a:
                    out[:, :, b, a] += blk
    for bi, i in enumerate(rep):
        out[bi, i] -= 4 * al ** 3 / (3 * sqrt(pi)) * I3
    info = dict(alpha=float(al), n_k=int(len(ks) * (2 if kw == 2.0 else 1)), n_shifts=int(len(shifts)), mode=mode)
    return out.permute(0, 2, 1, 3).cpu().numpy(), info


def shell_rows(lat, rmin, rmax, in_plane=None):
    """Bond-count rows (nbasis, N): number of periodic images of j at distance in (rmin, rmax) from basis site b."""
    rep = [lat.site_index(np.zeros(3, int), b) for b in range(lat.nbasis)]
    cnt = np.zeros((lat.nbasis, lat.N))
    h = lat.heights()
    nmax = [int(np.ceil(rmax / h[c])) + 1 for c in range(3)]
    for s in itertools.product(*[range(-n, n + 1) for n in nmax]):
        sv = np.array(s) @ lat.box
        dv = lat.R[None, :, :] + sv - lat.R[rep][:, None, :]
        d = np.linalg.norm(dv, axis=-1)
        m = (d > rmin) & (d < rmax)
        if in_plane is not None:
            m &= (np.abs(dv[..., 2]) < 1.0) if in_plane else (np.abs(dv[..., 2]) >= 1.0)
        cnt += m
    return cnt


def expand_rows(lat, rows, T=None):
    """Full (N, 3, N, 3) [or (N, N)] matrix from basis rows using translation invariance."""
    if T is None:
        T = lat.translation_table()
    full = np.empty((lat.N,) + rows.shape[1:], dtype=rows.dtype)
    for i in range(lat.N):
        r = rows[lat.basis_of[i]]
        full[i] = r[:, T[i], :] if r.ndim == 3 else r[T[i]]
    return full


class Model:
    def __init__(self, lat, spec, device='cuda'):
        self.lat, self.spec = lat, spec
        self.scaling = spec.get('scaling', 'SC')
        fc, fz = scale_factors(self.scaling)
        self.fc, self.fz = fc, fz
        T = lat.translation_table()
        cJ = shell_rows(lat, 0.1, spec.get('rJ', 3.95))
        cJp = shell_rows(lat, spec.get('rJp', (4.3, 4.6))[0], spec.get('rJp', (4.3, 4.6))[1])
        zJ, zJp = cJ.sum(1), cJp.sum(1)
        assert np.allclose(zJ, zJ[0]) and np.allclose(zJp, zJp[0]), (zJ, zJp)
        extra = []
        for sh in spec.get('shells', []):
            c = shell_rows(lat, sh['rmin'], sh['rmax'], sh.get('in_plane'))
            assert np.allclose(c.sum(1), c.sum(1)[0])
            extra.append((c, float(sh['ratio']), float(c.sum(1)[0])))
        if 'J_mK' in spec:
            J = spec['J_mK'] * 1e-3
            Jp = spec['Jp_mK'] * 1e-3
        else:
            r = spec['jp_over_j']
            denom = zJ[0] + zJp[0] * r + sum(z * rat for _, rat, z in extra)
            J = -3 * spec['theta_exch'] / (fc * denom)          # Theta_exch = -(fc/3) sum_j J_ij
            Jp = r * J
        self.J, self.Jp = J, Jp
        self.zJ, self.zJp = int(zJ[0]), int(zJp[0])
        ex_rows = (fc * (J * cJ + Jp * cJp + sum(J * rat * c for c, rat, _ in extra)))
        self.theta_exch = -(1 / 3) * ex_rows.sum(1)[0]          # K; ex_rows already carries the coupling factor
        W = np.zeros((lat.N, 3, lat.N, 3))
        exf = expand_rows(lat, ex_rows, T)
        for a in range(3):
            W[:, a, :, a] = exf
        self.ewald_info = None
        self.Wdip = None
        if spec.get('dipolar', True):
            rows, self.ewald_info = ewald_rows(lat, spec.get('ewald', 'accurate'), device)
            Wd = expand_rows(lat, rows, T) * (D0 * fc)
            Wd = 0.5 * (Wd + np.transpose(Wd, (2, 3, 0, 1)))
            self.Wdip = Wd
            W += Wd
        # optional single-ion term E_SI = sum_i n_i.D_i.n_i (K, already in classical units), per basis site
        if 'single_ion' in spec:
            Dsi = np.asarray(spec['single_ion'], float).reshape(-1, 3, 3)
            for i in range(lat.N):
                W[i, :, i, :] += 2 * Dsi[lat.basis_of[i] % len(Dsi)]
        self.W = W
        self.Bsat_cl = fc * (9 * J + 4 * max(Jp, 0.0)) / (G_FACTOR * MU_B * fz)
        # Jp/J pair lists for sublattice assignment
        rep = [lat.site_index(np.zeros(3, int), b) for b in range(lat.nbasis)]
        Jfull = expand_rows(lat, cJ, T)
        Jpfull = expand_rows(lat, cJp, T)
        J_pairs = list(zip(*np.nonzero(np.triu(Jfull))))
        Jp_pairs = list(zip(*np.nonzero(np.triu(Jpfull))))
        self.sub_layer, self.sub, self.sub_info = sublattices(lat, Jp_pairs, J_pairs)
        self.w2_per_spin = float((W ** 2).sum() - sum((W[i, :, i, :] ** 2).sum() for i in range(lat.N))) / lat.N

    def h_of_B(self, B):
        return G_FACTOR * MU_B * B * self.fz

    def info(self):
        return dict(N=self.lat.N, lattice=self.lat.kind, cells=self.lat.cells, J_mK=self.J * 1e3, Jp_mK=self.Jp * 1e3,
                    zJ=self.zJ, zJp=self.zJp, theta_exch=self.theta_exch, scaling=self.scaling,
                    Bsat_cl_T=self.Bsat_cl, ewald=self.ewald_info, sublattice=self.sub_info,
                    w2_per_spin=self.w2_per_spin, V_A3=self.lat.V)


# ----------------------------------------------------------------------------------------------- sampler
class Sweeper:
    HB, OR = 0, 1

    def __init__(self, W, Rn, block=96, onsite='mh', device='cuda'):
        self.dev = device
        N3 = W.shape[0] * 3 if W.ndim == 4 else W.shape[0]
        self.N = N3 // 3
        self.Rn = Rn
        Wm = W.reshape(N3, N3)
        self.Wt = torch.tensor(Wm, dtype=torch.float32, device=device)
        idx = torch.arange(self.N, device=device)
        self.A = self.Wt.view(self.N, 3, self.N, 3)[idx, :, idx, :].clone()      # on-site 3x3 blocks
        self.onsite = onsite
        self.n = torch.zeros(Rn, self.N, 3, device=device)
        self.H = torch.zeros(Rn, self.N, 3, device=device)
        self.h = torch.zeros(Rn, 3, device=device)
        self.beta = torch.ones(Rn, 1, device=device)
        self.blocks = [(s, min(s + block, self.N)) for s in range(0, self.N, block)]
        self.Dbuf = torch.zeros(Rn, 3 * block, device=device)
        self.graphs = {}
        self.acc_onsite = torch.zeros((), dtype=torch.float64, device=device)

    def refresh(self):
        self.n /= self.n.norm(dim=-1, keepdim=True)
        torch.matmul(self.n.view(self.Rn, -1), self.Wt, out=self.H.view(self.Rn, -1))
        self.H.neg_()
        self.H += self.h.view(self.Rn, 1, 3)

    def set_h(self, hnew):
        self.H += (hnew - self.h).view(self.Rn, 1, 3)
        self.h.copy_(hnew)

    def energy(self):
        """Total energy per replica (not per spin)."""
        hv = self.h.view(self.Rn, 1, 3)
        return -0.5 * (self.n * (self.H - hv)).sum((1, 2)) - (self.n * hv).sum((1, 2))

    def _block(self, s0, s1, mode):
        bb = s1 - s0
        Rn = self.Rn
        Wbb = self.Wt[3 * s0:3 * s1, 3 * s0:3 * s1]
        D = self.Dbuf[:, :3 * bb]
        D.zero_()
        U = torch.rand(bb, Rn, 2, device=self.dev)
        G = torch.randn(bb, Rn, 3, device=self.dev) if mode == self.HB else None
        for k in range(bb):
            i = s0 + k
            ni = self.n[:, i, :]
            F = self.H[:, i, :] - D @ Wbb[:, 3 * k:3 * k + 3]
            if self.onsite != 'none':
                F = F + ni @ self.A[i]
            f = F.norm(dim=-1, keepdim=True).clamp_min(1e-12)
            Fh = F / f
            if mode == self.HB:
                bf = (self.beta * f).clamp_min(1e-4)
                c = (1 + torch.log1p(-U[k, :, 0:1] * (1 - torch.exp(-2 * bf))) / bf).clamp(-1, 1)
                t = G[k]
                t = t - (t * Fh).sum(-1, keepdim=True) * Fh
                t = t / t.norm(dim=-1, keepdim=True).clamp_min(1e-12)
                new = c * Fh + torch.sqrt((1 - c * c).clamp_min(0)) * t
            else:
                new = 2 * (ni * Fh).sum(-1, keepdim=True) * Fh - ni
            if self.onsite == 'mh':
                Ai = self.A[i]
                dE = 0.5 * (((new @ Ai) * new).sum(-1, keepdim=True) - ((ni @ Ai) * ni).sum(-1, keepdim=True))
                acc = U[k, :, 1:2] < torch.exp(-self.beta * dE)
                new = torch.where(acc, new, ni)
            D[:, 3 * k:3 * k + 3].copy_(new - ni)
            self.n[:, i, :] = new
        self.H.view(Rn, -1).addmm_(D, self.Wt[3 * s0:3 * s1, :], alpha=-1)

    def _sweep_body(self, mode):
        for s0, s1 in self.blocks:
            self._block(s0, s1, mode)

    def capture(self):
        st = torch.cuda.Stream()
        st.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(st):
            for m in (self.HB, self.OR):
                self._sweep_body(m)
        torch.cuda.current_stream().wait_stream(st)
        torch.cuda.synchronize()
        pool = None
        for m in (self.HB, self.OR):
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, pool=pool):
                self._sweep_body(m)
            pool = g.pool()
            self.graphs[m] = g
        torch.cuda.synchronize()

    def sweep(self, mode):
        if mode in self.graphs:
            self.graphs[mode].replay()
        else:
            self._sweep_body(mode)


# ----------------------------------------------------------------------------------------------- replica layout
def _tlist(spec):
    if isinstance(spec, (int, float)):
        return [float(spec)]
    if isinstance(spec, dict):
        out = []
        for key, v in spec.items():
            if key == 'geom':
                out += list(np.geomspace(v[0], v[1], int(v[2])))
            elif key == 'lin':
                out += list(np.linspace(v[0], v[1], int(v[2])))
            elif key == 'dlnT':                         # [Tmin, Tmax, dlnT]
                n = int(np.ceil(np.log(v[1] / v[0]) / v[2])) + 1
                out += list(np.geomspace(v[0], v[1], n))
            elif key == 'list':
                out += list(v)
        return sorted(set(round(x, 10) for x in out))
    return [float(x) for x in spec]


def build_replicas(groups, model):
    """Returns per-replica arrays and ladder structures. One slot per replica (slot index = initial replica index)."""
    T, B, ax, kind, grp, copy, kidx = [], [], [], [], [], [], []
    pairs = []
    branches = []
    for gi, g in enumerate(groups):
        axis = AXES[g.get('axis', 'c')]
        bfac = model.Bsat_cl if 'b' in g else 1.0
        for cp in range(int(g.get('copies', 1))):
            if g['kind'] in ('tladder',):
                Ts = _tlist(g['T'])
                Bv = float(g['b'] if 'b' in g else g.get('B', 0.0)) * bfac
                start = len(T)
                for k, t in enumerate(Ts):
                    T.append(t); B.append(Bv); ax.append(axis); kind.append(0); grp.append(gi); copy.append(cp); kidx.append(k)
                if g.get('pt', True):
                    pairs += [(start + k, start + k + 1) for k in range(len(Ts) - 1)]
            elif g['kind'] == 'grid':
                Ts = _tlist(g['T'])
                Bs = _tlist(g['b'] if 'b' in g else g['B'])
                for t in Ts:
                    for k, bv in enumerate(Bs):
                        T.append(t); B.append(bv * bfac); ax.append(axis); kind.append(1); grp.append(gi); copy.append(cp); kidx.append(k)
            elif g['kind'] == 'branch':
                Bs = sorted(_tlist(g['b'] if 'b' in g else g['B']))
                if g.get('direction', 'up') == 'down':
                    Bs = Bs[::-1]
                start = len(T)
                for k, bv in enumerate(Bs):
                    T.append(float(g['T'])); B.append(bv * bfac); ax.append(axis); kind.append(2 if g.get('direction', 'up') == 'up' else 3)
                    grp.append(gi); copy.append(cp); kidx.append(k)
                branches.append(dict(start=start, B=[b * bfac for b in Bs], stage=int(g.get('stage_sweeps', 300)),
                                     settle=int(g.get('settle', int(g.get('stage_sweeps', 300)) // 2)), axis=axis))
            else:
                raise ValueError(g['kind'])
    meta = dict(T=np.array(T), B=np.array(B), axis=np.array(ax), kind=np.array(kind), group=np.array(grp),
                copy=np.array(copy), k=np.array(kidx))
    return meta, pairs, branches


# ----------------------------------------------------------------------------------------------- runner
class Run:
    def __init__(self, cfg, outdir, use_graph=True, device='cuda', log=print):
        self.cfg, self.outdir, self.dev, self.log = cfg, outdir, device, log
        os.makedirs(outdir, exist_ok=True)
        self.hash = hashlib.sha1(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:12]
        seed = int(cfg.get('seed', 7))
        torch.manual_seed(seed); np.random.seed(seed)
        t0 = time.time()
        self.lat = make_lattice(cfg.get('lattice', {}))
        self.model = Model(self.lat, cfg['model'], device)
        mi = self.model.info()
        self.log(f"[build] {mi['lattice']} lattice {mi['cells']}: N={mi['N']}, zJ={mi['zJ']}, zJ'={mi['zJp']}, "
                 f"J={mi['J_mK']:.1f} mK, J'={mi['Jp_mK']:.1f} mK, Theta_exch={mi['theta_exch']:.3f} K, "
                 f"B_sat,cl={mi['Bsat_cl_T']:.3f} T, ewald={mi['ewald']}, sublattices={mi['sublattice']} "
                 f"({time.time() - t0:.1f} s)")
        self.meta, pairs, self.branches = build_replicas(cfg['replicas'], self.model)
        self.Rn = len(self.meta['T'])
        sc = cfg.get('sampler', {})
        self.n_or = int(sc.get('n_or', 0))
        self.sw = Sweeper(self.model.W, self.Rn, int(sc.get('block', 96)), sc.get('onsite', 'mh'), device)
        self.use_graph = use_graph and sc.get('graph', True)
        sch = cfg['schedule']
        self.nA, self.nE, self.nM = int(sch.get('anneal', 1000)), int(sch.get('equil', 0)), int(sch['measure'])
        for br in self.branches:
            need = (len(br['B']) + 1) * br['stage']
            if self.nM < need:
                self.log(f"[schedule] measure extended {self.nM} -> {need} for a {len(br['B'])}-field branch")
                self.nM = need
        self.T_hot = float(sch.get('T_hot', 8.0))
        self.meas_every = int(sch.get('meas_every', 2))
        self.pt_every = int(sch.get('pt_every', 5))
        self.block_meas = int(sch.get('block_meas', 50))
        self.ckpt_every = int(sch.get('checkpoint_every', 500))
        self.refresh_every = int(sch.get('refresh_every', 200))
        # pairs split by parity of position within ladder
        self.pairs = [torch.tensor([p for p in pairs if self.meta['k'][p[0]] % 2 == par], dtype=torch.long,
                                   device=device).view(-1, 2) for par in (0, 1)]
        self.pair_ids = [np.array([q for q, p in enumerate(pairs) if self.meta['k'][p[0]] % 2 == par], dtype=int)
                         for par in (0, 1)]
        self.pt_att = np.zeros(len(pairs)); self.pt_acc = np.zeros(len(pairs))
        self.pair_index = {p: i for i, p in enumerate(pairs)}
        self.pair_list = pairs
        self.T_slot = torch.tensor(self.meta['T'], dtype=torch.float32, device=device)
        self.rep_of_slot = torch.arange(self.Rn, device=device)
        self.slot_of_rep = torch.arange(self.Rn, device=device)
        # observables helpers: coherent colouring (in phase along J') and per-layer colouring
        ang = 2 * pi * torch.tensor(self.model.sub, device=device).float() / 3
        self.cw, self.sw_ = torch.cos(ang), torch.sin(ang)
        lay = torch.tensor(self.lat.layer, device=device)
        L = self.lat.nlayers
        oh = torch.nn.functional.one_hot(lay, L).float()
        oh = oh / oh.sum(0, keepdim=True)
        ang0 = 2 * pi * torch.tensor(self.model.sub_layer, device=device).float() / 3
        self.lcw, self.lsw = torch.cos(ang0)[:, None] * oh, torch.sin(ang0)[:, None] * oh
        if not self.model.sub_info['stacking_consistent']:
            self.log(f"[warn] in-phase 3-sublattice stacking is frustrated by this box ({self.model.sub_info['Jp_bonds_off_sublattice']}"
                     f" of {self.model.sub_info['n_Jp']} J' bonds off-sublattice): use n_c = multiple of 3; O_z/O_xy coherent are"
                     f" ill-defined here, use the layer-incoherent Ozl/Oxyl")
        self.axis_t = torch.tensor(self.meta['axis'], device=device)
        self.state = dict(phase='anneal', step=0, nmeas=0, elapsed=0.0)
        self.acc = torch.zeros(self.Rn, len(OBS), dtype=torch.float64, device=device)
        self.cnt = torch.zeros(self.Rn, dtype=torch.float64, device=device)
        self.blocks_acc, self.blocks_cnt = [], []
        self.ckpt = os.path.join(outdir, 'checkpoint.pt')

    # -------------------------------------------------------------- fields and temperatures
    def h_target(self, msweep):
        """Per-replica field vectors for measurement-phase sweep msweep (branches follow their stage schedule)."""
        Bv = self.meta['B'].copy()
        for br in self.branches:
            K = len(br['B'])
            st = br['start']
            stage = msweep // br['stage'] if msweep >= 0 else 0
            for k in range(K):
                Bv[st + k] = br['B'][min(k, stage)]
        h = np.zeros((self.Rn, 3))
        h[np.arange(self.Rn), self.meta['axis']] = self.model.h_of_B(Bv)
        return torch.tensor(h, dtype=torch.float32, device=self.dev)

    def meas_mask(self, msweep):
        m = np.ones(self.Rn)
        for br in self.branches:
            for k in range(len(br['B'])):
                m[br['start'] + k] = 1.0 if msweep - k * br['stage'] >= br['settle'] else 0.0
        return torch.tensor(m, dtype=torch.float64, device=self.dev)

    def set_beta_from_slots(self, Teff_slot=None):
        T = self.T_slot if Teff_slot is None else Teff_slot
        self.sw.beta.copy_((1.0 / T[self.slot_of_rep]).view(-1, 1))

    # -------------------------------------------------------------- PT
    def pt_step(self, parity):
        P = self.pairs[parity]
        if P.numel() == 0:
            return
        E = self.sw.energy()
        ra, rb = self.rep_of_slot[P[:, 0]], self.rep_of_slot[P[:, 1]]
        ba, bb = 1.0 / self.T_slot[P[:, 0]], 1.0 / self.T_slot[P[:, 1]]
        lg = (ba - bb) * (E[ra] - E[rb])
        acc = torch.rand(len(P), device=self.dev) < torch.exp(lg.clamp(max=0.0))
        self.rep_of_slot[P[:, 0]] = torch.where(acc, rb, ra)
        self.rep_of_slot[P[:, 1]] = torch.where(acc, ra, rb)
        self.slot_of_rep[self.rep_of_slot] = torch.arange(self.Rn, device=self.dev)
        self.set_beta_from_slots()
        q = self.pair_ids[parity]
        self.pt_att[q] += 1
        self.pt_acc[q] += acc.cpu().numpy()

    # -------------------------------------------------------------- measurement
    def measure(self, mask):
        sw = self.sw
        N = sw.N
        n = sw.n
        e = sw.energy() / N
        m = n.mean(1)
        mpar = m.gather(1, self.axis_t.view(-1, 1)).view(-1)

        re = torch.einsum('rnc,n->rc', n, self.cw) / N
        im = torch.einsum('rnc,n->rc', n, self.sw_) / N
        oz = 1.5 * torch.sqrt(re[:, 2] ** 2 + im[:, 2] ** 2)
        oxy = sqrt(2) * torch.sqrt(re[:, 0] ** 2 + im[:, 0] ** 2 + re[:, 1] ** 2 + im[:, 1] ** 2)
        rl = torch.einsum('rnc,nl->rcl', n, self.lcw)
        il = torch.einsum('rnc,nl->rcl', n, self.lsw)
        ozl = 1.5 * torch.sqrt((rl[:, 2] ** 2 + il[:, 2] ** 2).mean(-1))
        oxyl = sqrt(2) * torch.sqrt((rl[:, 0] ** 2 + il[:, 0] ** 2 + rl[:, 1] ** 2 + il[:, 1] ** 2).mean(-1))
        cols = [e, e * e, m[:, 0], m[:, 1], m[:, 2], m[:, 0] ** 2, m[:, 1] ** 2, m[:, 2] ** 2, m.norm(dim=1), mpar,
                mpar ** 2, oz, oz ** 2, oz ** 4, oxy, oxy ** 2, oxy ** 4, ozl, ozl ** 2, ozl ** 4, oxyl, oxyl ** 2, oxyl ** 4]
        X = torch.stack(cols, 1).double() * mask.view(-1, 1)
        self.acc.index_add_(0, self.slot_of_rep, X)
        self.cnt.index_add_(0, self.slot_of_rep, mask)
        self.state['nmeas'] += 1
        if self.state['nmeas'] % self.block_meas == 0:
            self.blocks_acc.append(self.acc.cpu().numpy().copy()); self.blocks_cnt.append(self.cnt.cpu().numpy().copy())
            self.acc.zero_(); self.cnt.zero_()

    # -------------------------------------------------------------- checkpoint
    def save_ckpt(self):
        d = dict(hash=self.hash, state=self.state, n=self.sw.n.cpu(), rep_of_slot=self.rep_of_slot.cpu(),
                 acc=self.acc.cpu(), cnt=self.cnt.cpu(), blocks_acc=self.blocks_acc, blocks_cnt=self.blocks_cnt,
                 pt_att=self.pt_att, pt_acc=self.pt_acc)
        tmp = self.ckpt + '.tmp'
        torch.save(d, tmp)
        os.replace(tmp, self.ckpt)

    def load_ckpt(self):
        if not os.path.exists(self.ckpt):
            return False
        d = torch.load(self.ckpt, weights_only=False)
        if d['hash'] != self.hash:
            self.log(f"[ckpt] config hash differs ({d['hash']} vs {self.hash}); starting fresh")
            return False
        self.state = d['state']
        self.sw.n.copy_(d['n'].to(self.dev))
        self.rep_of_slot.copy_(d['rep_of_slot'].to(self.dev))
        self.slot_of_rep[self.rep_of_slot] = torch.arange(self.Rn, device=self.dev)
        self.acc.copy_(d['acc'].to(self.dev)); self.cnt.copy_(d['cnt'].to(self.dev))
        self.blocks_acc, self.blocks_cnt = d['blocks_acc'], d['blocks_cnt']
        self.pt_att, self.pt_acc = d['pt_att'], d['pt_acc']
        # fresh random stream after a restart
        torch.manual_seed(int(self.cfg.get('seed', 7)) * 1000003 + self.state['step'] + 17 * self.state['nmeas'])
        self.log(f"[ckpt] resumed at phase={self.state['phase']} step={self.state['step']} nmeas={self.state['nmeas']}")
        return True

    # -------------------------------------------------------------- main loop
    def execute(self, max_minutes=None):
        resumed = self.load_ckpt()
        if not resumed:
            self.sw.n.copy_(torch.randn(self.Rn, self.sw.N, 3, device=self.dev))
        self.sw.h.zero_()
        ph = self.state['phase']
        self.sw.h.copy_(self.h_target(self.state['step'] if ph == 'measure' else -1))
        self.sw.refresh()
        self.set_beta_from_slots()
        if self.use_graph:
            t0 = time.time()
            self.sw.capture()
            self.sw.refresh()
            self.log(f"[graph] captured HB/OR sweeps in {time.time() - t0:.1f} s")
        t_start = time.time()
        t_last = t_start
        el0 = self.state['elapsed']
        Tsl = self.T_slot
        while True:
            ph, s = self.state['phase'], self.state['step']
            if ph == 'anneal':
                if s >= self.nA:
                    self.state.update(phase='equil', step=0); self.set_beta_from_slots(); continue
                frac = 1 - s / max(self.nA, 1)
                Teff = torch.maximum(Tsl, Tsl * (self.T_hot / Tsl) ** frac)
                self.set_beta_from_slots(Teff)
            elif ph == 'equil':
                if s >= self.nE:
                    self.state.update(phase='measure', step=0)
                    self.sw.set_h(self.h_target(0)); continue
            elif ph == 'measure':
                if s >= self.nM:
                    break
                if self.branches and s % min(b['stage'] for b in self.branches) == 0:
                    self.sw.set_h(self.h_target(s))
            self.sw.sweep(Sweeper.HB)
            for _ in range(self.n_or):
                self.sw.sweep(Sweeper.OR)
            self.state['step'] = s = s + 1
            if s % self.refresh_every == 0:
                self.sw.refresh()
            if ph != 'anneal' and self.pair_list and s % self.pt_every == 0:
                self.pt_step((s // self.pt_every) % 2)
            if ph == 'measure' and s % self.meas_every == 0:
                self.measure(self.meas_mask(s))
            if s % self.ckpt_every == 0:
                self.state['elapsed'] = el0 + time.time() - t_start
                self.save_ckpt()
                now = time.time()
                rate = (now - t_last) / self.ckpt_every
                t_last = now
                ptm = (self.pt_acc / np.maximum(self.pt_att, 1)) if len(self.pt_att) else np.array([np.nan])
                self.log(f"[{ph}] step {s} ({rate:.3f} s/sweep incl. {self.n_or} OR), elapsed {self.state['elapsed'] / 60:.1f} min,"
                         f" PT acc min/median {np.nanmin(ptm) if len(ptm) else float('nan'):.2f}/"
                         f"{np.nanmedian(ptm) if len(ptm) else float('nan'):.2f}")
                if max_minutes and (time.time() - t_start) / 60 > max_minutes:
                    self.log('[stop] max-minutes reached; checkpoint saved, rerun the same command to continue')
                    return False
        if self.cnt.sum() > 0:
            self.blocks_acc.append(self.acc.cpu().numpy().copy()); self.blocks_cnt.append(self.cnt.cpu().numpy().copy())
        self.state['elapsed'] = el0 + time.time() - t_start
        self.write()
        return True

    def write(self):
        mi = self.model.info()
        np.savez(os.path.join(self.outdir, 'results.npz'),
                 blocks_acc=np.array(self.blocks_acc), blocks_cnt=np.array(self.blocks_cnt), obs=np.array(OBS),
                 T=self.meta['T'], B=self.meta['B'], axis=self.meta['axis'], kind=self.meta['kind'],
                 group=self.meta['group'], copy=self.meta['copy'], k=self.meta['k'],
                 pt_pairs=np.array(self.pair_list).reshape(-1, 2), pt_att=self.pt_att, pt_acc=self.pt_acc,
                 N=self.lat.N, J=self.model.J, Jp=self.model.Jp, Bsat_cl=self.model.Bsat_cl,
                 w2_per_spin=self.model.w2_per_spin, scaling=self.model.scaling)
        with open(os.path.join(self.outdir, 'summary.json'), 'w') as f:
            json.dump(dict(config=self.cfg, model=mi, hash=self.hash, Rn=self.Rn, sweeps=dict(anneal=self.nA, equil=self.nE,
                      measure=self.nM, n_or=self.n_or), elapsed_min=self.state['elapsed'] / 60, nmeas=self.state['nmeas'],
                      graph=self.use_graph), f, indent=1, default=str)
        if os.path.exists(self.ckpt):
            os.replace(self.ckpt, self.ckpt + '.done')
        self.log(f"[done] {self.Rn} replicas, {self.state['nmeas']} measurements, {self.state['elapsed'] / 60:.1f} min -> {self.outdir}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    r = sub.add_parser('run')
    r.add_argument('config')
    r.add_argument('--out')
    r.add_argument('--no-graph', action='store_true')
    r.add_argument('--max-minutes', type=float)
    a = ap.parse_args()
    cfg = json.load(open(a.config))
    out = a.out or os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'runs', cfg.get('tag', 'run'))
    out = os.path.abspath(out)
    os.makedirs(out, exist_ok=True)
    logf = open(os.path.join(out, 'log.txt'), 'a')

    def log(msg):
        line = time.strftime('%Y-%m-%d %H:%M:%S ') + msg
        print(line, flush=True)
        logf.write(line + '\n'); logf.flush()
    log(f"[start] {a.config} -> {out}")
    Run(cfg, out, use_graph=not a.no_graph, log=log).execute(a.max_minutes)


if __name__ == '__main__':
    main()
