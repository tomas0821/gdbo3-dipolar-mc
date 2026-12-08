"""Analysis helpers for mc/engine.py results (CPU, numpy).

load(run_dir)            -> Res with per-slot means and jackknife errors over measurement blocks
Res.C(), Res.chi(axis), Res.binder(op), Res.m(), Res.e()
chi_emu_per_mol(x)       intrinsic (tin-foil) susceptibility from N<dm^2>/T, emu/mol Gd (S_C mapping: moment g muB S_C n)
chi_applied(chi_mol, N)  demagnetisation: chi_app = chi_int / (1 + N chi_int^SI,vol)
B_applied(B_int, m, N)   B_app = B_int + N mu0 M  (mu0 M_sat = 1.444 T for 7 muB/Gd; 'SC' moment scaling x S_C/S)
entropy_ladder(...)      S(T) per spin from E/T^2 integrated down from the top of a ladder (60 K), Langevin + high-T anchor
Usage: python mc/analysis.py <run_dir>     (prints a summary table)
"""
import json, os, sys
from math import pi, sqrt
import numpy as np

S_SPIN, G, MU_B = 3.5, 2.0, 0.67171
SS = S_SPIN * (S_SPIN + 1)
N_GD_PER_A3 = 12 / 677.81                 # Lin SI cell, Z(Gd) = 12
MU0_MSAT_T = 1.2566370614e-6 * N_GD_PER_A3 * 1e30 * 7 * 9.2740100783e-24   # = 1.444 T for 7 muB/Gd
CURIE_EMU = 0.125049 * G ** 2 * SS        # emu K / mol Gd (= 7.878)
V_MOL_CM3 = 677.81e-24 * 6.02214076e23 / 12   # cm^3 per mol Gd


class Res:
    def __init__(self, d, meta):
        self.d = d
        self.meta = meta
        self.obs = list(d['obs'])
        A, Cn = d['blocks_acc'], d['blocks_cnt']           # (nb, R, nobs), (nb, R)
        self.A, self.Cn = A, Cn
        self.N = int(d['N'])
        self.T, self.B, self.axis, self.kind, self.group = d['T'], d['B'], d['axis'], d['kind'], d['group']
        self.copy, self.k = d['copy'], d['k']

    def _jk(self, f):
        """Jackknife over blocks of a function of the per-slot mean-observable dict."""
        A, Cn = self.A, self.Cn
        tot_a, tot_c = A.sum(0), Cn.sum(0)

        def mean_of(a, c):
            c = np.where(c > 0, c, np.nan)
            return {o: a[:, j] / c for j, o in enumerate(self.obs)}
        full = f(mean_of(tot_a, tot_c))
        nb = A.shape[0]
        if nb < 2:
            return full, np.full_like(full, np.nan)
        reps = np.array([f(mean_of(tot_a - A[b], tot_c - Cn[b])) for b in range(nb)])
        err = np.sqrt((nb - 1) / nb * np.nansum((reps - np.nanmean(reps, 0)) ** 2, 0))
        return full, err

    def mean(self, o):
        return self._jk(lambda m: m[o])

    def e(self):
        return self.mean('e')

    def C(self):
        N, T = self.N, self.T
        return self._jk(lambda m: N * (m['e2'] - m['e'] ** 2) / T ** 2)

    def chi(self, axis):
        """N <dm_a^2>/T (per unit moment^2, 1/K); zero-field replicas only make sense."""
        a = 'xyz'['abc'.index(axis)] if axis in 'abc' else axis
        N, T = self.N, self.T
        return self._jk(lambda m: N * (m['m' + a + '2'] - m['m' + a] ** 2) / T)

    def binder(self, op='Oz'):
        return self._jk(lambda m: 1 - m[op + '4'] / (3 * m[op + '2'] ** 2))

    def m(self):
        return self.mean('mpar')

    def select(self, **kw):
        s = np.ones(len(self.T), bool)
        for k_, v in kw.items():
            s &= (getattr(self, k_) == v)
        return np.where(s)[0]


def load(run_dir):
    d = dict(np.load(os.path.join(run_dir, 'results.npz'), allow_pickle=True))
    meta = json.load(open(os.path.join(run_dir, 'summary.json')))
    return Res(d, meta)


# ----------------------------------------------------------------------------------- conversions
def chi_emu_per_mol(x, scaling='SC'):
    """x = N<dm^2>/T (1/K) -> emu/mol Gd. With S_C scaling the classical Curie constant equals the quantum one."""
    s2 = SS if scaling == 'SC' else S_SPIN ** 2
    return 3 * 0.125049 * G ** 2 * s2 * x


def chi_applied(chi_mol, Nfac):
    chi_si = 4 * pi * chi_mol / V_MOL_CM3            # dimensionless SI volume susceptibility
    return chi_mol / (1 + Nfac * chi_si)


def B_applied(B_int, m, Nfac, moment='S'):
    """m = <n . B-hat> per spin (fraction of classical saturation). moment='S' uses 7 muB/Gd, 'SC' uses g muB S_C."""
    fac = 1.0 if moment == 'S' else sqrt(SS) / S_SPIN
    return np.asarray(B_int) + Nfac * MU0_MSAT_T * fac * np.asarray(m)


def s_langevin(x):
    x = np.maximum(np.asarray(x, float), 1e-8)
    return np.log(4 * pi * np.sinh(x) / x) - (x / np.tanh(x) - 1)


def e_langevin(h, T):
    """Mean energy per free unit spin in field h (K): -h L(h/T)."""
    T = np.asarray(T, float)
    if h == 0:
        return np.zeros_like(T)
    x = np.maximum(h / T, 1e-8)
    return -h * (1 / np.tanh(x) - 1 / x)


def entropy_ladder(T, e, h=0.0, w2_per_spin=0.0, theta=0.0):
    """Entropy per spin (kB) along a temperature ladder at fixed field, from <e>(T) per spin (K, incl. Zeeman).
    The free-spin (Langevin) part is exact; only the interaction part de = e - e_L is integrated:
    S(T) = s_L(h/T) + ds(Ttop) - de(Ttop)/Ttop + de(T)/T - int_T^Ttop de/T'^2 dT'   (trapezoid in ln T).
    Anchor ds(Ttop): leading high-T correlation term -beta^2 sum_{j!=i} ||W_ij||_F^2 / 36 (exact W incl. dipoles;
    w2_per_spin from the engine) plus the leading field-interaction term h^2/6 [1/T^2 - 1/(T - theta)^2], with theta
    the Curie-Weiss temperature of the coupling matrix along the field.
    (2026-12-08: the Langevin subtraction removes the trapezoid bias of the coarse 2-60 K ladder steps in high field,
    and the theta term the in-field anchor error; referee R1, round 1.)"""
    T = np.asarray(T, float); e = np.asarray(e, float)
    o = np.argsort(T); T, e = T[o], e[o]
    Ttop = T[-1]
    de = e - e_langevin(h, T)
    ds_top = -w2_per_spin / (36 * Ttop ** 2) + (h * h / 6.0) * (1 / Ttop ** 2 - 1 / (Ttop - theta) ** 2)
    lnT = np.log(T)
    g = de / T                                        # de/T^2 dT = (de/T) dlnT
    cum = np.concatenate([[0], np.cumsum(0.5 * (g[1:] + g[:-1]) * np.diff(lnT))])
    integral_to_top = cum[-1] - cum                   # int_T^Ttop
    S = s_langevin(h / T) + ds_top - de[-1] / Ttop + de / T - integral_to_top
    return T, S


# ----------------------------------------------------------------------------------- summary
def summary(run_dir):
    r = load(run_dir)
    print(f"run {run_dir}: N={r.N}, J={float(r.d['J'])*1e3:.1f} mK, J'={float(r.d['Jp'])*1e3:.1f} mK, "
          f"Bsat_cl={float(r.d['Bsat_cl']):.3f} T, blocks={r.A.shape[0]}, elapsed {r.meta['elapsed_min']:.1f} min")
    C, Ce = r.C(); m, me = r.m(); Uz, Uze = r.binder('Oz'); Uxy, Uxye = r.binder('Oxy')
    Oz, _ = r.mean('Oz'); Oxy, _ = r.mean('Oxy')
    for g in np.unique(r.group):
        idx = np.where(r.group == g)[0]
        kinds = {0: 'tladder', 1: 'grid', 2: 'branch-up', 3: 'branch-down'}
        print(f"-- group {g} ({kinds[int(r.kind[idx[0]])]}, axis {'abc'[int(r.axis[idx[0]])]}*)")
        for i in idx:
            print(f"   T={r.T[i]:7.3f} B={r.B[i]:6.3f} copy={r.copy[i]} C={C[i]:6.3f}+-{Ce[i]:.3f} "
                  f"m={m[i]:.4f}+-{me[i]:.4f} Oz={Oz[i]:.3f} Oxy={Oxy[i]:.3f} Uz={Uz[i]:.3f} Uxy={Uxy[i]:.3f}")
    if len(r.d['pt_att']):
        acc = r.d['pt_acc'] / np.maximum(r.d['pt_att'], 1)
        print(f"PT acceptance: min {acc.min():.2f}, median {np.median(acc):.2f}, n_pairs {len(acc)}")


if __name__ == '__main__':
    summary(sys.argv[1])
