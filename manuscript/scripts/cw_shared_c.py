"""Curie-Weiss fits of the digitised Lin Fig. 3A inverse susceptibilities, (chi - chi0)^-1 vs T, for B_perp and B_par.

Two analyses of the same curves:
  separate C : each direction has its own Curie constant (Lin et al.'s analysis; mu_eff 8.0 and 8.2 muB);
  shared C   : one Curie constant for both directions (as in the model and the joint chi(T) fit, which carry
               one common scale factor; an L = 0 ion has an isotropic Curie constant).
Both digitisation passes (A, B) and their mean are fitted; the spread between passes is the digitisation error.
Writes manuscript/cw_shared_c.json.
"""
import json
import numpy as np
from common import ROOT, DIG
import pandas as pd

WINDOWS = [(10, 40), (10, 50), (20, 40), (20, 50), (30, 50)]


def load(d, col):
    df = pd.read_csv(f'{DIG}/Fig3A_invchi_{d}.csv', comment='#')
    T = df.iloc[:, 0].values
    y = df[[c for c in df.columns if c.endswith(col)][0]].values
    ok = np.isfinite(T) & np.isfinite(y)
    return T[ok], y[ok]


def fit(col, lo, hi):
    Tp, yp = load('Bperp', col); Tq, yq = load('Bpar', col)
    sp = (Tp >= lo) & (Tp <= hi); sq = (Tq >= lo) & (Tq <= hi)
    out = {}
    # separate C: 1/chi = (T - Theta)/C  ->  y = a T + b, C = 1/a, Theta = -b/a
    (ap, bp), (aq, bq) = np.polyfit(Tp[sp], yp[sp], 1), np.polyfit(Tq[sq], yq[sq], 1)
    out['sep'] = dict(C_perp=1 / ap, C_par=1 / aq, Th_perp=-bp / ap, Th_par=-bq / aq, split=-bp / ap + bq / aq)
    # shared C: common slope a, separate intercepts
    X = np.zeros((sp.sum() + sq.sum(), 3)); Y = np.concatenate([yp[sp], yq[sq]])
    X[:, 0] = np.concatenate([Tp[sp], Tq[sq]]); X[:sp.sum(), 1] = 1; X[sp.sum():, 2] = 1
    a, b1, b2 = np.linalg.lstsq(X, Y, rcond=None)[0]
    res = Y - X @ np.array([a, b1, b2])
    out['shared'] = dict(C=1 / a, Th_perp=-b1 / a, Th_par=-b2 / a, split=-b1 / a + b2 / a,
                         rms_pct=100 * np.sqrt(np.mean((res / Y) ** 2)))
    out['n_points'] = [int(sp.sum()), int(sq.sum())]
    return out


R = {}
for lo, hi in WINDOWS:
    R[f'{lo}-{hi}K'] = {p: fit(p, lo, hi) for p in ('passA', 'passB', 'mean')}
json.dump(R, open(ROOT + '/manuscript/cw_shared_c.json', 'w'), indent=1)
print(f"{'window':8s} {'pass':6s} {'C_perp':>7s} {'C_par':>7s} {'Th_perp':>8s} {'Th_par':>7s} {'split sep':>9s} | "
      f"{'C sh':>6s} {'split sh':>8s} {'rms%':>5s}  n")
for w, d in R.items():
    for p, o in d.items():
        s, h = o['sep'], o['shared']
        print(f"{w:8s} {p:6s} {s['C_perp']:7.3f} {s['C_par']:7.3f} {s['Th_perp']:8.2f} {s['Th_par']:7.2f} {s['split']:9.2f} | "
              f"{h['C']:6.3f} {h['split']:8.2f} {h['rms_pct']:5.2f}  {o['n_points']}")


# ---- the model, analysed both ways: applied-field chi at N_perp = 0.51 (N_par = (1 - N_perp)/2), c* vs mean(a, b) ----
import sys
sys.path.insert(0, ROOT + '/mc')
import analysis as A
import stage2_score as S2

NP = 0.5104   # production fit, used for every conversion in the paper
RUNS = {'grid 576': ROOT + '/runs/stage2_multi/pts/s2_jpm0.10_thm4.7',
        'production 576': ROOT + '/runs/prod576/pts/main_jpm0.10_thm4.7',
        '1296': ROOT + '/runs/fss1296/pts/main_jpm0.10_thm4.7'}


def model_fit(cm, lo, hi):
    Tc, xc, ec = cm['c']; Ta, xa, ea = cm['a']; Tb, xb, eb = cm['b']
    yp = 1 / A.chi_applied(xc, NP); yq = 1 / A.chi_applied(0.5 * (xa + xb), (1 - NP) / 2)
    wp = A.chi_applied(xc, NP) / (ec + 1e-12)                    # 1/sigma of 1/chi ~ chi/err (relative error)
    wq = A.chi_applied(0.5 * (xa + xb), (1 - NP) / 2) / (0.5 * np.hypot(ea, eb) + 1e-12)
    sp = (Tc >= lo) & (Tc <= hi); sq = (Ta >= lo) & (Ta <= hi)
    (ap, bp) = np.polyfit(Tc[sp], yp[sp], 1, w=wp[sp]); (aq, bq) = np.polyfit(Ta[sq], yq[sq], 1, w=wq[sq])
    X = np.zeros((sp.sum() + sq.sum(), 3)); Y = np.concatenate([yp[sp], yq[sq]]); W = np.concatenate([wp[sp], wq[sq]])
    X[:, 0] = np.concatenate([Tc[sp], Ta[sq]]); X[:sp.sum(), 1] = 1; X[sp.sum():, 2] = 1
    a, b1, b2 = np.linalg.lstsq(X * W[:, None], Y * W, rcond=None)[0]
    return dict(sep=dict(C_perp=1 / ap, C_par=1 / aq, split=-bp / ap + bq / aq),
                shared=dict(C=1 / a, split=-b1 / a + b2 / a), n_points=[int(sp.sum()), int(sq.sum())])


M = {}
for name, path in RUNS.items():
    cm = S2.chi_model(A.load(path))
    M[name] = {f'{lo}-{hi}K': model_fit(cm, lo, hi) for lo, hi in WINDOWS}
R['model_at_Nperp_0.5104'] = M
R['model_exact_highT_split_at_Nperp_0.5104'] = -0.91 - (1.5 * NP - 0.5) * 2.910
json.dump(R, open(ROOT + '/manuscript/cw_shared_c.json', 'w'), indent=1)
print('\nmodel, applied chi at N_perp = 0.5104; exact high-T split', R['model_exact_highT_split_at_Nperp_0.5104'])
for name, d in M.items():
    for w, o in d.items():
        print(f"{name:15s} {w:8s} sep: C_perp/C_par = {o['sep']['C_perp']/o['sep']['C_par']:.4f} split {o['sep']['split']:6.2f} | "
              f"shared split {o['shared']['split']:6.2f}  n {o['n_points']}")
