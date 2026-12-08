"""Shared style, constants and loaders for the manuscript figures."""
import os, sys, json, glob
from math import sqrt, pi
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = os.environ.get('GDBO3_ROOT', os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ROOT + '/mc')
import analysis as A  # noqa: E402

FIG = ROOT + '/manuscript/figures'
DIG = ROOT + '/data/digitised'
plt.rcParams.update({'font.size': 9, 'legend.fontsize': 8.5, 'xtick.labelsize': 8.5, 'ytick.labelsize': 8.5, 'font.family': 'DejaVu Sans', 'axes.linewidth': 0.7,
                     'xtick.major.width': 0.7, 'ytick.major.width': 0.7, 'legend.frameon': False,
                     'axes.spines.top': False, 'axes.spines.right': False, 'savefig.dpi': 300})
INK, INK2 = '#1f2328', '#6b7280'
# categorical order (validated default palette, light mode): blue, orange, green-teal, red, purple
C1, C2, C3, C4, C5 = '#2a6fb0', '#d9822b', '#2f9e8f', '#b8323c', '#7a5bb5'
DATA = '#3a3f47'          # experimental points: dark neutral, open markers

S_SPIN = 3.5
SC = sqrt(S_SPIN * (S_SPIN + 1))
F_S = S_SPIN / SC          # S-scaling of internal fields
M_MOL = 157.25 + 10.81 + 3 * 15.999      # g/mol GdBO3
KB_PER_SPIN_TO_JKGK = 8.314462618 / (M_MOL * 1e-3)      # 1 kB per Gd -> J kg^-1 K^-1
MU0MS = A.MU0_MSAT_T
CVOL = 2.910


def dig(name):
    df = pd.read_csv(os.path.join(DIG, name), comment='#')
    x = df.iloc[:, 0].values
    ycols = [c for c in df.columns if c.endswith('_mean')]
    y = df[ycols[0]].values if ycols else df.iloc[:, 1].values
    ok = np.isfinite(x) & np.isfinite(y)
    return x[ok], y[ok]


def ladder(r, g, f):
    """Mean over copies of a per-slot (value, err) quantity on group g; returns T, mean, err."""
    idx = np.where(r.group == g)[0]
    val, err = f
    Ts = np.unique(np.round(r.T[idx], 8))
    mv, me = [], []
    for t in Ts:
        j = idx[np.isclose(r.T[idx], t)]
        mv.append(np.nanmean(val[j])); me.append(np.sqrt(np.nansum(err[j] ** 2)) / len(j))
    return Ts, np.array(mv), np.array(me)


def grid_curve(r, g, T, f):
    idx = np.where((r.group == g) & np.isclose(r.T, T))[0]
    val, err = f
    Bs = np.unique(np.round(r.B[idx], 8))
    mv, me = [], []
    for b in Bs:
        j = idx[np.isclose(r.B[idx], b)]
        mv.append(np.nanmean(val[j])); me.append(np.sqrt(np.nansum(err[j] ** 2)) / len(j))
    return Bs, np.array(mv), np.array(me)


def panel_label(ax, s, x=-0.16, y=1.02):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=10.5, fontweight='bold', va='bottom', ha='left', color=INK)


def save(fig, name):
    fig.savefig(os.path.join(FIG, name + '.pdf'), bbox_inches='tight')
    fig.savefig(os.path.join(FIG, name + '.png'), dpi=200, bbox_inches='tight')
    plt.close(fig)
