"""Fig. 1: Gd sublattice of C2/c GdBO3 (Lin SI, 100 K): (a) one triangular layer seen along c*, J bonds;
(b) side view along b showing AA stacking and J' bonds; (c) the measured platelet (SI Fig. S1 crops, CC BY 4.0)."""
import sys, os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
ROOT = os.environ.get('GDBO3_ROOT', os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ROOT + '/mc')
import engine as E
plt.rcParams.update({'font.size': 8.5, 'font.family': 'DejaVu Sans'})
INK, INK2 = '#1f2328', '#6b7280'
C_GD1, C_GD2, C_J, C_JP = '#2a6fb0', '#d9822b', '#9aa4b1', '#b8323c'

lat = E.lattice_real((3, 3, 3))
R = lat.R
z = R[:, 2]
layer = lat.layer
fig = plt.figure(figsize=(7.1, 2.75))
gs = fig.add_gridspec(1, 3, width_ratios=[1.15, 1.0, 0.95], wspace=0.42)
# (a) one layer
ax = fig.add_subplot(gs[0])
L0 = layer == 2
P = R[L0]
b0 = lat.basis_of[L0]
for i in range(len(P)):
    for j in range(i + 1, len(P)):
        d = np.linalg.norm(P[i] - P[j])
        if d < 3.95:
            ax.plot([P[i, 0], P[j, 0]], [P[i, 1], P[j, 1]], color=C_J, lw=0.8, zorder=1)
gd1 = np.isin(b0, np.arange(4))
ax.scatter(P[gd1, 0], P[gd1, 1], s=22, c=C_GD1, edgecolors='white', linewidths=0.5, zorder=3, label='Gd1 (4c)')
ax.scatter(P[~gd1, 0], P[~gd1, 1], s=22, c=C_GD2, edgecolors='white', linewidths=0.5, zorder=3, label='Gd2 (8f)')
ax.set_aspect('equal'); ax.set_xlim(P[:, 0].min() + 6, P[:, 0].min() + 30); ax.set_ylim(P[:, 1].min() + 1, P[:, 1].min() + 17)
ax.set_xlabel('x ∥ a (Å)'); ax.set_ylabel('y ∥ b (Å)')
ax.legend(loc='upper center', fontsize=7, frameon=False, handletextpad=0.1, ncol=2, bbox_to_anchor=(0.5, -0.40),
          columnspacing=0.8)
ax.text(0.5, 1.0, 'J: 3.78–3.92 Å', transform=ax.transAxes, ha='center', va='bottom', fontsize=7.5, color=INK2,
        bbox=dict(fc='white', ec='none', pad=1))
ax.set_title('(a) one layer, along c*', loc='left', fontsize=9, pad=12)
# (b) side view: project onto (x, z) for a slab |y - y0| < 1 A
ax = fig.add_subplot(gs[1])
y0 = np.median(R[:, 1])
sl = np.abs(R[:, 1] - R[np.argmin(np.abs(R[:, 1] - y0)), 1]) < 0.6
Q = R[sl]; bq = lat.basis_of[sl]
for i in range(len(Q)):
    for j in range(i + 1, len(Q)):
        d = np.linalg.norm(Q[i] - Q[j])
        if 4.3 < d < 4.6:
            ax.plot([Q[i, 0], Q[j, 0]], [Q[i, 2], Q[j, 2]], color=C_JP, lw=1.4, zorder=1)
        elif d < 3.95:
            ax.plot([Q[i, 0], Q[j, 0]], [Q[i, 2], Q[j, 2]], color=C_J, lw=0.8, zorder=1)
g1 = np.isin(bq, np.arange(4))
ax.scatter(Q[g1, 0], Q[g1, 2], s=22, c=C_GD1, edgecolors='white', linewidths=0.5, zorder=3)
ax.scatter(Q[~g1, 0], Q[~g1, 2], s=22, c=C_GD2, edgecolors='white', linewidths=0.5, zorder=3)
ax.set_aspect('equal'); ax.set_xlim(-1.5, 14.5); ax.set_ylim(2.5, 19.5)
ax.set_xlabel('x ∥ a (Å)'); ax.set_ylabel('z ∥ c* (Å)')
ax.text(0.5, 1.0, "J′: 4.45 Å (eclipsed)", transform=ax.transAxes, ha='center', va='bottom', fontsize=7.5, color=C_JP)
ax.set_title('(b) stacking, slab ⊥ b', loc='left', fontsize=9, pad=12)
# (c) platelet photo crops
ax = fig.add_subplot(gs[2])
import tempfile
_tmp = os.path.join(tempfile.mkdtemp(), 's1')
os.system(f'pdfimages -f 2 -l 2 -png {ROOT}/refs/Lin2026_Innovation_SI_CC-BY.pdf {_tmp} >/dev/null 2>&1')
im = np.asarray(Image.open(_tmp + '-000.png').convert('RGB'))
face = im[195:365, 165:345]; edge = im[215:320, 805:885]
H = face.shape[0]
edge_r = np.asarray(Image.fromarray(edge).resize((int(edge.shape[1] * H / edge.shape[0]), H)))
gap = np.full((H, 8, 3), 255, np.uint8)
ax.imshow(np.concatenate([face, gap, edge_r], 1)); ax.set_xticks([]); ax.set_yticks([])
ax.set_title('(c) measured crystal', loc='left', fontsize=9)
ax.text(0.30, -0.04, 'face (B∥)', transform=ax.transAxes, ha='center', va='top', fontsize=7.5, color=INK2)
ax.text(0.82, -0.04, 'edge-on (B⊥)', transform=ax.transAxes, ha='center', va='top', fontsize=7.5, color=INK2)
ax.text(0.0, -0.2, 'adapted from Lin et al. (2026),\nSI Fig. S1, CC BY 4.0', transform=ax.transAxes, va='top', fontsize=6.3, color=INK2)
fig.savefig(ROOT + '/manuscript/figures/fig1_structure.pdf', bbox_inches='tight')
fig.savefig(ROOT + '/manuscript/figures/fig1_structure.png', dpi=200, bbox_inches='tight')
