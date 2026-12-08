"""Fig. 1: the Gd lattice of C2/c GdBO3 (Lin et al. SI Table S2, 100 K).
(a) one triangular layer seen along c*, with the six in-plane J bonds;
(b) three layers seen obliquely, with the eclipsed interlayer J' bonds (optionally the borate between the layers).

Axes as in the Monte Carlo engine (mc/engine.py): x || a, y || b, z || c*.
Rendered with OVITO's Tachyon renderer (OVITO 3.17.0, pip package `ovito`); matplotlib adds the labels. Headless
rendering may need LD_LIBRARY_PATH pointing to a libOpenGL.so.0. Run from manuscript/:
  python scripts/fig1_structure.py figures/fig1_structure [--draft] [--borate]
writes OUT_STEM.pdf and OUT_STEM.png.
"""
import argparse
import itertools
import tempfile
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from PIL import Image
from ovito.data import DataCollection
from ovito.pipeline import Pipeline, StaticSource
from ovito.vis import Viewport, TachyonRenderer

ap = argparse.ArgumentParser()
ap.add_argument('out')
ap.add_argument('--draft', action='store_true')
ap.add_argument('--borate', action='store_true', help='draw the B and O atoms between the layers in (b)')
args = ap.parse_args()

# ---- structure: Lin et al. SI Tables S1 and S2 (100 K) ----
P = dict(a=11.4684, b=6.6318, c=9.6703, beta=112.842)
SITES = {'Gd1': (0.25, 0.25, 0.0), 'Gd2': (0.08527, 0.25548, 0.49939),
         'B1': (0.1195, 0.0358, 0.2473), 'B2': (0.0, 0.6768, 0.25),
         'O1': (0.1246, 0.0894, 0.1057), 'O2': (0.2194, 0.0906, 0.3885), 'O3': (0.0472, 0.5705, 0.3901),
         'O4': (0.3934, 0.3104, 0.2514), 'O5': (0.0, 0.1312, 0.25)}
be = np.radians(P['beta'])
A = np.array([[P['a'], 0, 0], [0, P['b'], 0], [P['c'] * np.cos(be), 0, P['c'] * np.sin(be)]])
DZ = P['c'] * np.sin(be) / 2                                # Gd layer spacing along c* (4.456 A)


def orbit(q):
    """C2/c (unique axis b) general positions plus C centring, as in mc/engine.py."""
    x, y, z = q
    out = []
    for t in [(0, 0, 0), (0.5, 0.5, 0)]:
        for v in [(x, y, z), (-x, y, 0.5 - z), (-x, -y, -z), (x, -y, 0.5 + z)]:
            f = np.mod(np.array(v) + t, 1.0)
            if not any(np.allclose(f, g, atol=1e-4) for g in out):
                out.append(f)
    return out


def supercell(n=4):
    pos, kind = [], []
    for name, q in SITES.items():
        for f in orbit(q):
            for t in itertools.product(range(-n, n + 1), repeat=3):
                pos.append((f + np.array(t)) @ A)
                kind.append(name)
    return np.array(pos), np.array(kind)


POS, KIND = supercell()
GD = np.char.startswith(KIND, 'Gd')
counts = {k: int((KIND == k).sum()) // 9 ** 3 for k in SITES}
assert counts['Gd1'] == 4 and counts['Gd2'] == 8, counts            # 4c + 8f per conventional cell

INK, INK2 = '#1f2328', '#6b7280'
C_GD1, C_GD2, C_J, C_JP = '#2a6fb0', '#d9822b', '#9aa4b1', '#b8323c'   # as in the other figures of the paper
C_B, C_O = '#7f9f6a', '#d9d4cc'
R_GD, R_B, R_O = 0.62, 0.22, 0.30                                       # A (display radii)
W_J, W_JP, W_BO = 0.16, 0.30, 0.09                                       # A (bond widths)
DPI = 150 if args.draft else 400
TMP = Path(tempfile.mkdtemp(prefix='ovito_gdbo3_'))
plt.rcParams.update({'font.size': 8.5, 'font.family': 'DejaVu Sans', 'text.color': INK, 'pdf.fonttype': 42})


def pairs_within(idx, lo, hi):
    """Index pairs (into POS) among idx with lo < |r_i - r_j| < hi."""
    R = POS[idx]
    d = np.linalg.norm(R[:, None] - R[None], axis=-1)
    i, j = np.where(np.triu((d > lo) & (d < hi), 1))
    return [(idx[a], idx[b]) for a, b in zip(i, j)]


def render(idx, bond_sets, cam_dir, cam_up, center, half_w, half_h, px_h, name):
    """idx: atoms (indices into POS); bond_sets: list of (pairs, colour, width). Each bond set is its own pipeline,
    because one bonds container has one width."""
    loc = {g: k for k, g in enumerate(idx)}
    col = {'Gd1': C_GD1, 'Gd2': C_GD2}
    pipes = []
    for s, (pairs, bcol, bw) in enumerate([(None, None, None)] + list(bond_sets)):
        data = DataCollection()
        data.create_cell(np.c_[np.eye(3) * 200, center - 100], pbc=(False, False, False)).vis.enabled = False
        p = data.create_particles(count=len(idx))
        p.create_property('Position', data=POS[idx])
        if s == 0:
            p.create_property('Color', data=[to_rgb(col.get(k, C_B if k.startswith('B') else C_O)) for k in KIND[idx]])
            p.create_property('Radius', data=[R_GD if k.startswith('Gd') else (R_B if k.startswith('B') else R_O)
                                              for k in KIND[idx]])
        else:
            p.create_property('Radius', data=np.full(len(idx), 1e-3))
            b = p.create_bonds(count=len(pairs))
            b.create_property('Topology', data=[(loc[i], loc[j]) for i, j in pairs])
            b.create_property('Color', data=[to_rgb(bcol)] * len(pairs))
            b.vis.width = bw
        pipe = Pipeline(source=StaticSource(data=data))
        pipe.add_to_scene()
        pipes.append(pipe)
    d = np.asarray(cam_dir, float) / np.linalg.norm(cam_dir)
    vp = Viewport(type=Viewport.Type.Ortho, camera_dir=tuple(d), camera_pos=tuple(center - 80 * d), fov=half_h)
    vp.camera_up = tuple(cam_up)
    size = (int(round(px_h * half_w / half_h)), int(px_h))
    if args.draft:
        rend = TachyonRenderer(ambient_occlusion=False, antialiasing_samples=4, shadows=False)
    else:
        rend = TachyonRenderer(ambient_occlusion=True, ambient_occlusion_brightness=0.85, ambient_occlusion_samples=16,
                               antialiasing_samples=9, shadows=False, direct_light_intensity=0.85)
    f = TMP / f'{name}.png'
    vp.render_image(size=size, filename=str(f), background=(1, 1, 1), alpha=True, renderer=rend)
    for pipe in pipes:
        pipe.remove_from_scene()
    im = Image.open(f).convert('RGBA')                             # flatten onto white: smaller PDF, same look
    bg = Image.new('RGBA', im.size, (255, 255, 255, 255))
    return np.asarray(Image.alpha_composite(bg, im).convert('RGB'))


def screen_basis(cam_dir, cam_up):
    d = np.asarray(cam_dir, float) / np.linalg.norm(cam_dir)
    right = np.cross(d, cam_up); right /= np.linalg.norm(right)
    return right, np.cross(right, d)


def triad(ax, o, vecs, right, upv, L=2.2):
    for v, lab in vecs:
        v = np.asarray(v, float) / np.linalg.norm(v)
        t = L * np.array([v @ right, v @ upv])
        ax.annotate('', xy=o + t, xytext=o, arrowprops=dict(arrowstyle='-|>', color=INK2, lw=0.8, mutation_scale=7))
        n = t / max(np.linalg.norm(t), 1e-9)
        ax.text(*(o + t + 0.55 * n), lab, fontsize=8, color=INK2, ha='center', va='center')


# ---- (a) one layer, along c* ----
lay = np.where(GD & (np.abs(POS[:, 2]) < 0.5))[0]
g1 = lay[KIND[lay] == 'Gd1']
c_a = POS[g1[np.argmin(np.linalg.norm(POS[g1] - np.array([0.75 * P['a'], 0.25 * P['b'], 0]), axis=1))]].copy()
AT = P['a'] / 3                                                       # triangular-lattice constant, a/3 = 3.82 A
HWa, HHa = 5.5 * AT / 2, 2.5 * P['b'] / 2                             # window edges halfway between sites and rows
sel_a = lay[(np.abs(POS[lay, 0] - c_a[0]) < HWa + 5) & (np.abs(POS[lay, 1] - c_a[1]) < HHa + 5)]
J_a = pairs_within(sel_a, 0.1, 3.95)
dJ = sorted(float(np.linalg.norm(POS[i] - POS[j])) for i, j in J_a)
print(f'J bond lengths (A): {dJ[0]:.3f} - {dJ[-1]:.3f}')

# ---- (b) three layers: a seven-site hexagon in the middle layer and its J' partners above and below ----
mid = np.where(GD & (np.abs(POS[:, 2] - DZ) < 0.5))[0]
m1 = mid[KIND[mid] == 'Gd1']
centre = m1[np.argmin(np.linalg.norm(POS[m1] - np.array([0.5 * P['a'], 0.25 * P['b'], DZ]), axis=1))]
hexa = mid[np.linalg.norm(POS[mid] - POS[centre], axis=1) < 4.0]
assert len(hexa) == 7, len(hexa)
alls = np.where(GD & (np.abs(POS[:, 2] - DZ) < DZ + 0.5))[0]
partners = []
for i in hexa:
    d = np.linalg.norm(POS[alls] - POS[i], axis=1)
    partners += list(alls[(d > 4.3) & (d < 4.6)])
sel_b = np.unique(np.r_[hexa, partners])
assert len(sel_b) == 21, len(sel_b)
J_b = pairs_within(sel_b, 0.1, 3.95)
Jp_b = pairs_within(sel_b, 4.3, 4.6)
dJp = sorted(float(np.linalg.norm(POS[i] - POS[j])) for i, j in Jp_b)
tilt = [np.degrees(np.arccos(abs(POS[j, 2] - POS[i, 2]) / np.linalg.norm(POS[j] - POS[i]))) for i, j in Jp_b]
print(f"J' bond lengths (A): {dJp[0]:.3f} - {dJp[-1]:.3f}; tilt from c*: {min(tilt):.1f}-{max(tilt):.1f} deg;",
      len(J_b), 'J and', len(Jp_b), "J' bonds")
BO = []
if args.borate:
    # borate between the drawn layers, inside the prism footprint (distance to the column axis)
    axis_xy = POS[centre, :2]
    bmask = (~GD) & (np.abs(POS[:, 2] - DZ) < DZ - 0.3) & (np.linalg.norm(POS[:, :2] - axis_xy, axis=1) < 5.0)
    bor = np.where(bmask)[0]
    Bi = bor[np.char.startswith(KIND[bor], 'B')]
    Oall = np.where(np.char.startswith(KIND, 'O'))[0]
    for i in Bi:                                                      # complete each B coordination polyhedron
        d = np.linalg.norm(POS[Oall] - POS[i], axis=1)
        BO += [(i, j) for j in Oall[d < 1.7]]
    sel_b = np.unique(np.r_[sel_b, Bi, [j for _, j in BO]])
    print('borate: B', len(Bi), 'O', len({j for _, j in BO}), 'B-O bonds', len(BO))

phi, el = np.radians(22), np.radians(30)
dir_b = np.array([np.sin(phi) * np.cos(el), np.cos(phi) * np.cos(el), -np.sin(el)])     # looking roughly along +b
up_b = np.array([0, 0, 1.0])
rb, ub = screen_basis(dir_b, up_b)
q = POS[sel_b] - POS[centre]
sx, sy = q @ rb, q @ ub
PAD = 1.0
HWb, HHb = 0.5 * (sx.max() - sx.min()) + PAD, 0.5 * (sy.max() - sy.min()) + PAD
c_b = POS[centre] + 0.5 * (sx.max() + sx.min()) * rb + 0.5 * (sy.max() + sy.min()) * ub  # centre the image
TRI = 4.4                                                             # A of extra width on the left for the axes triad

# ---- layout ----
FIG_W, GAPW, MARG = 6.2, 0.30, 0.05
TOP, BOT = 0.26, 0.36
H_IMG = (FIG_W - 2 * MARG - GAPW) / (HWa / HHa + (HWb + TRI / 2) / HHb)
wa, wb = H_IMG * HWa / HHa, H_IMG * (HWb + TRI / 2) / HHb
FIG_H = H_IMG + TOP + BOT
fig = plt.figure(figsize=(FIG_W, FIG_H))
x0 = MARG

img_a = render(sel_a, [(J_a, C_J, W_J)], (0, 0, -1), (0, 1, 0), c_a, HWa, HHa, H_IMG * DPI, 'a')
ax = fig.add_axes([x0 / FIG_W, BOT / FIG_H, wa / FIG_W, H_IMG / FIG_H])
ax.imshow(img_a, extent=[-HWa, HWa, -HHa, HHa], interpolation='antialiased')
ax.set_xlim(-HWa, HWa); ax.set_ylim(-HHa, HHa); ax.axis('off')
ax.set_title('(a) one layer, along c*', loc='left', fontsize=9, pad=4)
bx = dict(fc='white', ec='none', pad=0.15, alpha=0.9)
o = np.array([-HWa + 0.5, -HHa + 0.5])
for v, lab in (((1, 0), 'a'), ((0, 1), 'b')):
    t = 2.0 * np.array(v, float)
    ax.annotate('', xy=o + t, xytext=o, arrowprops=dict(arrowstyle='-|>', color=INK, lw=0.9, mutation_scale=7))
    ax.text(*(o + t + 0.6 * np.array(v)), lab, fontsize=8, color=INK, ha='center', va='center', bbox=bx)

img_b = render(sel_b, [(J_b, C_J, W_J), (Jp_b, C_JP, W_JP)] + ([(BO, C_B, W_BO)] if BO else []),
               dir_b, up_b, c_b, HWb, HHb, H_IMG * DPI, 'b')
ax = fig.add_axes([(x0 + wa + GAPW) / FIG_W, BOT / FIG_H, wb / FIG_W, H_IMG / FIG_H])
ax.imshow(img_b, extent=[-HWb, HWb, -HHb, HHb], interpolation='antialiased')
ax.set_xlim(-HWb - TRI, HWb); ax.set_ylim(-HHb, HHb); ax.axis('off')
ax.set_title('(b) three layers, eclipsed stacking', loc='left', fontsize=9, pad=4)
triad(ax, np.array([-HWb - TRI + 1.2, -HHb + 1.3]), [((1, 0, 0), 'a'), ((0, 1, 0), 'b'), ((0, 0, 1), 'c*')],
      rb, ub, L=2.0)

# legend distances as quoted in Methods; check they match the structure
assert abs(dJ[0] - 3.78) < 0.006 and abs(dJ[-1] - 3.92) < 0.006 and abs(dJp[0] - 4.45) < 0.006 and abs(dJp[-1] - 4.46) < 0.006
hl = [plt.Line2D([], [], marker='o', ls='', ms=6.5, mfc=C_GD1, mec='none', label='Gd1 (4c)'),
      plt.Line2D([], [], marker='o', ls='', ms=6.5, mfc=C_GD2, mec='none', label='Gd2 (8f)'),
      plt.Line2D([], [], color=C_J, lw=1.6, label='J  3.78–3.92 Å'),
      plt.Line2D([], [], color=C_JP, lw=2.6, label='J′  4.45–4.46 Å')]
if BO:
    hl += [plt.Line2D([], [], marker='o', ls='', ms=4, mfc=C_B, mec='none', label='B'),
           plt.Line2D([], [], marker='o', ls='', ms=4.5, mfc=C_O, mec='#b9b2a7', mew=0.4, label='O')]
fig.legend(handles=hl, loc='lower center', ncol=len(hl), frameon=False, fontsize=8.5, handletextpad=0.3,
           columnspacing=1.2, bbox_to_anchor=(0.5, 0.0))
fig.savefig(args.out + '.pdf', dpi=DPI)
fig.savefig(args.out + '.png', dpi=200 if not args.draft else 150)
print('wrote', args.out + '.pdf/.png')
