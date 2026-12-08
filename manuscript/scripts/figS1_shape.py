"""Supplementary Fig. S1: how the photographs of the susceptibility crystal (Lin et al. SI Fig. S1, not reproduced)
bound the demagnetising factor. (a) the face, a near-regular hexagon: equal in-plane factors and the equivalent-disk
diameter; (b) the edge-on view: crystal plus glue, so the measured thickness is an upper bound; (c) N_perp of a
cylinder against thickness/diameter (mc/shape_from_S1.py), with the photo bound and the fitted range.
Run: python manuscript/scripts/figS1_shape.py"""
import sys
from common import *                                   # noqa: F401,F403  style, ROOT, FIG, colours
from matplotlib.patches import Polygon, Circle, Rectangle, FancyArrowPatch
sys.path.insert(0, ROOT + '/mc')
from shape_from_S1 import N_cyl, tau_of_N              # noqa: E402

# measured on the edge-on photograph by mc/shape_from_S1.py (pixels: thickness x width, crystal plus glue)
PIX = {30: (57, 61), 45: (36, 57), 60: (30, 45)}
WF = (0.91, 1.05)                                      # equivalent-disk diameter / projected width of a regular hexagon
tau_hi = PIX[45][0] / (WF[0] * PIX[45][1])             # 0.69: apparent thickness/diameter, upper end (threshold 45)
tau_loose = PIX[30][0] / (WF[0] * PIX[30][1])          # loosest threshold
NLO, NHI = 0.51, 0.63                                  # joint and chi_perp-only fits (as Fig. 2c)
NP = json.load(open(ROOT + '/manuscript/numbers.json'))['prod_fit']['N_perp']     # production fit, 0.510
C_XT, C_GLUE, C_FILL = '#e9c46a', '#cfd5dc', '#f3f4f6'

fig = plt.figure(figsize=(6.4, 2.5))
gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.15, 1.2], wspace=0.42)

# ---- (a) face-on: regular hexagon, in-plane isotropy ----
ax = fig.add_subplot(gs[0]); ax.set_aspect('equal'); ax.axis('off'); ax.set_anchor('N')
F = 2.0                                                # flat-to-flat
Rc = F / np.sqrt(3)                                    # centre-to-corner
ang = np.radians(np.arange(6) * 60 + 30)
hexv = np.c_[Rc * np.cos(ang), Rc * np.sin(ang)]       # flats top and bottom... corners left/right after rotation
hexv = hexv[:, ::-1]                                   # corners up/down, flats left/right
ax.add_patch(Polygon(hexv, closed=True, fc=C_XT, ec='#b08a2e', lw=1.0, zorder=1))
ax.add_patch(Circle((0, 0), 1.05 * F / 2, fill=False, ec=INK2, lw=0.8, ls=(0, (3, 2)), zorder=2))
ax.annotate('', xy=(F / 2, -1.45), xytext=(-F / 2, -1.45), arrowprops=dict(arrowstyle='<->', color=INK, lw=0.8))
ax.text(0, -1.62, 'F (flat to flat)', ha='center', va='top', fontsize=8, color=INK)
ax.annotate('', xy=(1.55, Rc), xytext=(1.55, -Rc), arrowprops=dict(arrowstyle='<->', color=INK, lw=0.8))
ax.text(1.65, 0, '1.15F', ha='left', va='center', fontsize=8, color=INK)
ax.text(-1.62, 1.25, '⊙ c*', ha='left', va='center', fontsize=8.5, color=INK)
ax.text(0.86, 0.98, 'disk\n1.05F', ha='left', va='bottom', fontsize=7.5, color=INK2, linespacing=1.0)
for v in ((1, 0), (0.5, 0.866)):
    ax.add_patch(FancyArrowPatch((-0.55 * v[0], -0.55 * v[1]), (0.55 * v[0], 0.55 * v[1]),
                                 arrowstyle='-|>', mutation_scale=8, color=C1, lw=1.1, zorder=3))
ax.text(0.6, -0.1, 'B∥', color=C1, fontsize=8.5, ha='left', va='center')
ax.set_xlim(-1.7, 2.35); ax.set_ylim(-1.95, 1.55)
ax.set_title('(a) face', loc='left', fontsize=9)

# ---- (b) edge-on: crystal plus glue ----
ax = fig.add_subplot(gs[1]); ax.set_aspect('equal'); ax.axis('off'); ax.set_anchor('N')
W, t, g = 2.0, 0.62, 0.30                              # schematic: width, crystal thickness, glue on each face
ax.add_patch(Rectangle((-W / 2 - 0.08, t / 2), W + 0.16, g, fc=C_GLUE, ec='none', zorder=1))
ax.add_patch(Rectangle((-W / 2 - 0.08, -t / 2 - g), W + 0.16, g, fc=C_GLUE, ec='none', zorder=1))
ax.add_patch(Rectangle((-W / 2, -t / 2), W, t, fc=C_XT, ec='#b08a2e', lw=1.0, zorder=2))
ax.add_patch(Rectangle((-W / 2 - 0.08, -t / 2 - g), W + 0.16, t + 2 * g, fill=False, ec=C4, lw=0.9, ls=(0, (3, 2)),
                       zorder=3))
ax.text(0, 0, 'crystal, t', ha='center', va='center', fontsize=8, color=INK)
ax.text(0, t / 2 + g / 2, 'glue', ha='center', va='center', fontsize=7.5, color=INK2)
ax.text(0, -t / 2 - g / 2, 'glue', ha='center', va='center', fontsize=7.5, color=INK2)
ax.annotate('', xy=(-W / 2 - 0.25, t / 2 + g), xytext=(-W / 2 - 0.25, -t / 2 - g),
            arrowprops=dict(arrowstyle='<->', color=C4, lw=0.8))
ax.text(-W / 2 - 0.35, 0, 'measured\nt$_{app}$ ≥ t', ha='right', va='center', fontsize=7.5, color=C4, linespacing=1.0)
ax.annotate('', xy=(W / 2 + 0.08, -t / 2 - g - 0.25), xytext=(-W / 2 - 0.08, -t / 2 - g - 0.25),
            arrowprops=dict(arrowstyle='<->', color=INK, lw=0.8))
ax.text(0, -t / 2 - g - 0.38, 'W (projected width)', ha='center', va='top', fontsize=8, color=INK)
ax.add_patch(FancyArrowPatch((W / 2 + 0.4, -0.55), (W / 2 + 0.4, 0.55), arrowstyle='-|>', mutation_scale=8,
                             color=C1, lw=1.1))
ax.text(W / 2 + 0.4, 0.62, 'B⊥', color=C1, fontsize=8.5, ha='center', va='bottom')
ax.text(0, -t / 2 - g - 0.78, f't$_{{app}}$ × W: {PIX[45][0]} × {PIX[45][1]} px', ha='center', va='top', fontsize=7.5, color=INK2)
ax.set_xlim(-2.15, 1.65); ax.set_ylim(-1.55, 1.45)
ax.set_title('(b) edge-on', loc='left', fontsize=9)

# ---- (c) N_perp of a cylinder against thickness/diameter ----
ax = fig.add_subplot(gs[2])
tau = np.linspace(0.12, 1.1, 60)
Nc = np.array([N_cyl(x) for x in tau])
ax.axvspan(tau_hi, 1.1, color='#d0d4da', alpha=0.6, lw=0)
ax.text(0.5 * (tau_hi + 1.1), 0.69, 'excluded\nby photo', ha='center', va='center', fontsize=8, color=INK2)
ax.axhspan(NLO, NHI, color=C4, alpha=0.18, lw=0)
ax.axhline(NP, color=C4, lw=1.0)
ax.text(0.57, 0.57, 'fitted N⊥', ha='center', va='center', fontsize=8, color=C4)
ax.plot(tau, Nc, color=INK, lw=1.4)
ax.axvline(tau_hi, color=INK2, lw=0.8, ls=(0, (3, 2)))
ax.plot([tau_hi], [N_cyl(tau_hi)], 'o', ms=4.5, mfc='white', mec=INK, mew=1.0, zorder=4)
ax.annotate(f'photo: t/d ≤ {tau_hi:.2f}\n⇒ N⊥ ≥ {N_cyl(tau_hi):.2f}', xy=(tau_hi, N_cyl(tau_hi)),
            xytext=(0.34, 0.27), ha='center', va='center', fontsize=8, color=INK,
            arrowprops=dict(arrowstyle='-', color=INK2, lw=0.6))
ax.set_xlim(0.0, 1.1); ax.set_ylim(0.2, 0.78)
ax.set_xlabel('thickness / diameter, t/d'); ax.set_ylabel('N⊥ (cylinder)')
ax.set_title('(c) bound on N⊥', loc='left', fontsize=9)
print(f'tau_hi {tau_hi:.3f} -> N {N_cyl(tau_hi):.3f}; loosest tau {tau_loose:.3f} -> N {N_cyl(tau_loose):.3f}; '
      f'fitted N {NLO}-{NHI} -> t/d {tau_of_N(NHI):.2f}-{tau_of_N(NLO):.2f}; N_perp {NP:.4f} -> t/d {tau_of_N(NP):.2f}')
fig.savefig(FIG + '/figS_shape.pdf', bbox_inches='tight')
fig.savefig(FIG + '/figS_shape.png', dpi=200, bbox_inches='tight')
print('wrote', FIG + '/figS_shape.pdf')
