"""Demagnetising-factor bounds for the magnetisation crystal from Lin et al. SI Fig. S1 (photo, no scale bar), compared
with the Curie-Weiss route.  Run from the project root:  ~/.venvs/umlip/bin/python mc/shape_from_S1.py
Writes figures/lin_S1_shape.png (photo crops adapted from Lin 2026 SI Fig. S1, CC BY 4.0).

Method
- S1 right panel ("B out-of-plane"): the crystal seen edge-on on the quartz rod, field along the rod. The yellow block
  (crystal + glue) is thresholded on yellowness (R+G)/2 - B; its extent along the rod is an UPPER bound on the thickness
  t (glue on both faces, any tilt), its extent across the rod is the projected width W of the hexagonal face.
- Equivalent-disk diameter of a regular hexagon: d = 1.05 F (F = flat-to-flat); the edge-on projection W lies between
  F and 1.155 F, so d in [0.91 W, 1.05 W].
- Magnetometric N of a cylinder along its axis from the surface-charge energy (Fourier form, validated: cube -> 1/3,
  long-cylinder asymptote 4/(3 pi gamma), thin limit -> 1).
- CW route: Theta_app = Theta_int - N C_vol, C_vol = mu0 n (g muB)^2 S(S+1) / 3 kB = 2.91 K for GdBO3; in-plane
  isotropy (regular hexagon, S1 left) closes the sum rule N_perp + 2 N_par = 1.
"""
import os
import numpy as np
from PIL import Image
from scipy.special import j1
from scipy.integrate import quad
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

PDF = 'refs/Lin2026_Innovation_SI_CC-BY.pdf'
TMP = '/tmp/lin_S1'


def s1_image():
    os.makedirs(TMP, exist_ok=True)
    os.system(f'pdfimages -f 2 -l 2 -png {PDF} {TMP}/si > /dev/null 2>&1')
    return np.asarray(Image.open(f'{TMP}/si-000.png').convert('RGB')).astype(float)


def measure(im, box=(800, 190, 900, 310), thr=45.0, frac=0.25):
    x0, y0, x1, y1 = box
    c = im[y0:y1, x0:x1]
    yel = (c[..., 0] + c[..., 1]) / 2 - c[..., 2]
    m = yel > thr
    xs = np.where(m.mean(0) > frac)[0]; ys = np.where(m.mean(1) > frac)[0]
    return dict(x=(x0 + xs.min(), x0 + xs.max()), y=(y0 + ys.min(), y0 + ys.max()),
                t=xs.max() - xs.min() + 1, W=ys.max() - ys.min() + 1)


def N_cyl(tau, R=1.0):
    """Magnetometric demagnetising factor along the axis of a cylinder with L/D = tau."""
    L = 2 * R * tau
    f = lambda k: j1(k * R) ** 2 * np.exp(-k * L) / k ** 2
    edges = np.linspace(0, 60.0 / L, 400)
    IL = 4 * np.pi ** 2 * R ** 2 * sum(quad(f, a, b, limit=200)[0] for a, b in zip(edges[:-1], edges[1:]))
    I0 = 16 * np.pi * R ** 3 / 3
    return (I0 - IL) / (2 * np.pi ** 2 * R ** 2 * L)


def tau_of_N(N):
    ts = np.linspace(0.05, 1.5, 300); Ns = np.array([N_cyl(t) for t in ts[::10]])
    return np.interp(-N, -Ns, ts[::10])


if __name__ == '__main__':
    im = s1_image()
    out = []
    for thr in (30, 45, 60):
        r = measure(im, thr=thr); out.append((thr, r))
        print(f'threshold {thr}: apparent t = {r["t"]} px (along B), W = {r["W"]} px (across)')
    r = measure(im)
    t, W = r['t'], r['W']
    lo, hi = t / (1.05 * W), t / (0.91 * W)
    print(f'apparent t/d = {lo:.2f}-{hi:.2f}  ->  N_perp >= {N_cyl(hi):.2f} (cylinder; upper bound on t/d gives lower bound on N)')
    mu0, muB, kB = 4e-7 * np.pi, 9.274e-24, 1.380649e-23
    a, b, c, beta = 11.4684, 6.6318, 9.6703, np.radians(112.842)
    n = 12 / (a * b * c * np.sin(beta) * 1e-30)
    Cvol = mu0 * n * (2 * muB) ** 2 * 15.75 / (3 * kB)
    print(f'C_vol = {Cvol:.3f} K')
    rows = []
    for lab, dint in [('20-40 K fit', 0.84), ('exact high-T', 0.91), ('10-40 K fit', 1.10)]:
        d = (2.2 - dint) / Cvol; Np = (1 + 2 * d) / 3
        rows.append((lab, dint, Np, (1 - Np) / 2, tau_of_N(Np)))
        print(f'CW route ({lab}, intrinsic split {dint:.2f} K): N_perp = {Np:.3f}, N_par = {(1 - Np) / 2:.3f}, '
              f'cylinder t/d = {tau_of_N(Np):.2f}')
    # figure: the two S1 panels cropped, with the measured box
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.9), gridspec_kw=dict(width_ratios=[1, 1]))
    ax[0].imshow(im[195:365, 165:345].astype(np.uint8)); ax[0].set_title('S1 left: face (B in-plane)', fontsize=9.5, loc='left')
    crop = im[200:320, 790:910].astype(np.uint8)
    ax[1].imshow(crop)
    (xa, xb), (ya, yb) = r['x'], r['y']
    ax[1].add_patch(plt.Rectangle((xa - 790 - .5, ya - 200 - .5), xb - xa + 1, yb - ya + 1, fill=False, ec='#257de0', lw=1.6))
    ax[1].set_title(f'S1 right: edge-on (B out-of-plane), t/W = {t}/{W} px', fontsize=9.5, loc='left')
    for a_ in ax:
        a_.set_xticks([]); a_.set_yticks([])
    fig.text(0.99, 0.01, 'Crops adapted from Lin et al. 2026, SI Fig. S1, CC BY 4.0', ha='right', fontsize=8, color='#666666')
    fig.tight_layout(); fig.savefig('figures/lin_S1_shape.png', dpi=200, bbox_inches='tight')
