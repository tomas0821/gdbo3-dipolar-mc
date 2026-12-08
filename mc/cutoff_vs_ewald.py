"""SI table: truncated (spherical-cutoff) dipolar sums vs exact Ewald on the real C2/c lattice (4x4x3, commensurate).
For uniform states along a, b, c* the cutoff sum converges to the Lorentz-cavity value e_ewald + (2 pi/3)|M|^2 (tin-foil
reference); for the ordered states (uud along c*, 120-degree in plane) it converges to e_ewald.  Reported per spin, in
K for the classical S_C mapping (x S(S+1) (g muB)^2 mu0/4pi).  Quantities: the paramagnetic (q = 0) anisotropy
e(c*) - e(a) of the uniform states, and the ordered-state anisotropy e(uud_z) - e(120_xy)."""
import sys, os, json
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import engine as E
import validate_static as V
V.dev = 'cpu'
from math import pi

SS = 3.5 * 4.5
lat = E.make_lattice({'kind': 'real', 'cells': [4, 4, 3]})
m = E.Model(lat, dict(theta_exch=-4.9, jp_over_j=-0.15, ewald='accurate'), 'cpu')
Wd = m.Wdip.reshape(3 * lat.N, 3 * lat.N) / (E.D0 * SS)
fac = E.D0 * SS
Rlist = [4.0, 4.7, 6.0, 8.0, 10.0, 15.0, 20.0, 30.0, 45.0, 60.0]
rows = V.direct_rows(lat, Rlist)
T = lat.translation_table()
full = [E.expand_rows(lat, np.ascontiguousarray(rows[:, q].transpose(0, 2, 1, 3)), T).reshape(3 * lat.N, 3 * lat.N)
        for q in range(len(Rlist))]
st = V.states(lat, m.sub)
res = {}
for nm in ('uniform_x', 'uniform_y', 'uniform_z', 'uud_z', '120_xy'):
    n = st[nm]; v = n.reshape(-1)
    e_ew = fac * v @ Wd @ v / (2 * lat.N)
    corr = fac * (2 * pi / 3) * (n.sum(0) ** 2).sum() / (lat.N * lat.V)
    ed = [float(fac * v @ F @ v / (2 * lat.N)) for F in full]
    res[nm] = dict(ewald=float(e_ew), ewald_lorentz=float(e_ew + corr), cut=ed)
out = dict(R=Rlist, states=res)
pa = [res['uniform_z']['cut'][k] - res['uniform_x']['cut'][k] for k in range(len(Rlist))]
po = [res['uud_z']['cut'][k] - res['120_xy']['cut'][k] for k in range(len(Rlist))]
out['para_aniso_cut'] = pa; out['para_aniso_ewald'] = res['uniform_z']['ewald_lorentz'] - res['uniform_x']['ewald_lorentz']
out['order_aniso_cut'] = po; out['order_aniso_ewald'] = res['uud_z']['ewald'] - res['120_xy']['ewald']
print(f"{'R (A)':>6s} {'e_z - e_x (uniform)':>20s} {'e_uud - e_120':>14s}")
for k, R in enumerate(Rlist):
    print(f"{R:6.1f} {pa[k]:20.4f} {po[k]:14.4f}")
print(f"{'Ewald':>6s} {out['para_aniso_ewald']:20.4f} {out['order_aniso_ewald']:14.4f}")
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'runs', 'cutoff_vs_ewald.json'), 'w'), indent=1)
