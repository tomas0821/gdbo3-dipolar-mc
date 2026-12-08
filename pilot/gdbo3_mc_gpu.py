"""Pilot part B: classical Heisenberg MC of a stacked triangular antiferromagnet in a field, GPU (torch).

Question the pilot answers: with J, J' fitted only to GdBO3's Curie-Weiss temperature and saturation field
(Lin et al., arXiv:2504.08636), does a *classical* S=7/2 model already produce
  (i) an ordering temperature of the right size (exp. TN3 = 1.77 K at B=0, rising to 1.87 K at 1 T),
  (ii) an intermediate-field (1/3-plateau-like) anomaly near the measured 1.25-1.6 T, and
  (iii) adiabatic-demagnetisation cooling troughs near the measured Bc1 ~ 1.2 T and Bc3 ~ 4.3 T?
No dipolar term yet (that is the full project); this is the minimal model.

H = J sum_<ij>_plane n_i.n_j + J' sum_<ij>_stack n_i.n_j - h sum_i n_i^z,  |n|=1,
J, J' in K (already x S^2), h = g muB B S (K).
"""
import math, sys, time, json
import numpy as np, torch

dev = 'cuda'
torch.manual_seed(1)
S, g, muB = 3.5, 2.0, 0.67171            # muB in K/T
theta_avg, Bsat = -5.5, 4.3              # K, T  (powder-average CW; Bc3 extrapolated to 0 K)
arg_r = sys.argv[1] if len(sys.argv) > 1 else 'fit'
scale = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0    # multiplies all sweep counts
A_ = 3 * abs(theta_avg) / (S * (S + 1))          # (6J + 2J') bare, from Curie-Weiss
if arg_r == 'fit':
    B_ = g * muB * Bsat / S                      # (9J + 4J') bare, from h_sat (exact for quantum S too)
    J = (4 * A_ - 2 * B_) / 6; Jp = (A_ - 6 * J) / 2
else:
    r = float(arg_r); J = A_ / (6 + 2 * r); Jp = r * J
JS2, JpS2 = J * S * S, Jp * S * S
print(f'bare J = {J*1e3:.1f} mK, J\' = {Jp*1e3:.1f} mK (J\'/J = {Jp/J:.2f});  J S^2 = {JS2:.3f} K, J\' S^2 = {JpS2:.3f} K')
print(f'classical h_sat check: B_sat = {S*(9*J+4*Jp)/(g*muB):.2f} T')

L, Lz = 18, 6
Bs = torch.linspace(0.0, 6.0, 25, device=dev)                 # T
Ts = torch.cat([torch.logspace(math.log10(0.15), math.log10(6.0), 32), torch.logspace(math.log10(7.5), math.log10(60.0), 8)]).to(dev)  # K, dense below 6 K
nB, nT = len(Bs), len(Ts)
h = (g * muB * S * Bs).view(nB, 1, 1, 1, 1)                     # K
N = L * L * Lz

# colours: 3 in-plane x 2 stacking parity
I, Jj, K = torch.meshgrid(torch.arange(L), torch.arange(L), torch.arange(Lz), indexing='ij')
col = (((I + 2 * Jj) % 3) + 3 * (K % 2)).to(dev)
masks = [(col == c).view(1, 1, L, L, Lz, 1) for c in range(6)]

def rnd_unit(shape):
    v = torch.randn(*shape, 3, device=dev); return v / v.norm(dim=-1, keepdim=True)

n = rnd_unit((nB, nT, L, L, Lz))

def nb_sum_plane(n):
    return (torch.roll(n, 1, 2) + torch.roll(n, -1, 2) + torch.roll(n, 1, 3) + torch.roll(n, -1, 3)
            + torch.roll(torch.roll(n, 1, 2), -1, 3) + torch.roll(torch.roll(n, -1, 2), 1, 3))

def nb_sum_stack(n):
    return torch.roll(n, 1, 4) + torch.roll(n, -1, 4)

ez = torch.tensor([0., 0., 1.], device=dev)

def local_field(n):
    F = -JS2 * nb_sum_plane(n) - JpS2 * nb_sum_stack(n)
    F = F + h.unsqueeze(-1) * ez
    return F

def heat_bath(n, beta, m):
    F = local_field(n); f = F.norm(dim=-1, keepdim=True).clamp_min(1e-12); Fh = F / f
    bf = (beta.view(1, nT, 1, 1, 1, 1) * f).clamp_min(1e-4)
    u = torch.rand_like(f)
    cos = 1 + torch.log1p(-u * (1 - torch.exp(-2 * bf))) / bf
    cos = cos.clamp(-1, 1); sin = torch.sqrt((1 - cos * cos).clamp_min(0))
    # orthonormal basis around Fh
    t = torch.where(Fh[..., 2:3].abs() < 0.9, ez.expand_as(Fh), torch.tensor([1., 0, 0], device=dev).expand_as(Fh))
    e1 = torch.cross(Fh, t, dim=-1); e1 = e1 / e1.norm(dim=-1, keepdim=True); e2 = torch.cross(Fh, e1, dim=-1)
    phi = 2 * math.pi * torch.rand_like(f)
    new = cos * Fh + sin * (torch.cos(phi) * e1 + torch.sin(phi) * e2)
    return torch.where(m, new, n)

def over_relax(n, m):
    F = local_field(n); Fh = F / F.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    new = 2 * (n * Fh).sum(-1, keepdim=True) * Fh - n
    return torch.where(m, new, n)

def energy(n):
    e_pl = (n * (torch.roll(n, 1, 2) + torch.roll(n, 1, 3) + torch.roll(torch.roll(n, -1, 2), 1, 3))).sum(-1)
    e_st = (n * torch.roll(n, 1, 4)).sum(-1)
    E = JS2 * e_pl.sum((2, 3, 4)) + JpS2 * e_st.sum((2, 3, 4)) - h.view(nB, 1) * n[..., 2].sum((2, 3, 4))
    return E, n[..., 2].sum((2, 3, 4))

def sweep(beta):
    global n
    for m in masks: n = heat_bath(n, beta, m)
    for _ in range(2):
        for m in masks: n = over_relax(n, m)

n_anneal, n_eq, n_meas = int(3000 * scale), int(1500 * scale), int(6000 * scale)
t0 = time.time(); Tstart = 20.0
for s in range(n_anneal):
    frac = s / n_anneal
    Teff = torch.maximum(Ts, Ts * (Tstart / Ts) ** (1 - frac))
    sweep(1 / Teff)
for s in range(n_eq): sweep(1 / Ts)
t1 = time.time()
sE = torch.zeros(nB, nT, device=dev, dtype=torch.float64); sE2 = torch.zeros_like(sE); sM = torch.zeros_like(sE); cnt = 0
for s in range(n_meas):
    sweep(1 / Ts)
    if s % 2 == 0:
        E, M = energy(n); E = E.double(); M = M.double()
        sE += E; sE2 += E * E; sM += M; cnt += 1
t2 = time.time()
E = sE / cnt; C = (sE2 / cnt - E * E) / (N * Ts.double().view(1, -1) ** 2); M = sM / cnt / N
print(f'timing: anneal+eq {t1-t0:.0f} s, measure {t2-t1:.0f} s, {nB*nT} replicas x {N} spins')

# entropy per spin (k_B units) by integrating C d lnT down from T_max, anchored to the free classical spin in field
T = Ts.double().cpu().numpy(); C = C.cpu().numpy(); M = M.cpu().numpy(); Bv = Bs.cpu().numpy()
x = (g * muB * S * Bv) / T[-1]
s_free = np.where(x > 1e-6, np.log(4 * np.pi * np.sinh(x) / np.maximum(x, 1e-12)) - (x / np.tanh(np.maximum(x, 1e-12)) - 1), np.log(4 * np.pi))
lnT = np.log(T); Sent = np.zeros_like(C)
for b in range(nB):
    Sent[b, -1] = s_free[b]
    for k in range(nT - 2, -1, -1):
        Sent[b, k] = Sent[b, k + 1] - 0.5 * (C[b, k] + C[b, k + 1]) * (lnT[k + 1] - lnT[k])
tag = sys.argv[3] if len(sys.argv) > 3 else 'run'
np.savez(f'gdbo3_pilot_{tag}.npz', T=T, B=Bv, C=C, M=M, S=Sent, J=J, Jp=Jp)

# (i) ordering temperature = C peak at B=0 and B=1 T
for Bq in (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0):
    b = int(np.argmin(abs(Bv - Bq))); k = int(np.argmax(C[b] * (T < 6)))
    print(f'B={Bv[b]:.2f} T: C peak at T={T[k]:.2f} K (Cmax={C[b,k]:.2f})')
# (ii) dM/dB anomaly at low T
for Tq in (0.3, 0.5, 0.8, 1.2, 1.6):
    k = int(np.argmin(abs(T - Tq))); dM = np.gradient(M[:, k], Bv)
    print(f'T={T[k]:.2f} K: dm/dB (1/T) at B=0.25..4.0: ' + ' '.join(f'{v:.3f}' for v in dM[1:17]) + f' | m(1.5T)={M[6,k]:.3f}')
# (iii) isentropes from (B=6 T, T_i) down to B=0: where is T(B) minimal?
for Ti in (1.0, 2.0, 2.7):
    k = int(np.argmin(abs(T - Ti))); s0 = Sent[-1, k]
    Tb = []
    for b in range(nB):
        sb = Sent[b];
        if s0 < sb[0]: Tb.append(np.nan); continue
        Tb.append(float(np.exp(np.interp(s0, sb, lnT))))
    Tb = np.array(Tb); bmin = Bv[np.nanargmin(Tb)]
    print(f'isentrope from (6 T, {T[k]:.2f} K): T(B) = ' + ' '.join(f'{v:.2f}' for v in Tb[::2]) + f'  -> min T={np.nanmin(Tb):.3f} K at B={bmin:.2f} T')
