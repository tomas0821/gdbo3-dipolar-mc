"""Pilot part C: how much of GdBO3's anisotropic Curie-Weiss temperature (Lin et al.: Theta_perp=-7.0 K, Theta_par=-4.8 K)
and of its 4.3-4.5 T saturation field comes from dipolar coupling and sample shape, with zero free parameters?"""
import numpy as np
a,b,c,beta=11.4684,6.6318,9.6703,np.radians(112.842)
A=np.array([[a,0,0],[0,b,0],[c*np.cos(beta),0,c*np.sin(beta)]])
def ops(p):
    x,y,z=p; out=[]
    for t in [(0,0,0),(0.5,0.5,0)]:
        for q in [(x,y,z),(-x,y,0.5-z),(-x,-y,-z),(x,-y,0.5+z)]: out.append(np.mod(np.array(q)+t,1.0))
    return out
F=[]
for p in [(0.25,0.25,0.0),(0.08527,0.25548,0.49939)]:
    for q in ops(p):
        if not any(np.allclose(q,f,atol=1e-4) for f in F): F.append(q)
F=np.array(F); V=abs(np.linalg.det(A)); n=len(F)/V
# layer normal: the 4.46 A interlayer bond is along Cartesian z (c* direction) -> TL planes are the ab plane
S=3.5; g=2.0; S1=S*(S+1)
Ed=1e-7*(9.2740e-24)**2/1e-30/1.380649e-23        # mu0 muB^2/(4 pi kB) at 1 A, K
D0=g*g*Ed                                          # K A^3 for g=2 moments (per unit spin)
lamC=4*np.pi*D0*n*S1/3                             # Curie constant (dimensionless SI volume susceptibility x T)
MsT=4*np.pi*1e-7*n*1e30*g*S*9.2740e-24             # mu0 Ms in T
print(f'Gd density n = {n:.4f} /A^3 ; lambda_C = mu0 n mu_eff^2/(3kB) = {lamC:.2f} K ; mu0 Ms = {MsT:.2f} T')
# inner (Lorentz-sphere) dipolar lattice sum: T_ab = sum_j (3 r_a r_b - r^2 d_ab)/r^5 over a big sphere, averaged over sites
R=70.0; nmax=[int(R/np.linalg.norm(A[i]))+2 for i in range(3)]
grid=np.array(np.meshgrid(*[np.arange(-m,m+1) for m in nmax],indexing='ij')).reshape(3,-1).T
Tsum=np.zeros((3,3))
for f0 in F:
    r0=f0@A
    P=((F[None,:,:]+grid[:,None,:]).reshape(-1,3))@A - r0
    d=np.linalg.norm(P,axis=1); m=(d>0.1)&(d<R); P=P[m]; d=d[m]
    Tsum+=np.einsum('ia,ib->ab',P,P*(3/d**5)[:,None]) - np.eye(3)*np.sum(1/d**3)
Tsum/=len(F)
# mean-field Weiss temperature along alpha from dipoles (sphere sample): theta = (S(S+1)/3) D0 * T_aa  (ferro-like > 0)
th_dip=S1/3*D0*np.diag(Tsum)
print('inner dipolar sum diag (1/A^3):',np.round(np.diag(Tsum),5),' trace =',round(np.trace(Tsum),6),'(should be ~0 for a sphere)')
print(f'dipolar Weiss temps, spherical sample: theta_x={th_dip[0]:+.2f} K theta_y={th_dip[1]:+.2f} K theta_z(perp to TL)={th_dip[2]:+.2f} K')
th_par=(th_dip[0]+th_dip[1])/2; th_perp=th_dip[2]
print(f'intrinsic dipolar anisotropy Theta_perp - Theta_par (sphere) = {th_perp-th_par:+.2f} K')
print('\nApparent Theta_app = Theta_exch + Theta_dip(sphere) + lambda_C(1/3 - N), plate-like crystal (TL face = large face):')
print(' measured Theta_perp - Theta_par = -2.2 K (Lin et al.)')
for Nperp in (0.33,0.5,0.6,0.7,0.8,0.9):
    Npar=(1-Nperp)/2
    d=(th_perp-th_par)-lamC*(Nperp-Npar)
    print(f'  N_perp={Nperp:.2f}, N_par={Npar:.2f}: predicted Theta_perp-Theta_par = {d:+.2f} K ; shape shift of B_sat(perp) = +{Nperp*MsT:.2f} T, B_sat(par) = +{Npar*MsT:.2f} T')
# exchange-only theta after removing dipolar + shape, for a typical plate N_perp=0.7
for Nperp in (0.6,0.7,0.8):
    Npar=(1-Nperp)/2
    ex_perp=-7.0-th_perp-lamC*(1/3-Nperp); ex_par=-4.8-th_par-lamC*(1/3-Npar)
    print(f'  N_perp={Nperp}: exchange-only Theta from perp data = {ex_perp:+.2f} K, from par data = {ex_par:+.2f} K')
