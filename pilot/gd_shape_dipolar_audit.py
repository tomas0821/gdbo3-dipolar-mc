"""Pilot for blueprint 3: how much of the reported Curie-Weiss anisotropy of Gd3+ refrigerants is crystal shape plus dipolar lattice sum?
Zero free parameters: crystal structure + sample dimensions (Aharoni 1998 magnetometric factors for rectangular prisms)."""
import numpy as np
def aharoni(a,b,c):
    """Magnetometric demagnetizing factor along c for a prism 2a x 2b x 2c (Aharoni, J. Appl. Phys. 83, 3432 (1998))."""
    r=lambda x,y,z: np.sqrt(x*x+y*y+z*z)
    abc=r(a,b,c); ab=r(a,b,0); bc=r(0,b,c); ac=r(a,0,c)
    t=((b*b-c*c)/(2*b*c)*np.log((abc-a)/(abc+a)) + (a*a-c*c)/(2*a*c)*np.log((abc-b)/(abc+b))
       + b/(2*c)*np.log((ab+a)/(ab-a)) + a/(2*c)*np.log((ab+b)/(ab-b))
       + c/(2*a)*np.log((bc-b)/(bc+b)) + c/(2*b)*np.log((ac-a)/(ac+a))
       + 2*np.arctan(a*b/(c*abc)) + (a**3+b**3-2*c**3)/(3*a*b*c)
       + (a*a+b*b-2*c*c)/(3*a*b*c)*abc + c/(a*b)*(ac+bc) - (ab**3+bc**3+ac**3)/(3*a*b*c))
    return t/np.pi
def inner_theta(A,F,S=3.5,g=2.0,Rc=70.0):
    Ed=1e-7*(9.2740e-24)**2/1e-30/1.380649e-23; D0=g*g*Ed; S1=S*(S+1)
    nm=[int(Rc/np.linalg.norm(A[i]))+2 for i in range(3)]
    grid=np.array(np.meshgrid(*[np.arange(-m,m+1) for m in nm],indexing='ij')).reshape(3,-1).T
    T=np.zeros((3,3))
    for f0 in F:
        P=((F[None]+grid[:,None]).reshape(-1,3))@A-f0@A; d=np.linalg.norm(P,axis=1); m=(d>0.1)&(d<Rc); P=P[m]; d=d[m]
        T+=np.einsum('ia,ib->ab',P,P*(3/d**5)[:,None])-np.eye(3)*np.sum(1/d**3)
    T/=len(F); n=len(F)/abs(np.linalg.det(A))
    return S1/3*D0*np.diag(T), 4*np.pi*D0*n*S1/3, 4*np.pi*1e-7*n*1e30*g*S*9.2740e-24
# KBaGd(BO3)2: R-3m, a=5.4638, c=17.9461 (Song et al. PRB 107, 125126), Gd at 3a; crystals ~1 x 1 x 0.5 mm^3 plates (c normal)
a,c=5.4638,17.9461
A=np.array([[a,0,0],[-a/2,a*np.sqrt(3)/2,0],[0,0,c]])
F=np.array([[0,0,0],[2/3,1/3,1/3],[1/3,2/3,2/3]])
th,lam,Ms=inner_theta(A,F)
Nc=aharoni(0.5,0.5,0.25); Nab=(1-Nc)/2
d_pred=(th[2]-(th[0]+th[1])/2)-lam*(Nc-Nab)
print(f'KBaGd(BO3)2: lambda_C={lam:.2f} K, mu0Ms={Ms:.2f} T; dipolar theta (sphere) ab={th[0]:+.3f} c={th[2]:+.3f} K; N_c={Nc:.2f}, N_ab={Nab:.2f}')
print(f'   predicted theta_c - theta_ab = {d_pred:+.2f} K   measured (Song 2023) = -1.3-(-1.1) = -0.2 +/- 0.3 K')
# GdBO3 again for the table (N unknown): which plate aspect ratio reproduces -2.2 K?
for t in (0.5,0.3,0.2,0.1):
    Nz=aharoni(0.5,0.5,0.5*t); print(f'   GdBO3 square plate thickness/width={t}: N_perp={Nz:.2f}')
