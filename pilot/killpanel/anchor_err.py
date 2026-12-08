# Langevin (free-spin) anchor vs Weiss mean-field entropy of the classical E&Z model (unit spins), per spin, k_B units
import numpy as np
from scipy.optimize import brentq
g,muB,S=2.0,0.67171,3.5; SC=np.sqrt(S*(S+1))
J0=3*4.58            # K, Sum_j J_ij for the tin-foil (N=0) c* channel: Theta_exch -4.9 + Theta_inner -0.58 + C/3 0.9
L=lambda x: 1/np.tanh(x)-1/x
s=lambda x: np.log(4*np.pi*np.sinh(x)/x)-(x/np.tanh(x)-1)
JC=0.164*S*(S+1); Jp=-0.025*S*(S+1)
for T in (8,20,40,60):
    row=[]
    for B in (0.5,1,2,4,6,7):
        h=g*muB*B*SC; x0=h/T
        m=brentq(lambda m: m-L((h-J0*m)/T),1e-9,1)
        xe=(h-J0*m)/T
        row.append(f'{B}T:{s(x0)-s(xe):+.3f}')
    hiT=(6*JC**2+2*Jp**2)/(12*T**2)   # leading zero-field correlation deficit (exchange only)
    print(f'T_anchor={T:>2} K  Langevin-minus-MF entropy error: '+' '.join(row)+f' | zero-field deficit ~{hiT:.3f}')
print('ln8 =',np.log(8))
