# SPM calibration on KBaGd(BO3)2 (R-3m, Jesche et al. PRB 107,104402 (2023), 80 K): Gd 3a (0,0,0), O 18h (0.5203,0.4797,0.7472)
import numpy as np, itertools
a,c=5.46680,17.9277
A=np.array([[a,0,0],[-a/2,a*np.sqrt(3)/2,0],[0,0,c]]).T
x,z=0.5203,0.7472
base=[(x,-x,z),(x,2*x,z),(-2*x,-x,z),(-x,x,-z),(-x,-2*x,-z),(2*x,x,-z)]
cent=[(0,0,0),(2/3,1/3,1/3),(1/3,2/3,2/3)]
pts=[]
for p in base:
    for cc in cent:
        q=np.array(p)+np.array(cc)
        for t in itertools.product(range(-2,3),repeat=3):
            d=A@(q+np.array(t)); r=np.linalg.norm(d)
            if r<2.8: pts.append((round(r,4),tuple(np.round(d,3))))
pts=sorted(set(pts))
for r,d in pts: print(r,d, 'theta to c = %.2f deg'%np.degrees(np.arccos(abs(d[2])/r)))
R=pts[0][0]; th=np.arccos(abs(pts[0][1][2])/R)
K=6*(3*np.cos(th)**2-1)/2
print(f'N={len(pts)} R={R} theta={np.degrees(th):.2f}  sum K2^0 = {K:+.4f}')
D=0.053
print(f'calibrated b2bar(R={R}) = D/K = {D/K:+.4f} K = {D/K/1.438777:+.4f} cm-1  (D=+0.053 K, Huo et al. PRB 2026)')
