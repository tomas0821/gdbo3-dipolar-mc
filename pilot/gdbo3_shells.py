"""Pilot part A: Gd-Gd neighbour shells and dipolar scale in C2/c GdBO3 (Lin et al. arXiv:2504.08636, Table S1-S2)."""
import numpy as np
a,b,c,beta=11.4684,6.6318,9.6703,np.radians(112.842)
A=np.array([[a,0,0],[0,b,0],[c*np.cos(beta),0,c*np.sin(beta)]])  # rows = lattice vectors (Cartesian)
# C2/c (unique axis b, cell choice 1) general positions + C-centring
def ops(p):
    x,y,z=p
    base=[(x,y,z),(-x,y,0.5-z),(-x,-y,-z),(x,-y,0.5+z)]
    out=[]
    for t in [(0,0,0),(0.5,0.5,0)]:
        for q in base: out.append(np.mod(np.array(q)+t,1.0))
    return out
sites=[]
for lab,p in [('Gd1',(0.25,0.25,0.0)),('Gd2',(0.08527,0.25548,0.49939))]:
    for q in ops(p):
        if not any(np.allclose(q,s[1],atol=1e-4) for s in sites): sites.append((lab,q))
print('Gd per cell:',len(sites),'(Z=4 formula units x2 sites? expect 8)')
F=np.array([s[1] for s in sites]); labs=[s[0] for s in sites]
R=np.array([[i,j,k] for i in range(-2,3) for j in range(-2,3) for k in range(-2,3)])
mu0_4pi_muB2=0.6717*1.3893e0 # placeholder, recomputed below
# dipolar energy scale: mu0 muB^2/(4 pi kB) at 1 A = 0.6717 K/T * muB... use exact: 1e-7*(9.2740e-24)^2/(1e-30)/1.380649e-23
Ed1=1e-7*(9.2740e-24)**2/1e-30/1.380649e-23   # K, two 1 muB moments 1 A apart
gS=7.0
for i0 in range(len(sites)):
    if i0 not in (0,len([l for l in labs if l=='Gd1'])): continue
    r0=F[i0]@A; d=[]
    for j,f in enumerate(F):
        for n in R:
            v=(f+n)@A-r0; r=np.linalg.norm(v)
            if 0.1<r<7.0: d.append((r,labs[j],v))
    d.sort(key=lambda t:t[0])
    print(f'\nshells around {labs[i0]}:')
    rs=np.array([t[0] for t in d]); 
    for r in np.unique(np.round(rs,2))[:8]:
        sel=[t for t in d if abs(t[0]-r)<0.006]
        vz=np.mean([abs(t[2][2]) for t in sel])
        print(f'  r={r:5.2f} A  n={len(sel)}  <|dz|>={vz:4.2f} A  dipolar (gS)^2*Ed/r^3 = {gS**2*Ed1/r**3*1e3:6.1f} mK  partners={sorted(set(t[1] for t in sel))}')
print(f'\n(Ed at 1 A for 1 muB pairs = {Ed1:.4f} K)')
