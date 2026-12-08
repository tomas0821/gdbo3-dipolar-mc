import numpy as np
a,b,c,beta=11.4684,6.6318,9.6703,np.radians(112.842)
# Cartesian: x || a, y || b, z || c* ; c = (c cos beta, 0, c sin beta)
A=np.array([[a,0,0],[0,b,0],[c*np.cos(beta),0,c*np.sin(beta)]]).T  # columns = a,b,c
atoms={'Gd1':(0.25,0.25,0.0),'Gd2':(0.08527,0.25548,0.49939),'B1':(0.1195,0.0358,0.2473),'B2':(0.0,0.6768,0.25),
'O1':(0.1246,0.0894,0.1057),'O2':(0.2194,0.0906,0.3885),'O3':(0.0472,0.5705,0.3901),'O4':(0.3934,0.3104,0.2514),'O5':(0.0,0.1312,0.25)}
ops=[(np.diag([1,1,1]),np.zeros(3)),(np.diag([-1,1,-1]),np.array([0,0,.5])),(np.diag([-1,-1,-1]),np.zeros(3)),(np.diag([1,-1,1]),np.array([0,0,.5]))]
cent=[np.zeros(3),np.array([.5,.5,0])]
def expand(p):
    out=[]
    for R,t in ops:
        for cc in cent:
            q=(R@np.array(p)+t+cc)%1.0
            if not any(np.allclose(q,o,atol=1e-4) or np.allclose((q-o+0.5)%1-0.5,0,atol=1e-4) for o in out): out.append(q)
    return out
allat=[]
for k,p in atoms.items():
    for q in expand(p): allat.append((k,q))
from collections import Counter
print(Counter(k for k,_ in allat))
def neigh(p,el='O',rmax=3.2):
    res=[]
    for k,q in allat:
        if not k.startswith(el): continue
        for i in range(-1,2):
            for j in range(-1,2):
                for l in range(-1,2):
                    d=A@(q+np.array([i,j,l])-p)
                    r=np.linalg.norm(d)
                    if 0.1<r<rmax: res.append((r,k,d))
    return sorted(res,key=lambda x:x[0])
if __name__=='__main__':
    for g in ['Gd1','Gd2']:
        print(g)
        for r,k,d in neigh(np.array(atoms[g]),'O',3.3): print(f'  {k} {r:.4f}  {d.round(3)}')
        print('  Gd-Gd:',[round(r,3) for r,k,d in neigh(np.array(atoms[g]),'Gd',4.2)])
        print('  Gd-B:',[round(r,3) for r,k,d in neigh(np.array(atoms[g]),'B',3.4)])
