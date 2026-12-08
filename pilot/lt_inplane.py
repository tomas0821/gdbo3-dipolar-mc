"""Spawned from C31: in GdBO3, which dipolar bonds make the ordered-state easy axis along c*?
Same LT machinery as lt_aniso.py, but the dipolar tensor is kept only for in-plane pairs (|dz|<1 A), only for interlayer
pairs, or for all. Reports the c*/a/b block minima (x S^2, K) at the LT-minimum q, and the uniform (q=0) Lorentz sums."""
import numpy as np, itertools
exec(open('lt_hsat.py').read().split("import sys")[0])
S=3.5
def Kq_mask(q,J,Jp,mode):
    K=np.zeros((3*ns,3*ns),complex)
    for i in range(ns):
        jj,RR,P,d=pairs[i]
        ex=np.where(d<3.95,J,0.0)+np.where((d>4.3)&(d<4.6),Jp,0.0)
        w=np.clip((Rcut-d)/(Rcut-Rtap),0,1)
        T=D0*(np.eye(3)[None]-3*np.einsum('pa,pb->pab',P/d[:,None],P/d[:,None]))/d[:,None,None]**3*w[:,None,None]
        inpl=np.abs(P[:,2])<1.0
        keep={'all':np.ones_like(inpl),'inplane':inpl,'interlayer':~inpl,'none':np.zeros_like(inpl)}[mode]
        T=T*keep[:,None,None]+ex[:,None,None]*np.eye(3)[None]
        ph=np.exp(1j*(P@q))
        for j in range(ns):
            s=jj==j; K[3*i:3*i+3,3*j:3*j+3]+=np.einsum('p,pab->ab',ph[s],T[s])
    return (K+K.conj().T)/2
grid=[f@Bvec for f in itertools.product(np.linspace(0,1,25)[:-1],np.linspace(0,1,25)[:-1],[0,0.5]) if any(f)]
for (J,Jp) in [(0.175,0.0),(0.170,-0.042)]:
    for mode in ('none','inplane','interlayer','all'):
        best=(1e9,None)
        for q in grid:
            w=np.linalg.eigvalsh(Kq_mask(q,J,Jp,mode))[0]
            if w<best[0]: best=(w,q)
        K=Kq_mask(best[1],J,Jp,mode); blk=[np.linalg.eigvalsh(K[c::3,c::3])[0]*S*S for c in range(3)]
        qf=np.linalg.solve(Bvec.T,best[1])
        print(f"J={J*1e3:.0f} J'={Jp*1e3:.0f} mK dipoles={mode:10s}: q={np.round(qf,3)} block minima a={blk[0]:.3f} b={blk[1]:.3f} c*={blk[2]:.3f} K  -> c* gain vs in-plane {blk[2]-min(blk[0],blk[1]):+.3f} K",flush=True)
# q=0 (paramagnetic) dipolar Lorentz sums per direction, in-plane vs interlayer bonds (Theta_inner ~ -SS/3 * sum)
SS=S*(S+1)
for mode in ('inplane','interlayer'):
    tot=np.zeros(3)
    for i in range(ns):
        jj,RR,P,d=pairs[i]; m=(d<40.0)&((np.abs(P[:,2])<1.0) if mode=='inplane' else (np.abs(P[:,2])>=1.0))
        Pm=P[m]; dm=d[m]; tot+=D0*np.sum((1-3*(Pm/dm[:,None])**2)/dm[:,None]**3,axis=0)
    tot/=ns; th=-SS/3*tot
    print(f"q=0 Lorentz-sphere dipolar Theta contribution from {mode} bonds (K): a={th[0]:+.3f} b={th[1]:+.3f} c*={th[2]:+.3f}")
