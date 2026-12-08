"""Spawned from claims 8/11: what does the dipolar coupling select at the ordering wavevector of GdBO3 (real lattice)?
LT minimum of K(q) (exchange J,J' + dipoles) over q; polarisation of the lowest modes; block-restricted eigenvalues
for spin components along c* (z) vs in-plane (x=a, y=b) -> effective anisotropy of the ordered state."""
import numpy as np, itertools
exec(open('lt_hsat.py').read().split("import sys")[0])     # reuse lattice, pairs, Kq, qs
S=3.5
for (J,Jp) in [(0.175,0.0),(0.161,0.040),(0.148,0.079)]:
    best=(1e9,None,None)
    fine=[f@Bvec for f in itertools.product(np.linspace(0,1,25)[:-1],np.linspace(0,1,25)[:-1],[0,0.5])]
    for q in fine:
        if np.linalg.norm(q)<1e-9: continue
        K=Kq(q,J,Jp); K=(K+K.conj().T)/2; w,v=np.linalg.eigh(K)
        if w[0]<best[0]: best=(w[0],q,v[:,0])
    w0,q0,v0=best; K=Kq(q0,J,Jp); K=(K+K.conj().T)/2
    pol=np.array([np.sum(abs(v0[c::3])**2) for c in range(3)])
    blk=[np.linalg.eigvalsh(K[c::3,c::3])[0] for c in range(3)]
    Kex=Kq(q0,J,Jp,dip=False); lex=np.linalg.eigvalsh((Kex+Kex.conj().T)/2)[0]
    qf=np.linalg.solve(Bvec.T,q0)
    print(f"J={J*1e3:.0f} mK J'={Jp*1e3:.0f} mK: LT min at q(frac conv)={np.round(qf,3)}, lambda_min={w0*S*S:.3f} K (exch-only {lex*S*S:.3f}); "
          f"lowest-mode polarisation a/b/c*={np.round(pol,2)}; block minima (x S^2, K): a={blk[0]*S*S:.3f} b={blk[1]*S*S:.3f} c*={blk[2]*S*S:.3f}",flush=True)
