"""Claim 7: saturation field of GdBO3 (real C2/c lattice, 12 Gd/cell) with NN exchange J (in-plane, 6 nbrs),
J' (interlayer, 2 nbrs) and full dipolar coupling, from the one-magnon instability of the polarised state:
Hessian H_ij^ab(q) = d_ij d_ab (g muB B S - S^2 k_i) + S^2 K_ij^ab(q), a,b transverse; B_sat = smallest B with H >= 0 for all q.
Tin-foil (internal-field) convention: uniform dipolar sum = Lorentz-sphere inner sum + Lorentz cavity term.
Then: which (J, J') reproduce Theta_exch and the (shape-corrected) saturation field?"""
import numpy as np, itertools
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
F=np.array(F); ns=len(F); Rc=F@A; V=abs(np.linalg.det(A)); n=ns/V
S=3.5; g=2.0; muB=0.67171; D0=g*g*0.62300   # K A^3 per unit-spin product
Rcut=55.0; Rtap=45.0
nmax=[int(Rcut/np.linalg.norm(A[i]))+2 for i in range(3)]
cells=np.array(list(itertools.product(*[range(-m,m+1) for m in nmax])))
# pair lists: for each (i,j) all lattice vectors R with |r_j + R - r_i| < Rcut
pairs=[]   # (i,j,Rvec_cart,r_vec)
Jlist=[]
for i in range(ns):
    P=(F[None,:,:]+cells[:,None,:]).reshape(-1,3)@A - Rc[i]
    jj=np.tile(np.arange(ns),len(cells)); RR=np.repeat(cells,ns,axis=0)
    d=np.linalg.norm(P,axis=1); m=(d>0.1)&(d<Rcut)
    pairs.append((jj[m],RR[m]@A,P[m],d[m]))
# coordination check
for i in (0,4):
    jj,RR,P,d=pairs[i]; print(f'site {i}: n(<3.95 A)={np.sum(d<3.95)}, n(4.3-4.6 A)={np.sum((d>4.3)&(d<4.6))}, next shell {np.sort(d[d>4.6])[0]:.2f} A')
def Kq(q, J, Jp, dip=True):
    """3ns x 3ns interaction matrix K(q) (energy per unit-spin product, K), plus uniform zz/xx sums k_i (tin-foil)."""
    K=np.zeros((3*ns,3*ns),complex)
    for i in range(ns):
        jj,RR,P,d=pairs[i]
        ex=np.where(d<3.95,J,0.0)+np.where((d>4.3)&(d<4.6),Jp,0.0)
        w=np.ones_like(d)
        if dip:
            w=np.clip((Rcut-d)/(Rcut-Rtap),0,1)
            T=D0*(np.eye(3)[None]*1.0-3*np.einsum('pa,pb->pab',P/d[:,None],P/d[:,None]))/d[:,None,None]**3*w[:,None,None]
        else: T=np.zeros((len(d),3,3))
        T=T+ex[:,None,None]*np.eye(3)[None]
        ph=np.exp(1j*(P@q))
        for j in range(ns):
            s=jj==j
            K[3*i:3*i+3,3*j:3*j+3]+=np.einsum('p,pab->ab',ph[s],T[s])
    return K
def uniform_k(J,Jp,dip=True):
    """k_i^{aa} = sum_j K_ij^{aa} with sharp Lorentz sphere (R=40 A) + Lorentz cavity term -(4pi/3) n D0 (tin-foil)."""
    out=np.zeros((ns,3))
    for i in range(ns):
        jj,RR,P,d=pairs[i]
        ex=np.where(d<3.95,J,0.0)+np.where((d>4.3)&(d<4.6),Jp,0.0)
        out[i]=ex.sum()
        if dip:
            m=d<40.0; Pm=P[m]; dm=d[m]
            out[i]+=D0*np.sum((1-3*(Pm/dm[:,None])**2)/dm[:,None]**3,axis=0) - 4*np.pi/3*n*D0
    return out
Bvec=2*np.pi*np.linalg.inv(A).T   # reciprocal (rows)
qs=[f@Bvec for f in itertools.product(np.linspace(0,1,13)[:-1],np.linspace(0,1,13)[:-1],[0,0.25,0.5])]
def Bsat(J,Jp,axis,dip=True,Bapp_shift=0.0):
    tr=[k for k in range(3) if k!=axis]; idx=[3*i+t for i in range(ns) for t in tr]
    k=uniform_k(J,Jp,dip)[:,axis]
    best=-1e9
    for q in qs:
        if np.linalg.norm(q)<1e-9 and dip: continue      # skip q=0 (handled by uniform mode; tin-foil)
        Kt=Kq(q,J,Jp,dip)[np.ix_(idx,idx)].real if False else Kq(q,J,Jp,dip)[np.ix_(idx,idx)]
        Kt=(Kt+Kt.conj().T)/2
        # H(B) = diag(g muB B S - S^2 k_i) (x2 transverse comps) + S^2 Kt ; find B where lambda_min(H)=0 -> bisection
        kk=np.repeat(k,2)
        lo,hi=-50.0,50.0
        for _ in range(40):
            mid=(lo+hi)/2; H=np.diag(g*muB*mid*S - S*S*kk)+S*S*Kt
            if np.linalg.eigvalsh(H)[0]<0: lo=mid
            else: hi=mid
        best=max(best,hi)
    return best
import sys
th_ex=-5.5
Asum=3*abs(th_ex)/(S*(S+1))          # 6J+2J' (bare), exchange-only CW
print(f'\n6J+2J\' = {Asum*1e3:.1f} mK from Theta_exch={th_ex} K')
for r in (0.0,0.25,0.53):
    J=Asum/(6+2*r); Jp=r*J
    b0z=Bsat(J,Jp,2,dip=False); bz=Bsat(J,Jp,2); bx=Bsat(J,Jp,0); by=Bsat(J,Jp,1)
    print(f"J'/J={r:.2f} (J={J*1e3:.0f} mK, J'={Jp*1e3:.0f} mK): B_sat,int exch-only={b0z:.2f} T [analytic {S*(9*J+4*Jp)/(g*muB):.2f}] | with dipoles: B||c*(perp)={bz:.2f} T, B||a={bx:.2f} T, B||b={by:.2f} T",flush=True)
