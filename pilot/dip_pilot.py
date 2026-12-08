"""Claim 28 pilot: does exact (Ewald, tin-foil) dipolar coupling restore the 1/3 plateau and split the zero-field
transition in an AA-stacked triangular Heisenberg AF with J'/J where the isotropic model has no plateau?
Idealised GdBO3 geometry: a_TL = 3.83 A, interlayer 4.456 A. Classical mapping of El Mendili-Zhitomirsky:
unit spins, J_C = J S(S+1), dipolar D0 S(S+1)/r^3, Zeeman g muB B sqrt(S(S+1)).  B field along c* (layer normal).
Usage: python dip_pilot.py Jp_over_J dip(0/1) nsweep tag"""
import numpy as np, torch, math, sys, time, itertools
from math import erfc, sqrt, pi
dev='cuda'; torch.manual_seed(7); np.random.seed(7)
r=float(sys.argv[1]); dip=int(sys.argv[2]); nsw=int(sys.argv[3]); tag=sys.argv[4]
S=3.5; SS=S*(S+1); SC=sqrt(SS); g=2.0; muB=0.67171; D0=4*0.62300   # K A^3
th_true=-4.9                                  # K, true exchange Theta (10-40 K CW fit -5.5 K corrected for fit bias)
J=3*abs(th_true)/(SS*(6+2*r)); Jp=r*J; JC, JpC = J*SS, Jp*SS
L,Lz=12,4; a=3.83; dz=4.456
a1=np.array([a,0,0]); a2=np.array([a/2,a*sqrt(3)/2,0]); a3=np.array([0,0,dz])
idx=np.array([[i,j,k] for i in range(L) for j in range(L) for k in range(Lz)]); N=len(idx)
R=idx@np.vstack([a1,a2,a3]); box=np.vstack([L*a1,L*a2,Lz*a3]); V=abs(np.linalg.det(box))
# ---------- interaction matrix W (3N x 3N): E = 1/2 sum_ij n_i W_ij n_j  (K, unit spins) ----------
W=np.zeros((N,3,N,3))
# exchange
for i,(x,y,z) in enumerate(idx):
    for dx,dy in [(1,0),(-1,0),(0,1),(0,-1),(1,-1),(-1,1)]:
        j=(((x+dx)%L)*L+((y+dy)%L))*Lz+z; W[i,:,j,:]+=JC*np.eye(3)
    for dzz in (1,-1):
        j=(x*L+y)*Lz+(z+dzz)%Lz; W[i,:,j,:]+=JpC*np.eye(3)
if dip:
    tt=lambda x: torch.tensor(x,dtype=torch.float64,device=dev)
    al=5.6/min(np.linalg.norm(box,axis=1)); Rt=tt(R); d=Rt[None,:,:]-Rt[:,None,:]
    shifts=tt(np.array(list(itertools.product([-1,0,1],repeat=3)))@box)
    Wd=torch.zeros(N,N,3,3,dtype=torch.float64,device=dev); I3=torch.eye(3,dtype=torch.float64,device=dev)
    for s in shifts:
        rv=d+s; rr=rv.norm(dim=-1); m=rr>1e-6; rr_=torch.where(m,rr,torch.ones_like(rr)); x=al*rr_
        Bf_=(torch.special.erfc(x)+2*x/sqrt(pi)*torch.exp(-x*x))/rr_**3
        Cf_=(3*torch.special.erfc(x)+2*x/sqrt(pi)*(3+2*x*x)*torch.exp(-x*x))/rr_**5
        T=Bf_[...,None,None]*I3-Cf_[...,None,None]*rv[...,:,None]*rv[...,None,:]
        Wd+=torch.where(m[...,None,None],T,torch.zeros_like(T))
    rec=2*pi*np.linalg.inv(box).T; kmax=[int(np.ceil(2*al*3.2/np.linalg.norm(rec[c]))) for c in range(3)]
    ks=np.array([k for k in itertools.product(*[range(-m_,m_+1) for m_ in kmax]) if any(k)])@rec
    k2=(ks**2).sum(1); keep=np.exp(-k2/(4*al*al))>1e-12; ks=tt(ks[keep]); k2=tt(k2[keep])
    pref=4*pi/V*torch.exp(-k2/(4*al*al))/k2
    ph=Rt@ks.T; c,s_=torch.cos(ph),torch.sin(ph)
    for a_ in range(3):
        for b_ in range(3):
            w=pref*ks[:,a_]*ks[:,b_]
            Wd[:,:,a_,b_]+=(c*w)@c.T+(s_*w)@s_.T
    for i in range(N): Wd[i,i]-=4*al**3/(3*sqrt(pi))*I3
    W+=D0*SS*Wd.permute(0,2,1,3).cpu().numpy()
    print(f'Ewald: alpha={al:.3f}/A, nk={len(ks)}',flush=True)
W=0.5*(W+np.transpose(W,(2,3,0,1)))
for i in range(N): W[i,:,i,:]=0.0 if not dip else W[i,:,i,:]   # keep dipolar self-image term (constant for |n|=1? no: anisotropic) 
Wt=torch.tensor(W.reshape(3*N,3*N),dtype=torch.float32,device=dev)
selfW=Wt.view(N,3,N,3)[torch.arange(N),:,torch.arange(N),:].clone()  # 3x3 self blocks (only from periodic images)
# ---------- replicas: zero-field T scan + field scan at fixed T ----------
Bsat_cl=SC*(9*J+4*max(Jp,0.0))/(g*muB)                    # classical h_sat (exchange only), T
T0=np.geomspace(0.25,3.0,14); Bf=Bsat_cl*np.linspace(0.10,0.62,17); Tf=[0.35,0.5,0.7]
rep=[(t,0.0) for t in T0]+[(t,b) for t in Tf for b in Bf]; Rn=len(rep)
Tr=torch.tensor([x[0] for x in rep],device=dev).view(Rn,1); hz=torch.tensor([g*muB*x[1]*SC for x in rep],device=dev)
n=torch.randn(Rn,N,3,device=dev); n=n/n.norm(dim=-1,keepdim=True)
def fields(n):
    H=-(n.reshape(Rn,3*N)@Wt).view(Rn,N,3); H[...,2]+=hz.view(Rn,1); return H
H=fields(n); b=96; blocks=[(s,min(s+b,N)) for s in range(0,N,b)]
order=torch.randperm(N)
def sweep(beta):
    global H,n
    for (s0,s1) in blocks:
        bb=s1-s0; Wbb=Wt[3*s0:3*s1,3*s0:3*s1]; D=torch.zeros(Rn,3*bb,device=dev)
        for k in range(bb):
            i=s0+k
            F=H[:,i,:]-D@Wbb[:,3*k:3*k+3]
            # remove self-interaction from periodic images (field on i from its own images treated as constant: subtract n_i W_ii)
            F=F+(n[:,i,:]@selfW[i])
            f=F.norm(dim=-1,keepdim=True).clamp_min(1e-12); Fh=F/f; bf=(beta*f).clamp_min(1e-4)
            u=torch.rand_like(f); cos=(1+torch.log1p(-u*(1-torch.exp(-2*bf)))/bf).clamp(-1,1)
            t=torch.randn_like(Fh); t=t-(t*Fh).sum(-1,keepdim=True)*Fh; t=t/t.norm(dim=-1,keepdim=True).clamp_min(1e-12)
            new=cos*Fh+torch.sqrt((1-cos*cos).clamp_min(0))*t
            D[:,3*k:3*k+3]=new-n[:,i,:]; n[:,i,:]=new
        H=H-(D@Wt[3*s0:3*s1,:]).view(Rn,N,3)
t0=time.time(); nan=nsw//2
for s in range(nan):
    Te=torch.maximum(Tr,Tr*(8.0/Tr)**(1-s/nan)); sweep(1/Te)
    if s%200==0: H=fields(n)
H=fields(n)
E1=torch.zeros(Rn,device=dev,dtype=torch.float64); E2=torch.zeros_like(E1); Mz=torch.zeros_like(E1); cnt=0
for s in range(nsw):
    sweep(1/Tr)
    if s%200==0: H=fields(n)
    if s%2==0:
        e=(-0.5*(n*(H-hz.view(Rn,1,1)*torch.tensor([0,0,1.],device=dev))).sum((1,2))-hz*n[...,2].sum(1)).double()
        E1+=e; E2+=e*e; Mz+=n[...,2].sum(1).double(); cnt+=1
E1/=cnt; C=((E2/cnt-E1*E1)/(N*Tr.view(-1).double()**2)).cpu().numpy(); m=(Mz/cnt/N).cpu().numpy()
print(f"J={J*1e3:.0f} mK J'={Jp*1e3:.0f} mK dip={dip}: B_sat,cl(exch)={Bsat_cl:.2f} T; {N} spins, {Rn} replicas, {nsw} sweeps, {time.time()-t0:.0f} s")
print('zero-field C(T): '+' '.join(f'{T0[k]:.2f}:{C[k]:.2f}' for k in range(len(T0))))
for it,t in enumerate(Tf):
    o=len(T0)+it*len(Bf); mm=m[o:o+len(Bf)]; dm=np.gradient(mm,Bf/Bsat_cl)
    print(f'T={t} K  B/Bsat: '+' '.join(f'{x:.2f}' for x in Bf/Bsat_cl)); print('   m/msat: '+' '.join(f'{x:.3f}' for x in mm)); print('   dm/db : '+' '.join(f'{x:.2f}' for x in dm))
np.savez(f'dip_pilot_{tag}.npz',T0=T0,Bf=Bf,C=C,m=m,J=J,Jp=Jp)
