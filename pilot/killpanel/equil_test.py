"""Claim 32 pilot: real C2/c GdBO3 lattice (Lin SI, 100 K; Gd 4c + 8f; 4x6x2 conventional cells = 576 spins) with NN J (<3.95 A),
interlayer J' (4.3-4.6 A) and exact Ewald (tin-foil) dipoles. Same El Mendili-Zhitomirsky mapping and heat bath as dip_pilot.py.
Fine zero-field T grid; field scans along c* (z) at 0.4 and 0.7 K, and along a (x) at 0.4 K (prediction; no data below 2 K).
Usage: python real_pilot.py Jp_over_J nsweep tag"""
import numpy as np, torch, math, sys, time, itertools
from math import erfc, sqrt, pi
dev='cuda'; torch.manual_seed(7); np.random.seed(7)
r=-0.15; dip=1; na,nb,nc=[int(x) for x in sys.argv[1].split(',')]; RN=[int(x) for x in sys.argv[2].split(',')]; nsw=int(sys.argv[3]); tag='bench'
import resource; tb0=time.time()
S=3.5; SS=S*(S+1); SC=sqrt(SS); g=2.0; muB=0.67171; D0=4*0.62300
th_true=-4.9
J=3*abs(th_true)/(SS*(6+2*r)); Jp=r*J; JC, JpC = J*SS, Jp*SS
a_,b_,c_,be=11.4684,6.6318,9.6703,np.radians(112.842)
A=np.array([[a_,0,0],[0,b_,0],[c_*np.cos(be),0,c_*np.sin(be)]])
def ops(p):
    x,y,z=p; out=[]
    for t in [(0,0,0),(0.5,0.5,0)]:
        for q in [(x,y,z),(-x,y,0.5-z),(-x,-y,-z),(x,-y,0.5+z)]: out.append(np.mod(np.array(q)+t,1.0))
    return out
F=[]
for p in [(0.25,0.25,0.0),(0.08527,0.25548,0.49939)]:
    for q in ops(p):
        if not any(np.allclose(q,f,atol=1e-4) for f in F): F.append(q)
F=np.array(F)
cells=np.array([[i,j,k] for i in range(na) for j in range(nb) for k in range(nc)])
fr=(cells[:,None,:]+F[None,:,:]).reshape(-1,3); R=fr@A; N=len(R)
box=np.vstack([na*A[0],nb*A[1],nc*A[2]]); V=abs(np.linalg.det(box))
# ---------- interaction matrix W (3N x 3N): E = 1/2 sum_ij n_i W_ij n_j (energy per unit-spin product, K) ----------
W=np.zeros((N,3,N,3))
inv=np.linalg.inv(box); nJ=np.zeros(N,int); nJp=np.zeros(N,int)
for i in range(N):
    dv=R-R[i]; f=dv@inv; f-=np.round(f); dv=f@box; d=np.linalg.norm(dv,axis=1)
    for j in np.where((d>0.1)&(d<3.95))[0]: W[i,:,j,:]+=JC*np.eye(3); nJ[i]+=1
    for j in np.where((d>4.3)&(d<4.6))[0]: W[i,:,j,:]+=JpC*np.eye(3); nJp[i]+=1
print(f'N={N}, coordination J: {set(nJ)}, J\': {set(nJp)}',flush=True)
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
Wt=torch.tensor(W.reshape(3*N,3*N),dtype=torch.float32,device=dev); del W
torch.cuda.synchronize(); print(f'BUILD N={N}: {time.time()-tb0:.1f} s, GPU peak {torch.cuda.max_memory_allocated()/1e9:.2f} GB, host maxRSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6:.2f} GB',flush=True)
selfW=Wt.view(N,3,N,3)[torch.arange(N),:,torch.arange(N),:].clone()  # 3x3 self blocks (only from periodic images)

Bsat_cl=SC*(9*J+4*max(Jp,0.0))/(g*muB)
nrep=24; NAN=int(sys.argv[4]) if len(sys.argv)>4 else 500
Tz=[0.30,0.40,0.50,0.60,0.90,1.70]; bs=[0.35,0.49,0.53,0.56]
rep=[(t,0.0,2) for t in Tz for _ in range(nrep)]+[(0.4,bb*Bsat_cl,2) for bb in bs for _ in range(nrep)]; Rn=len(rep)
Tr=torch.tensor([x[0] for x in rep],device=dev).view(Rn,1)
hvec=torch.zeros(Rn,3,device=dev)
for k,x in enumerate(rep): hvec[k,x[2]]=g*muB*x[1]*SC
torch.manual_seed(11); n=torch.randn(Rn,N,3,device=dev); n=n/n.norm(dim=-1,keepdim=True)
def fields(n):
    H=-(n.reshape(Rn,3*N)@Wt).view(Rn,N,3); H=H+hvec.view(Rn,1,3); return H
H=fields(n); b=96; blocks=[(s,min(s+b,N)) for s in range(0,N,b)]
def sweep(beta):
    global H,n
    for (s0,s1) in blocks:
        bb=s1-s0; Wbb=Wt[3*s0:3*s1,3*s0:3*s1]; D=torch.zeros(Rn,3*bb,device=dev)
        for k in range(bb):
            i=s0+k
            F=H[:,i,:]-D@Wbb[:,3*k:3*k+3]
            F=F+(n[:,i,:]@selfW[i])
            f=F.norm(dim=-1,keepdim=True).clamp_min(1e-12); Fh=F/f; bf=(beta*f).clamp_min(1e-4)
            u=torch.rand_like(f); cos=(1+torch.log1p(-u*(1-torch.exp(-2*bf)))/bf).clamp(-1,1)
            t=torch.randn_like(Fh); t=t-(t*Fh).sum(-1,keepdim=True)*Fh; t=t/t.norm(dim=-1,keepdim=True).clamp_min(1e-12)
            new=cos*Fh+torch.sqrt((1-cos*cos).clamp_min(0))*t
            D[:,3*k:3*k+3]=new-n[:,i,:]; n[:,i,:]=new
        H=H-(D@Wt[3*s0:3*s1,:]).view(Rn,N,3)
t0=time.time(); nan=NAN
for s in range(nan):
    Te=torch.maximum(Tr,Tr*(8.0/Tr)**(1-s/nan)); sweep(1/Te)
    if s%200==0: H=fields(n)
H=fields(n); nm=nsw; Es=[]; Ms=[]
for s in range(nm):
    sweep(1/Tr)
    if s%200==0: H=fields(n)
    hv=hvec.view(Rn,1,3); e=(-0.5*(n*(H-hv)).sum((1,2))-(n*hv).sum((1,2)))/N
    Es.append(e.cpu()); Ms.append(n[...,2].mean(1).cpu())
torch.cuda.synchronize(); print(f'{Rn} replicas, {nan}+{nm} sweeps: {time.time()-t0:.0f} s',flush=True)
E=torch.stack(Es,1).double().numpy(); M=torch.stack(Ms,1).double().numpy()
np.savez('equil_test.npz',E=E,M=M,rep=np.array([[x[0],x[1]/Bsat_cl] for x in rep]),N=N)
