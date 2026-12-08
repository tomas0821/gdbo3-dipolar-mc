"""Claim 26 (spawned): does a 10-40 K Curie-Weiss fit of the classical NN stacked-TL model recover its true Theta?
Unit spins, J_C = J S(S+1) chosen so that the TRUE Theta = -(6J_C+2J'_C)/3 = -5.5 K. chi*T/C = 3<M_z^2>/N (zero field)."""
import torch, math, numpy as np
dev='cuda'; torch.manual_seed(3)
L,Lz=12,6; Ts=torch.linspace(8.0,45.0,38,device=dev); nT=len(Ts)
I,Jj,K=torch.meshgrid(torch.arange(L),torch.arange(L),torch.arange(Lz),indexing='ij')
col=(((I+2*Jj)%3)+3*(K%2)).to(dev); masks=[(col==c).view(1,L,L,Lz,1) for c in range(6)]
ez=torch.tensor([0.,0.,1.],device=dev)
for r in (0.0,0.25,0.53):
    JC=16.5/(6+2*r); JpC=r*JC
    n=torch.randn(nT,L,L,Lz,3,device=dev); n=n/n.norm(dim=-1,keepdim=True)
    def field(n):
        pl=(torch.roll(n,1,1)+torch.roll(n,-1,1)+torch.roll(n,1,2)+torch.roll(n,-1,2)+torch.roll(torch.roll(n,1,1),-1,2)+torch.roll(torch.roll(n,-1,1),1,2))
        return -JC*pl-JpC*(torch.roll(n,1,3)+torch.roll(n,-1,3))
    beta=(1/Ts).view(nT,1,1,1,1)
    def hb(n,m):
        F=field(n); f=F.norm(dim=-1,keepdim=True).clamp_min(1e-12); Fh=F/f; bf=(beta*f).clamp_min(1e-4)
        u=torch.rand_like(f); cos=(1+torch.log1p(-u*(1-torch.exp(-2*bf)))/bf).clamp(-1,1)
        t=torch.randn_like(Fh); t=t-(t*Fh).sum(-1,keepdim=True)*Fh; t=t/t.norm(dim=-1,keepdim=True).clamp_min(1e-12)
        return torch.where(m,cos*Fh+torch.sqrt((1-cos*cos).clamp_min(0))*t,n)
    for s in range(400):
        for m in masks: n=hb(n,m)
    acc=torch.zeros(nT,device=dev,dtype=torch.float64); cnt=0
    for s in range(4000):
        for m in masks: n=hb(n,m)
        M=n.sum((1,2,3)).double(); acc+=(M*M).sum(-1)/3; cnt+=1
    y=(3*acc/cnt/(L*L*Lz)).cpu().numpy(); T=Ts.cpu().numpy()   # chi T / C
    sel=(T>=10)&(T<=40); p=np.polyfit(T[sel],T[sel]/y[sel],1)
    sel2=(T>=20)&(T<=45); p2=np.polyfit(T[sel2],T[sel2]/y[sel2],1)
    print(f"J'/J={r}: true Theta=-5.50 K | CW fit 10-40 K: Theta_app={-p[1]/p[0]:+.2f} K (C ratio {1/p[0]:.3f}) | 20-45 K: {-p2[1]/p2[0]:+.2f} K",flush=True)
