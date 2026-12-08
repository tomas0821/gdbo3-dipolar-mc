"""Claim 14: cost of exact (dense, Ewald-type) dipolar heat-bath MC on the RTX 3050: sequential single-spin updates,
fields of all spins updated by a rank-3 GEMM per spin, all (B,T) replicas batched."""
import torch, time, math, sys
dev='cuda'; torch.manual_seed(0)
for N,R in [(2160,500),(2160,1000),(3456,500),(4320,400)]:
    W=torch.randn(3*N,3*N,device=dev)*1e-3; W=(W+W.T)/2           # stand-in for the Ewald tensor (dense)
    n=torch.randn(R,N,3,device=dev); n=n/n.norm(dim=-1,keepdim=True)
    H=(n.view(R,3*N)@W).view(R,N,3)                                 # local fields
    beta=torch.rand(R,1,device=dev)+0.5
    torch.cuda.synchronize(); t0=time.time(); nsw=3
    for s in range(nsw):
        for i in range(N):
            F=H[:,i,:]; f=F.norm(dim=-1,keepdim=True).clamp_min(1e-12); Fh=F/f; bf=(beta*f).clamp_min(1e-4)
            u=torch.rand_like(f); cos=(1+torch.log1p(-u*(1-torch.exp(-2*bf)))/bf).clamp(-1,1)
            t=torch.randn_like(Fh); t=t-(t*Fh).sum(-1,keepdim=True)*Fh; t=t/t.norm(dim=-1,keepdim=True)
            new=cos*Fh+torch.sqrt((1-cos*cos).clamp_min(0))*t
            d=new-n[:,i,:]; n[:,i,:]=new
            H+=(d@W[3*i:3*i+3,:]).view(R,N,3)
    torch.cuda.synchronize(); dt=(time.time()-t0)/nsw
    print(f'N={N} spins, R={R} replicas: {dt:.2f} s/sweep -> 6000 sweeps = {6000*dt/60:.0f} min; W {4*9*N*N/1e9:.2f} GB',flush=True)
    del W,n,H; torch.cuda.empty_cache()
