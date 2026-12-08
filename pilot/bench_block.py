"""Claim 14b: exact sequential heat bath with blocked lazy field updates (intra-block corrections via W_BB)."""
import torch, time
dev='cuda'; torch.manual_seed(0)
def run(N,R,b,nsw=3):
    W=torch.randn(3*N,3*N,device=dev)*1e-3; W=(W+W.T)/2; W.view(N,3,N,3)[torch.arange(N),:,torch.arange(N),:]=0
    n=torch.randn(R,N,3,device=dev); n=n/n.norm(dim=-1,keepdim=True)
    H=(n.view(R,3*N)@W).view(R,N,3); beta=torch.rand(R,1,device=dev)+0.5
    blocks=[torch.arange(s,min(s+b,N),device=dev) for s in range(0,N,b)]
    torch.cuda.synchronize(); t0=time.time()
    for s in range(nsw):
        for blk in blocks:
            bb=len(blk); i0=int(blk[0]); Wbb=W[3*i0:3*(i0+bb),3*i0:3*(i0+bb)]; D=torch.zeros(R,3*bb,device=dev)
            for k in range(bb):
                i=i0+k
                F=H[:,i,:]+D@Wbb[:,3*k:3*k+3]
                f=F.norm(dim=-1,keepdim=True).clamp_min(1e-12); Fh=F/f; bf=(beta*f).clamp_min(1e-4)
                u=torch.rand_like(f); cos=(1+torch.log1p(-u*(1-torch.exp(-2*bf)))/bf).clamp(-1,1)
                t=torch.randn_like(Fh); t=t-(t*Fh).sum(-1,keepdim=True)*Fh; t=t/t.norm(dim=-1,keepdim=True)
                new=cos*Fh+torch.sqrt((1-cos*cos).clamp_min(0))*t
                D[:,3*k:3*k+3]=new-n[:,i,:]; n[:,i,:]=new
            H+=(D@W[3*i0:3*(i0+bb),:]).view(R,N,3)
    torch.cuda.synchronize(); dt=(time.time()-t0)/nsw
    # exactness check: recompute fields from scratch
    err=((n.view(R,3*N)@W).view(R,N,3)-H).abs().max().item()
    print(f'N={N}, R={R}, block={b}: {dt:.2f} s/sweep -> 6000 sweeps {6000*dt/60:.0f} min | field drift {err:.1e}',flush=True)
for N,R,b in [(2160,500,64),(2160,500,144),(2160,1000,144),(4320,500,144)]:
    run(N,R,b)
