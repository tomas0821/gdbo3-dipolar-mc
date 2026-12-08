import numpy as np
d=np.load('equil_test.npz'); E=d['E']; M=d['M']; rep=d['rep']; N=int(d['N'])
def tau_int(x,c=6.0):
    x=x-x.mean(); n=len(x); f=np.fft.rfft(x,2*n); ac=np.fft.irfft(f*np.conj(f))[:n]; ac/=ac[0]
    t=0.5
    for w in range(1,n//2):
        t+=ac[w]
        if w>=c*t: break
    return max(t,0.5)
groups=[]
for key in sorted(set(map(tuple,rep)),key=lambda k:(k[1],k[0])):
    idx=np.where((rep[:,0]==key[0])&(rep[:,1]==key[1]))[0]; groups.append((key,idx))
nm=E.shape[1]
print(f'N={N}, {nm} measurement sweeps per replica (after anneal), 24 replicas per point')
print(' T(K)  b     <E>/N    tauE  spread/SE  drift(2nd-1st)/SE   C_mean  C_std(1 rep)  ||  <m>   tauM  m_spread/SE  m min..max')
for (T,bb),idx in groups:
    Er=E[idx]; Mr=M[idx]
    taus=np.array([tau_int(e) for e in Er]); tauE=np.median(taus)
    mE=Er.mean(1); se=np.sqrt(Er.var(1)*2*taus/nm)
    h=nm//2; drift=(Er[:,h:].mean(1)-Er[:,:h].mean(1)); sed=np.sqrt(Er.var(1)*2*taus/h)*np.sqrt(2)
    C=N*Er.var(1)/T**2
    tm=np.array([tau_int(m) for m in Mr]); seM=np.sqrt(Mr.var(1)*2*tm/nm)
    mM=Mr.mean(1)
    print(f'{T:5.2f} {bb:4.2f} {mE.mean():9.4f} {tauE:6.1f} {mE.std(ddof=1)/se.mean():8.1f} {drift.mean()/sed.mean():+10.1f}            {C.mean():6.2f}  {C.std(ddof=1):6.2f}   || {mM.mean():6.3f} {np.median(tm):6.1f} {mM.std(ddof=1)/seM.mean():8.1f}   {mM.min():.3f}..{mM.max():.3f}')
