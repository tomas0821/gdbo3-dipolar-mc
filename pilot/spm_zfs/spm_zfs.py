"""Superposition-model rank-2 ZFS for Gd3+ in GdBO3 (C2/c, Lin et al. 2026 SI, 100 K).
Convention: H = S.D.S (D traceless, K).  Single ligand on z at R gives D-tensor b2bar(R)*(nn - I/3),
i.e. conventional D = b2^0 = b2bar for one ligand (Newman EPR convention, b2^0 = 3 B2^0 = D).
Cartesian frame: x || a, y || b, z || c* (normal to Gd layers in (001)).
Theta_alpha = -(2S-1)(2S+3)/10 * D_alpha,alpha = -6 D_aa for S=7/2."""
import numpy as np, sys
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
from geom import atoms, neigh
CM2K=1.438777
R2=np.diag([-1,1,-1])  # 2-fold along b
def bonds(site):
    nb=[x for x in neigh(np.array(atoms[site]),'O',2.8)]
    return np.array([r for r,_,_ in nb]), np.array([d/r for r,_,d in nb])
def G(site,t,R0):
    R,n=bonds(site)
    w=(R0/R)**t
    return sum(wi*(np.outer(ni,ni)-np.eye(3)/3) for wi,ni in zip(w,n))
def report(D,label):
    ev,evec=np.linalg.eigh(D)
    # conventional D,E: |Dz| largest
    i=np.argmax(abs(ev)); z=ev[i]; others=np.delete(ev,i)
    Dc=1.5*z; E=abs(others[0]-others[1])/2
    print(f'{label}: principal values (K) {np.round(ev,4)}; D={Dc:+.4f} K, E={E:.4f} K, E/D={E/abs(Dc):.2f}')
    for k in range(3):
        v=evec[:,k]; 
        ang_cstar=np.degrees(np.arccos(abs(v[2]))); ang_b=np.degrees(np.arccos(abs(v[1])));ang_a=np.degrees(np.arccos(abs(v[0])))
        print(f'   axis {k} ({ev[k]:+.4f} K): v={np.round(v,3)}  angle to a={ang_a:.1f}, b={ang_b:.1f}, c*={ang_cstar:.1f} deg')
    print(f'   diag in (a,b,c*): {np.round(np.diag(D),4)}  off-diag xz={D[0,2]:+.4f} xy={D[0,1]:+.4f} yz={D[1,2]:+.4f}')
if __name__=='__main__':
    for s in ['Gd1','Gd2']:
        R,n=bonds(s); print(s,'N=',len(R),'<R>=',R.mean().round(4), 'R range',R.min().round(3),R.max().round(3))
    R0=2.40
    print('\n== geometric tensors G(t) (dimensionless; D = b2bar(R0) * G), R0=%.2f A =='%R0)
    for t in [-3,0,1,1.5,2.5,4,7,10]:
        for s in ['Gd1','Gd2']:
            g=G(s,t,R0); ev=np.linalg.eigvalsh(g)
            print(f't2={t:5}: {s} eig={np.round(ev,4)}  diag(a,b,c*)={np.round(np.diag(g),4)} xz={g[0,2]:+.4f}')
        Gb=(1/3)*0.5*(G('Gd1',t,R0)+R2@G('Gd1',t,R0)@R2.T)+(2/3)*0.5*(G('Gd2',t,R0)+R2@G('Gd2',t,R0)@R2.T)
        print(f'          bulk avg diag(a,b,c*)={np.round(np.diag(Gb),4)} xz={Gb[0,2]:+.4f}  ; G_c*-G_a={Gb[2,2]-Gb[0,0]:+.4f}  G_c*-G_b={Gb[2,2]-Gb[1,1]:+.4f}')
