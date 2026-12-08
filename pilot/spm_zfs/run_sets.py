import numpy as np, sys
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
from spm_zfs import bonds, report, R2, CM2K
MHZ2CM=1/29979.2458
def Dtensor(site,b2fun):
    R,n=bonds(site)
    return sum(b2fun(r)*CM2K*(np.outer(v,v)-np.eye(3)/3) for r,v in zip(R,n))  # K
def bulk(b2fun):
    D1=Dtensor('Gd1',b2fun); D2=Dtensor('Gd2',b2fun)
    return (1/3)*0.5*(D1+R2@D1@R2.T)+(2/3)*0.5*(D2+R2@D2@R2.T), D1, D2
def pl(b0,R0,t): return lambda r: b0*(R0/r)**t
sets={
 'NU72 zircon central (b=-0.10 cm-1 @2.40, t=1.5)':pl(-0.10,2.40,1.5),
 'NU72 zircon weak (b=-0.07, t=0.6)':pl(-0.07,2.40,0.6),
 'NU72 zircon strong (b=-0.17, t=2)':pl(-0.17,2.40,2.0),
 'NewmanNg89 (b=-0.10, t=1)':pl(-0.10,2.40,1.0),
 'NU75 two-term (Amoretti82): -0.13[3(2.24/R)^7-2(2.24/R)^10]':lambda r:-0.13*(3*(2.24/r)**7-2*(2.24/r)**10),
 'Levin86 (Vazhenin17) t=10: -12895MHz(2.34/R)^3+6892MHz(2.34/R)^10':lambda r:(-12895*(2.34/r)**3+6892*(2.34/r)**10)*MHZ2CM,
 'Levin86 variant t=14 (b2s=6900MHz)':lambda r:(-12895*(2.34/r)**3+6900*(2.34/r)**14)*MHZ2CM,
 'ZhengWu01 b=-0.20@2.699, t=-2.5 (signs inferred)':pl(-0.20,2.699,-2.5),
 'ZhengWu01 b=-0.20@2.699, t=+2.5 (alt sign)':pl(-0.20,2.699,2.5),
 'EdgarNewman75 fluorite O2- (b=-0.24 @2.40, t=1.5)':pl(-0.24,2.40,1.5),
 'CaWO4 HarveyKiefte71 (b=-0.0894 @2.46, t=1.5)':pl(-0.0894,2.46,1.5),
 'KBGB-calibrated b=+0.0618@2.2844, t=1.5':pl(+0.0618,2.2844,1.5),
 'KBGB-calibrated b=+0.0618@2.2844, t=-2.7':pl(+0.0618,2.2844,-2.7),
 'KBGB-calibrated b=+0.0618@2.2844, t=7':pl(+0.0618,2.2844,7),
 'Envelope corner b=-0.24@2.40, t=10':pl(-0.24,2.40,10),
}
rows=[]
for name,f in sets.items():
    B,D1,D2=bulk(f)
    dA=-6*(B[2,2]-B[0,0]); dB=-6*(B[2,2]-B[1,1])
    rows.append((name,f(2.40),B,dA,dB,D1,D2))
    print(f'\n### {name}:  b2bar(2.40 A) = {f(2.40):+.4f} cm-1 = {f(2.40)*CM2K:+.4f} K ; local b2bar(2.305..2.478) = {f(2.305):+.4f}..{f(2.478):+.4f} cm-1')
    report(D1,'  Gd1'); report(D2,'  Gd2')
    print(f'  BULK D diag (a,b,c*) = {np.round(np.diag(B),4)} K, D_ac*={B[0,2]:+.4f}; Theta_c*-Theta_a = {dA:+.3f} K, Theta_c*-Theta_b = {dB:+.3f} K')
print('\nSUMMARY  (Theta_c* - Theta_a, Theta_c* - Theta_b) in K')
for name,b,B,dA,dB,_,_ in rows: print(f'  {dA:+.3f} {dB:+.3f}   {name}')
