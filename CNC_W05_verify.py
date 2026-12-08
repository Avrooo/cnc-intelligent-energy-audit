import numpy as np,pandas as pd,itertools
import CNC_W04_W07 as mod
from CNC_E11_E17 import bh,top
orig=mod.predict

def bad(c,q,x,mode):
 return 2*np.interp(x,c,q)-orig(c,q,x,mode)

def main():
 rng=np.random.default_rng(42612);out=[]
 for case in range(160):
  n=16;Q=np.r_[0,np.cumsum(rng.integers(0,9,n))].astype(float);b=np.r_[0,np.sort(rng.choice(np.arange(1,n),7,False)),n];s=b[:-1];e=b[1:];keep=rng.random(len(s))>.15;s=s[keep];e=e[keep]
  if len(s)<2:continue
  k=min(int(rng.integers(1,4)),len(s)-1);c=np.unique(np.r_[0,np.arange(case%4,n,4),n]);z=np.setdiff1d(np.r_[s,e],c);g=float(rng.integers(1,4));best=None
  for m in range(len(z)+1):
   for v in itertools.combinations(z,m):
    l,h=bh(np.union1d(c,v).astype(int),s,e,Q/g)
    if top(l,h,k)[3]>=1:best=m;break
   if best is not None:break
  for name,pred in [('trend',orig),('reversed',bad)]:
   mod.predict=pred
   for B in [1,4]:
    r=mod.solve(c,s,e,Q,k,g,'bank',p=3,B=B);out.append(dict(case=case,prediction=name,B=B,optimal=best,eligible=best is not None,**r))
 pd.DataFrame(out).to_csv('CNC_W05_synthetic.csv',index=False)
if __name__=='__main__':main()
