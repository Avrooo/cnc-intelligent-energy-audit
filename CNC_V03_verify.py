import numpy as np,pandas as pd,itertools
from CNC_E11_E17 import bh,top
from CNC_V01_V02_V06 import witness
rng=np.random.default_rng(20261208);rows=[]
for case in range(180):
 n=12;Q=np.r_[0,np.cumsum(rng.integers(0,8,n))].astype(float);b=np.unique(np.r_[0,rng.choice(np.arange(1,n),6,False),n]);s=b[:-1];e=b[1:];keep=rng.random(len(s))>.12;s=s[keep];e=e[keep];k=min(3,len(s)-1)
 if k<1:continue
 c=np.unique(np.r_[0,np.arange(case%4,n,4),n]);z=np.setdiff1d(np.unique(np.r_[s,e]),c);m=max(np.bincount(np.searchsorted(c,z)-1,minlength=len(c)-1));margin=1.
 def cert(cc):return top(*bh(cc,s,e,Q),k)[3]>=margin
 opts=[]
 for d in range(len(z)+1):
  opts=[set(sub) for sub in itertools.combinations(z,d) if cert(np.union1d(c,np.array(sub,int))) ]
  if opts:break
 if not opts:continue
 for mode in ['perfect','random','empty']:
  P=opts[0].copy() if mode=='perfect' else (set(z[rng.random(len(z))<.4]) if mode=='random' else set());O=min(opts,key=lambda o:len(P-o)+(4*m-1)*len(o-P));cc=c.copy();count=0
  for v in sorted(P):
   if cert(cc):break
   cc=np.union1d(cc,[v]);count+=1
  while not cert(cc):
   W,_=witness(cc,s,e,Q,k);assert len(W)>0
   for v in W:
    if cert(cc):break
    cc=np.union1d(cc,[v]);count+=1
  bound=len(P)+4*m*len(O-P);rows.append(dict(case=case,mode=mode,m=m,opt=len(O),predicted=len(P),miss=len(O-P),extra=len(P-O),queries=count,bound=bound,passed=int(count<=bound),perfect_match=int(mode!='perfect' or count==len(O))))
pd.DataFrame(rows).to_csv('CNC_V03_prediction_bound_verification.csv',index=False)
print(pd.DataFrame(rows).groupby('mode').agg(n=('passed','size'),pass_count=('passed','sum'),perfect_match=('perfect_match','sum')))
