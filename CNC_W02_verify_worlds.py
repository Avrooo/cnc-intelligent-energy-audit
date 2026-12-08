import itertools,numpy as np,pandas as pd
from CNC_W01_W03 import family,packing,ROOT
from CNC_E11_E17 import bh,top

def compositions(q,n):
 if n==1:yield (q,);return
 for a in range(q+1):
  for z in compositions(q-a,n-1):yield (a,)+z
rows=[]
# Each state covers all nonnegative integer allocations within two measured bins.
for q1,q2 in itertools.product(range(4),repeat=2):
 for cut in [2,3,4]:
  n=6;c=np.array([0,cut,n]);obs=np.full(n+1,np.nan);obs[c]=[0,q1,q1+q2]
  for b0 in [(0,1,2,3,4,5,6),(0,2,3,5,6),(0,1,3,4,6)]:
   b=np.array(b0);s=b[:-1];e=b[1:];z=np.setdiff1d(b,c)
   for k in [1,2,3]:
    if k>=len(s):continue
    if top(*bh(c,s,e,obs),k)[3]>=1:continue
    fam,old,_=family(c,s,e,obs,k,True);worlds=tests=certs=miss=packbad=0
    for a,d in itertools.product(compositions(q1,cut),compositions(q2,n-cut)):
     Q=np.r_[0,np.cumsum(a+d)];worlds+=1;best=None
     for r in range(len(z)+1):
      for sub in itertools.combinations(z,r):
       tests+=1
       if top(*bh(np.union1d(c,sub).astype(int),s,e,Q),k)[3]>=1:
        certs+=1;best=r if best is None else min(best,r);miss+=sum(not np.intersect1d(w,sub).size for w in fam)
     packbad+=int(best is not None and packing(fam)>best)
    rows.append(dict(q1=q1,q2=q2,cut=cut,events=len(s),k=k,worlds=worlds,tests=tests,certificates=certs,miss=miss,packbad=packbad,family=len(fam)))
pd.DataFrame(rows).to_csv(ROOT/'CNC_W02_alternative_worlds.csv',index=False)
