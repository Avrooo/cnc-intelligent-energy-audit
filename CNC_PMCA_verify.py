import numpy as np,pandas as pd
from CNC_PMCA import plan,predict
from CNC_E11_E17 import bh,top,exact,TOL,ROOT
rng=np.random.default_rng(20261208);rows=[];checks=[]
for i in range(1500):
 n=24;Q=np.r_[0,np.cumsum(rng.uniform(0,10,n))];Qh=np.r_[0,np.cumsum(rng.uniform(0,10,n))];b=np.r_[0,np.sort(rng.choice(np.arange(1,n),size=7,replace=False)),n];s=b[:-1];e=b[1:];c=np.unique(np.r_[0,rng.choice(np.arange(1,n),size=7,replace=False),n]);k=3
 L,U=bh(c,s,e,Q);lh,uh=bh(c,s,e,Qh);S=np.argsort(-lh)[:k];out=np.setdiff1d(np.arange(len(s)),S);margin=L[S].min()-U[out].max();mh=lh[S].min()-uh[out].max();delta=np.max(abs(Q[c]-Qh[c]));err=max(np.max(abs(L-lh)),np.max(abs(U-uh)))
 rows.append(dict(case=i,delta=delta,max_bound_error=err,margin=margin,pred_margin=mh,violation=int(err>2*delta+1e-9 or margin<mh-4*delta-1e-9)))
for i in range(120):
 n=18;Q=np.r_[0,np.cumsum(rng.integers(1,20,n))].astype(float);b=np.r_[0,np.sort(rng.choice(np.arange(1,n),size=6,replace=False)),n];s=b[:-1];e=b[1:];k=2;c=np.unique(np.r_[0,np.arange(i%4,n,5),n]);v=np.sort(Q[e]-Q[s])[::-1]
 if v[k-1]-v[k]<=TOL:continue
 opt,tested=exact(c,s,e,Q,k);extra=plan(c,s,e,Q,k);L,U=bh(np.union1d(c,extra),s,e,Q);checks.append(dict(case=i,opt=opt,planned=len(extra),cert=int(top(L,U,k)[3]>TOL),subsets=tested))
pd.DataFrame(rows).to_csv(ROOT/'CNC_PMCA_margin_verification.csv',index=False);pd.DataFrame(checks).to_csv(ROOT/'CNC_PMCA_perfect_prediction.csv',index=False)
print('margin',len(rows),sum(r['violation'] for r in rows),'perfect',len(checks),sum(r['opt']==r['planned'] and r['cert'] for r in checks))
