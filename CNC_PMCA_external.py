import numpy as np,pandas as pd,time,sys
from CNC_PMCA import solve,data2,TOL,ROOT
from concurrent.futures import ProcessPoolExecutor,as_completed

def run_group(args):
 name,Q,s,e,step=args;rows=[];n=len(Q)-1;order=np.sort(Q[e]-Q[s])[::-1]
 for phase in [0,step//4,step//2,3*step//4]:
  c=np.unique(np.r_[0,np.arange(phase,n,step),n])
  for k in [1,3,5]:
   if order[k-1]-order[k]<=TOL:continue
   r=solve(c,s,e,Q,k,'trend',False);rows.append(dict(source='1Hz',group=name,phase=phase,k=k,method='trend_replan',**r))
 return rows
if __name__=='__main__':
 rows=[]
 with ProcessPoolExecutor(max_workers=4) as pool:
  jobs=[pool.submit(run_group,d) for d in data2()]
  for f in as_completed(jobs):
   r=f.result();rows+=r;pd.DataFrame(rows).to_csv(ROOT/'CNC_PMCA_1Hz.csv',index=False);print(r[0]['group'],len(rows),np.mean([x['queries'] for x in rows]),flush=True)
