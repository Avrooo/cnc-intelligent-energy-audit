import numpy as np,pandas as pd
from CNC_MS_PMCA import training,fit,solve,data1,data2,ROOT
from CNC_E11_E17 import TOL
from concurrent.futures import ProcessPoolExecutor,as_completed

def job(d,model,source):
 name,Q,s,e,step=d;rows=[]
 for pos in [0,len(s)//2,len(s)-8]:
  ss=s[pos:pos+8];ee=e[pos:pos+8];lo=ss[0];hi=ee[-1];q=Q[lo:hi+1]-Q[lo];ss=ss-lo;ee=ee-lo;c=np.unique(np.r_[0,np.arange(0,hi-lo,step),hi-lo]);v=np.sort(q[ee]-q[ss])[::-1]
  if v[2]-v[3]<=TOL:continue
  for label,noise,corrupt in [('clean',0,False),('reversed_shape',0,True),('noise_1pct',.01,False),('noise_5pct',.05,False)]:
   r=solve(c,ss,ee,q,3,model,'multi',noise,corrupt,seed=2026+pos,limit=16);rows.append(dict(source=source,group=name,window_start=pos,condition=label,**r))
 return rows
if __name__=='__main__':
 dev=list(data1());tab=training(dev);ext=[d for d in data2() if d[0] in ['production_2','production_5','production_6','production_7']];rows=[]
 with ProcessPoolExecutor(max_workers=4) as pool:
  jobs=[pool.submit(job,d,fit(tab[tab.group!=d[0]]),'500Hz') for d in dev]+[pool.submit(job,d,fit(tab),'1Hz') for d in ext]
  for f in as_completed(jobs):
   r=f.result();rows+=r;pd.DataFrame(rows).to_csv(ROOT/'CNC_MS_stress_small.csv',index=False);print(len(rows),flush=True)
