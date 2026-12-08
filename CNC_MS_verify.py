import time,numpy as np,pandas as pd
from CNC_MS_PMCA import training,fit,scenarios,solve,data1,data2,trend,ROOT
from CNC_MS_plan import plan
from CNC_PMCA import plan as oldplan
from CNC_E11_E17 import bh,top,TOL,exact
from concurrent.futures import ProcessPoolExecutor,as_completed

def stress(d,model,source):
 name,Q,s,e,step=d;n=len(Q)-1;c=np.unique(np.r_[0,np.arange(0,n,step),n]);rows=[]
 for label,noise,corrupt in [('clean',0,False),('reversed_shape',0,True),('noise_1pct',.01,False),('noise_5pct',.05,False)]:
  if np.diff(np.sort(Q[e]-Q[s])[-4:-2])[0]<=TOL:continue
  r=solve(c,s,e,Q,3,model,'multi',noise,corrupt,seed=2026,limit=40);rows.append(dict(source=source,group=name,condition=label,**r))
 return rows

def verify():
 rng=np.random.default_rng(20261208);rows=[]
 for i in range(80):
  n=20;Q=np.r_[0,np.cumsum(rng.integers(0,20,n))].astype(float);b=np.unique(np.r_[0,rng.choice(np.arange(1,n),7,replace=False),n]);s=b[:-1];e=b[1:];c=np.unique(np.r_[0,np.arange(i%5,n,5),n]);k=2;v=np.sort(Q[e]-Q[s])[::-1]
  if v[k-1]-v[k]<=TOL:continue
  t=time.perf_counter();a=oldplan(c,s,e,Q,k);t1=time.perf_counter()-t;stats=[0,0];t=time.perf_counter();p=plan(c,s,e,Q,k,stats);t2=time.perf_counter()-t;ex,tested=exact(c,s,e,Q,k)
  L,H=bh(np.union1d(c,p),s,e,Q);g=top(L,H,k)[3];rows.append(dict(case=i,old=len(a),pruned=len(p),exhaustive=ex,margin=g,old_seconds=t1,pruned_seconds=t2,options_before=stats[0],options_after=stats[1]))
 pd.DataFrame(rows).to_csv(ROOT/'CNC_MS_pruning_verify.csv',index=False)

def shapecheck(tab,dev):
 rows=[]
 for name,Q,s,e,step in dev:
  tr=tab[tab.group!=name];test=tab[tab.group==name];m=fit(tr);ix=np.digitize(test.trend,[-1.01,-.5,-.15,.15,.5,1.01])-1
  a=test.trend.to_numpy();y=test['shape'].to_numpy();low=np.clip(a+m[ix,0],-1,1);high=np.clip(a+m[ix,1],-1,1);rows.append(dict(group=name,windows=len(y),trend_mae=np.mean(abs(a-y))/4,coverage=np.mean((y>=low)&(y<=high)),shape_outside_linear=np.mean(abs(y)>1)))
 pd.DataFrame(rows).to_csv(ROOT/'CNC_MS_shapecheck.csv',index=False)
if __name__=='__main__':
 dev=list(data1());tab=training(dev);shapecheck(tab,dev);verify();rows=[];external=[d for d in data2() if d[0] in ['production_2','production_5','production_6','production_7']];jobs=[]
 with ProcessPoolExecutor(max_workers=4) as pool:
  for d in dev:jobs.append(pool.submit(stress,d,fit(tab[tab.group!=d[0]]),'500Hz'))
  for d in external:jobs.append(pool.submit(stress,d,fit(tab),'1Hz'))
  for f in as_completed(jobs):
   r=f.result();rows+=r;pd.DataFrame(rows).to_csv(ROOT/'CNC_MS_stress.csv',index=False);print('stress',r[0]['group'],len(rows),flush=True)
