"""Secondary proxy check of unchanged two-round and bulk policies; expensive adaptive baselines omitted."""
from CNC_MICHIGAN_audit import prepare,ROOT
from CNC_T01_T04 import speculative,twoside,bulk
import numpy as np,pandas as pd
rows=[]
for _,(name,Q,s,e,step),phase in prepare():
 n=len(Q)-1;c=np.unique(np.r_[0,np.arange(phase,n,step),n]);margin=.001*np.max(np.diff(Q[c]));y=np.sort(Q[e]-Q[s])[::-1]
 for k in [1,3,5]:
  base=dict(group=name,k=k,eligible=bool(y[k-1]-y[k]>=margin),events=len(s),duration_ratio=float(np.median(e-s)/step))
  for label,fn in [('screened_bulk',lambda:bulk(c,s,e,Q,k,margin,True)),('two_sided_bulk',lambda:twoside(c,s,e,Q,k,margin)),('speculative_balanced',lambda:speculative(c,s,e,Q,k,margin)),('speculative_low',lambda:speculative(c,s,e,Q,k,margin,rtt_ms=.1,mbps=.1)),('speculative_remote',lambda:speculative(c,s,e,Q,k,margin,rtt_ms=50,mbps=10))]:
   rows.append(dict(**base,method=label,**fn()))
 pd.DataFrame(rows).to_csv(ROOT/'CNC_MICHIGAN_proxy.csv',index=False)
x=pd.DataFrame(rows);print('cases',len(x)//5,'eligible',x.eligible.sum()//5,'mismatch',((x.cert!=x.eligible)|(x.wrong>0)).sum());a=pd.read_csv(ROOT/'CNC_MICHIGAN_audit.csv');print(a.sum(numeric_only=True).to_string());print('stages min max',a.active_stage_runs.min(),a.active_stage_runs.max());y=x[x.eligible].copy();y['bytes']=16*y.queries+40*y.rounds;y['comp_ms']=y.seconds*1000
for nm,r,b in [('low',.1,.1),('balanced',1,1),('remote',50,10)]:y[nm]=y.comp_ms+r*y.rounds+8*y.bytes/(b*1000)
print(y.groupby('method').agg(n=('queries','size'),queries=('queries','sum'),rounds=('rounds','sum'),bytes=('bytes','sum'),comp=('comp_ms','median'),low=('low','median'),balanced=('balanced','median'),remote=('remote','median')).to_string());print('first success',y.groupby('method')[['firstsent','firstsuccess']].sum().to_string());ref=x[x.method=='screened_bulk'].set_index(['group','k']);parse=lambda a:set(map(int,str(a).split(';'))) if pd.notna(a) and str(a) else set();print('bound violations',sum(not parse(v.trace)<=parse(ref.loc[(v.group,v.k)].trace) or v.rounds>2 for v in x[x.method.str.startswith('speculative')].itertuples()))
