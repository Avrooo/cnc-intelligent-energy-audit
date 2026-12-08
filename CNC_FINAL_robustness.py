"""Post-freeze stress evaluation. No changes to frozen acquisition implementations.
Measured positive-energy traces are the reference; synthetic errors are not calibration evidence.
"""
import os
for key in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[key]='1'
import numpy as np,pandas as pd,hashlib,json,zipfile,orjson,time,sys,pickle
from pathlib import Path
from CNC_T01_T04 import speculative,twoside,bulk,solve_vector,solve_light,solve_local,old,bh,top
from CNC_V03_V05 import solve as seq
R=Path('/mnt/data');PROFILES={'low':(.1,.1),'balanced':(1.,1.),'remote':(50.,10.)}
def verify():
 f=json.load(open(R/'CNC_MICHIGAN_freeze.json'));bad=[k for k,v in f['sha256'].items() if hashlib.sha256((R/k).read_bytes()).hexdigest()!=v];assert not bad,bad;print('verified',len(f['sha256']),flush=True)
def prepare():
 out=[]
 d=pd.read_csv(R/'ts_load_profile_CMX600V.txt',sep='\t',decimal=',');t=pd.to_datetime(d.iloc[:,0],format='%d.%m.%Y %H:%M:%S').astype('int64').to_numpy()//10**9;w=d.iloc[:,1].to_numpy().clip(0)
 m=pd.read_csv(R/'CNC_FINAL_CMX_events.csv');m=m[m.valid].copy();a=pd.read_csv(R/'CNC_FINAL_CMX_audit.csv');eligible=set(a[a.eligible].group)
 for name,g in m.groupby(m.columns[4]):
  if name not in eligible:continue
  s=g.si.to_numpy();e=g.ei.to_numpy();lo=s[0];hi=e[-1];assert t[hi]-t[lo]==hi-lo and np.all(np.diff(t[lo:hi+1])==1)
  # Match prior reported cumulative sum, rather than changing reference definition.
  Q=np.r_[0,np.cumsum(w)];out.append(('CMX600V',name,Q[lo:hi+1]-Q[lo],s-lo,e-lo,[5,60,300]))
 a=pd.read_csv(R/'CNC_FINAL_Graz_audit.csv');eligible=set(a[a.eligible].group)
 with zipfile.ZipFile(R/'w35nf2fw5m-1.zip') as z:
  for n in sorted(eligible):
   d=orjson.loads(z.read(n));cols={(x['Name'],x['Axis']):j for j,x in enumerate(d['Header']['SignalListHFData'])};ix=[cols[k] for k in [('Cycle','CYCLE'),('Power','SP1')]];v=np.array([[r[j] for j in ix] for obj in d['Payload'] if 'HFData' in obj for r in obj['HFData']],float);b=np.unique([int(obj['HFBlockEvent']['HFProbeCounter']-v[0,0]) for obj in d['Payload'] if 'HFBlockEvent' in obj]);b=b[(b>=0)&(b<len(v))];s=b[:-1];e=b[1:];m=(e-s>=100)&(e-s<=4000);out.append(('Graz',n,np.r_[0,np.cumsum(v[:,1].clip(0))]*.002,s[m],e[m],[500]));del d
 return out
def inputs(Q,step):
 n=len(Q)-1;c=np.unique(np.r_[0,np.arange(0,n,step),n]);return c,.001*np.max(np.diff(Q[c]))
def truth(Q,s,e,k):
 y=Q[e]-Q[s];a=np.argsort(-y,kind='stable')[:k];return set(a),float(np.min(y[a])-np.max(np.delete(y,a)))
def trace(r):return np.array([int(v) for v in r['trace'].split(';') if v],int)
def result(Q,s,e,c,k,gamma,r):
 cc=np.union1d(c,trace(r));l,h=bh(cc,s,e,Q);a,_,_,gap=top(l,h,k);assert (gap>=gamma)==bool(r['cert']);return cc,l,h,a,gap
def robust(a,l,h,k,gamma):
 w=np.zeros(len(l),bool);w[a]=True;return bool(l[w].min()-h[~w].max()>=gamma)
def cost(r,rt,bw):return r['seconds']*1000+rt*r['rounds']+8*(16*r['queries']+40*r['rounds'])/(bw*1000)
def noise(cases):
 path=R/'CNC_FINAL_noise.csv'; rows=pd.read_csv(path).to_dict('records') if path.exists() else []; done={(x['source'],x['group']) for x in rows};rng=np.random.default_rng(2026120801)
 for src,name,Q,s,e,steps in cases:
  p=np.diff(Q);n=len(p)
  for step in steps:
   c,gamma=inputs(Q,step)
   for rho in [0,.005,.01,.02,.05,.10]:
    for model in (['none'] if rho==0 else ['iid','report_correlated','event_correlated']):
     for rep in range(1 if rho==0 else 3):
      if model=='none':v=Q.copy()
      else:
       if model=='iid':u=rng.uniform(-rho,rho,n)
       elif model=='report_correlated':u=np.repeat(rng.uniform(-rho,rho,len(c)-1),np.diff(c))
       else:
        u=np.full(n,rng.uniform(-rho,rho));errs=rng.uniform(-rho,rho,len(s))
        for a,b,z in zip(s,e,errs):u[a:b]=z
       v=np.r_[0,np.cumsum(p*(1+u))]
      if (src,name) in done:continue
      _,g=inputs(v,step)
      for k in [1,3,5]:
       r=speculative(c,s,e,v,k,g,rtt_ms=.1,mbps=.1);cc,l,h,a,gap=result(v,s,e,c,k,g,r);target,og=truth(Q,s,e,k);pert,pg=truth(v,s,e,k)
       # exact-model certificate check and robust filter on candidate chosen by frozen algorithm.
       # gamma is the observed-data decision margin, no true values used for filtering.
       safe=bool(r['cert'] and robust(a,l/(1+rho),h/(1-rho),k,g));same=set(a)==target
       rows.append(dict(source=src,group=name,step=step,k=k,rho=rho,model=model,rep=rep,reference_eligible=og>=gamma,observed_eligible=pg>=g,observed_cert=r['cert'],observed_wrong=r['wrong'],changed_truth=int(pert!=target),nominal_wrong_reference=int(r['cert'] and not same),nominal_margin_failure=int(r['cert'] and (not same or og<g)),robust_cert=int(safe),robust_wrong_reference=int(safe and not same),robust_margin_failure=int(safe and (not same or og<g)),queries=r['queries'],rounds=r['rounds'],margin=g,original_gap=og,observed_gap=pg))
  if (src,name) not in done:pd.DataFrame(rows).to_csv(R/'CNC_FINAL_noise.csv',index=False);print('noise group',name,len(rows),flush=True)
 print('noise',len(rows),flush=True)
def timestamp(cases):
 rows=[];rng=np.random.default_rng(2026120802)
 for src,name,Q,s,e,steps in cases:
  if src!='CMX600V':continue
  n=len(Q)-1
  for step in steps:
   c,gamma=inputs(Q,step)
   for delta in [0,1,2,5,10]:
    for model,rep in ([('none',0)] if not delta else [('global_early',0),('global_late',0)]+[('independent',i) for i in range(3)]):
     if model=='none':a,b=s.copy(),e.copy()
     elif model.startswith('global'):
      q=delta if model=='global_late' else -delta;a=np.clip(s+q,0,n);b=np.clip(e+q,0,n)
     else:a=np.clip(s+rng.integers(-delta,delta+1,len(s)),0,n);b=np.clip(e+rng.integers(-delta,delta+1,len(e)),0,n)
     if np.any(a>=b) or np.any(a[1:]<b[:-1]):
      rows.append(dict(source=src,group=name,step=step,k=0,delta=delta,model=model,rep=rep,invalid=True));continue
     for k in [1,3,5]:
      r=speculative(c,a,b,Q,k,gamma,rtt_ms=.1,mbps=.1);cc,l,h,sel,gap=result(Q,a,b,c,k,gamma,r);target,og=truth(Q,s,e,k);pert,pg=truth(Q,a,b,k)
      # Known time tolerance; only observed endpoints and report totals used.
      inner_s=np.minimum(a+delta,n);inner_e=np.maximum(b-delta,0);outer_s=np.maximum(a-delta,0);outer_e=np.minimum(b+delta,n)
      L=np.zeros(len(s));valid=inner_s<inner_e
      if valid.any():L[valid]=bh(cc,inner_s[valid],inner_e[valid],Q)[0]
      H=bh(cc,outer_s,outer_e,Q)[1];safe=bool(r['cert'] and robust(sel,L,H,k,gamma));same=set(sel)==target
      rows.append(dict(source=src,group=name,step=step,k=k,delta=delta,model=model,rep=rep,invalid=False,reference_eligible=og>=gamma,observed_eligible=pg>=gamma,observed_cert=r['cert'],observed_wrong=r['wrong'],changed_truth=int(pert!=target),nominal_wrong_reference=int(r['cert'] and not same),nominal_margin_failure=int(r['cert'] and (not same or og<gamma)),robust_cert=int(safe),robust_wrong_reference=int(safe and not same),robust_margin_failure=int(safe and (not same or og<gamma)),queries=r['queries'],rounds=r['rounds'],margin=gamma,original_gap=og,observed_gap=pg))
  pd.DataFrame(rows).to_csv(R/'CNC_FINAL_timestamp.csv',index=False)
 print('timestamp',len(rows),flush=True)
if __name__=='__main__':
 verify();path=R/'CNC_FINAL_case_cache.pkl'
 if not path.exists():
  cases=prepare();pickle.dump(cases,open(path,'wb'))
 else:cases=pickle.load(open(path,'rb'))
 print('cases',len(cases),flush=True)
 if len(sys.argv)<2 or sys.argv[1]=='timestamp':timestamp(cases)
 if len(sys.argv)<2 or sys.argv[1]=='noise':noise(cases)
