"""Secondary native-index proxy validation, not regular-grid protocol."""
import zipfile,hashlib,json,numpy as np,pandas as pd
from pathlib import Path
from CNC_LIGHT_benchmark import job
from concurrent.futures import ProcessPoolExecutor,as_completed
ROOT=Path('/mnt/data')
def prepare():
 audit=[];cases=[]
 with zipfile.ZipFile(ROOT/'bayesian-milling-monitoring-hbaf-main.zip') as z:
  for name in sorted(n for n in z.namelist() if n.endswith('_mtc.csv')):
   machine,run=name.split('/')[3:5];d=pd.read_csv(z.open(name),usecols=['time','watt','energy']);lab=pd.read_csv(z.open(name.rsplit('/',1)[0]+'/label.csv')).sort_values('start')
   t=d.time.to_numpy(float);w=d.watt.to_numpy(float);E=d.energy.to_numpy(float);dt=np.diff(t);med=np.median(dt);p=lab[['start','end']].to_numpy(float)
   def nearest(x):
    r=np.clip(np.searchsorted(t,x),1,len(t)-1);l=r-1;return np.where(x-t[l]<=t[r]-x,l,r)
   s=nearest(p[:,0]);e=nearest(p[:,1]);err=np.abs(t[np.c_[s,e]]-p)
   reason='eligible'
   if not (np.isfinite(t).all() and np.isfinite(w).all() and np.all(dt>0)):reason='invalid telemetry'
   elif len(s)<10:reason='fewer than ten paths'
   elif np.any(s>=e) or np.any(s[1:]<e[:-1]) or np.any(p[:,0]<t[0]) or np.any(p[:,1]>t[-1]):reason='invalid snapped paths'
   step=max(5,int(np.ceil(1/med)))
   Q=np.r_[0,np.cumsum((np.maximum(w[:-1],0)+np.maximum(w[1:],0))/2*dt)]
   audit.append(dict(machine=machine,run=run,rows=len(d),paths=len(s),duration_s=t[-1]-t[0],median_dt_s=med,max_dt_s=dt.max(),jitter95_fraction=np.quantile(abs(dt-med)/med,.95),negative_power_rows=np.sum(w<0),counter_updates=np.sum(np.diff(E)>1e-10),counter_delta_kwh=E[-1]-E[0],proxy_kwh=Q[-1]/3.6e6,max_snap_s=err.max(),median_snap_s=np.median(err),step=step,reason=reason))
   if reason=='eligible':cases.append(('reserved_proxy',(machine+'_'+run,Q,s,e,step),0))
 pd.DataFrame(audit).to_csv(ROOT/'CNC_RESERVED_audit.csv',index=False)
 return cases
if __name__=='__main__':
 freeze=json.load(open(ROOT/'CNC_LIGHT_freeze.json'));assert all(hashlib.sha256((ROOT/k).read_bytes()).hexdigest()==v for k,v in freeze['sha256'].items());print('Frozen hashes verified',flush=True)
 cases=prepare();print('Eligible runs',len(cases),flush=True);rows=[]
 with ProcessPoolExecutor(max_workers=4) as ex:
  for f in as_completed([ex.submit(job,c) for c in cases]):
   rows+=f.result();pd.DataFrame(rows).to_csv(ROOT/'CNC_RESERVED_proxy_results.csv',index=False);print(len(rows),flush=True)
