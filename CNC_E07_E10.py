import numpy as np,pandas as pd,zipfile,json,io
from collections import defaultdict
from pathlib import Path
root=Path('/mnt/data'); cache=Path('/tmp/cnc/arrays');cache.mkdir(parents=True,exist_ok=True)
def load():
 if len(list(cache.glob('*.npz')))==7: return {f.stem:dict(np.load(f)) for f in sorted(cache.glob('*.npz'))}
 outer=next(root.glob('*Machining*.zip'))
 with zipfile.ZipFile(outer) as z:
  inner=zipfile.ZipFile(io.BytesIO(z.read(z.namelist()[0])))
  groups=defaultdict(list)
  for n in inner.namelist():
   if '/Raw Datasets (.json)/' in n and n.endswith('.json') and not n.endswith('config.json'):groups[n.split('/')[-2]].append(n)
  for g,ns in groups.items():
   arr=[];events=[]
   for n in sorted(ns):
    d=json.load(inner.open(n)); sig=d['Header']['SignalListHFData']; cols={(s['Name'],s['Axis']):i for i,s in enumerate(sig)}
    ix=[cols[k] for k in [('Cycle','CYCLE'),('Power','SP1'),('Torque','SP1'),('CommandedSpeed','SP1')]]
    for obj in d['Payload']:
     if 'HFData' in obj:arr.extend([[r[i] for i in ix] for r in obj['HFData']])
     if 'HFBlockEvent' in obj:
      e=obj['HFBlockEvent'];events.append((e['HFProbeCounter'],str(e.get('IpoGC',''))))
    del d
   a=np.array(arr,float);a=a[np.argsort(a[:,0])]; assert np.all(np.diff(a[:,0])==1),g
   bmap={int(t-a[0,0]):s for t,s in events if 0<=t-a[0,0]<len(a)}; b=np.array(sorted(bmap));state=np.zeros(len(a),int)
   for l,r in zip(b,np.r_[b[1:],len(a)]):state[l:r]={'G0':1,'G1':2,'G2':3,'G3':3}.get(bmap[l],0)
   np.savez(cache/(g+'.npz'),p=np.maximum(a[:,1],0),torque=a[:,2],speed=a[:,3],b=b,state=state)
   print(g,len(a),len(b),flush=True)
 return {f.stem:dict(np.load(f)) for f in sorted(cache.glob('*.npz'))}
if __name__=='__main__':load()

def pref(x):return np.r_[0,np.cumsum(x,dtype=float)]*.002
def bounds(cuts,s,e,Q,U,L):
 # Q,U,L are cumulative at sample boundaries, U/L may be None
 j=np.searchsorted(cuts,s,side='right')-1;k=np.searchsorted(cuts,e,side='left')-1
 def piece(j,a,b):
  left=cuts[j];right=cuts[j+1];q=Q[right]-Q[left]
  if U is None:
   return np.where((a==left)&(b==right),q,0),q
  ui=U[b]-U[a];li=L[b]-L[a];uo=U[right]-U[left]-ui;lo=L[right]-L[left]-li
  # fallback to conservation for bins inconsistent with bounds
  bad=(q>U[right]-U[left]+1e-6)|(q<L[right]-L[left]-1e-6)
  low=np.maximum(li,q-uo);high=np.minimum(ui,q-lo)
  return np.where(bad,np.where((a==left)&(b==right),q,0),low),np.where(bad,q,high)
 a,b=piece(j,s,np.minimum(e,cuts[j+1])); c,d=piece(k,np.maximum(s,cuts[k]),e)
 full=Q[cuts[k]]-Q[cuts[j+1]]
 return np.where(j==k,a,a+c+full),np.where(j==k,b,b+d+full)
def metrics(lo,hi,y):
 i,j=np.triu_indices(len(y),1); truth=y[i]-y[j]; keep=np.abs(truth)>1e-6;i=i[keep];j=j[keep];truth=truth[keep]
 cert=(lo[i]>hi[j]+1e-6)|(lo[j]>hi[i]+1e-6); wrong=((lo[i]>hi[j]+1e-6)&(truth<0))|((lo[j]>hi[i]+1e-6)&(truth>0));
 return dict(coverage=100*cert.mean(),wrong=int(wrong.sum()),pairs=len(truth),interval_miss=int(((y<lo-1e-5)|(y>hi+1e-5)).sum()),width=np.mean(hi-lo))
def proxy(d,phase):
 x=np.abs(d['torque']*d['speed']); ix=np.unique(np.r_[0,np.arange(phase,len(x),500),len(x)-1]);return np.interp(np.arange(len(x)),ix,x[ix])
def run():
 data=load(); rows=[]; acq=[]; rng=np.random.default_rng(42)
 for name,d in data.items():
  train=[v for k,v in data.items() if k!=name]; p=d['p'];n=len(p); Q=pref(p);b=d['b']; s=b[:-1];e=b[1:];sel=(e-s>=100)&(e-s<=4000);s=s[sel];e=e[sel]; y=Q[e]-Q[s]
  globalcap=max(v['p'].max() for v in train);caps=np.array([max([v['p'][v['state']==i].max() for v in train if np.any(v['state']==i)]+[0]) for i in range(4)])
  # regression on training recordings only; proxy from 1 Hz sampled torque and speed
  xt=np.concatenate([proxy(v,0)[::10] for v in train]);yt=np.concatenate([v['p'][::10] for v in train]); slope,intercept=np.polyfit(xt,yt,1)
  residuals=[v['p']-np.maximum(0,slope*proxy(v,0)+intercept) for v in train]
  # use maximum/minimum training residual by recorded interpolation mode
  rlo=np.array([min([r[v['state']==i].min() for v,r in zip(train,residuals) if np.any(v['state']==i)]+[0]) for i in range(4)])
  rhi=np.array([max([r[v['state']==i].max() for v,r in zip(train,residuals) if np.any(v['state']==i)]+[0]) for i in range(4)])
  for phase in [0,125,250,375]:
   cuts=np.unique(np.r_[0,np.arange(phase,n,500),n]); zeros=np.zeros(n+1);pred=np.maximum(0,slope*proxy(d,phase)+intercept)
   for method,upper,lower in [('conservation',None,None),('global_cap',np.full(n,globalcap),np.zeros(n)),('NC_state_cap',caps[d['state']],np.zeros(n)),('proxy_residual',pred+rhi[d['state']],np.maximum(0,pred+rlo[d['state']]))]:
    U=None if upper is None else pref(upper); L=None if lower is None else pref(lower);lo,hi=bounds(cuts,s,e,Q,U,L)
    rows.append(dict(group=name,phase=phase,method=method,events=len(y),sample_violations=0 if upper is None else int(((p>upper+1e-7)|(p<lower-1e-7)).sum()),**metrics(lo,hi,y)))
   # E09 unknown boundaries, conservative core/outer interval bound, no model assumptions
   for delta in [10,25,50]:
    # nominal event boundaries offset by random jitter, true falls within delta; preserve positive core
    ss=np.clip(s+rng.integers(-delta,delta+1,len(s)),0,n);ee=np.clip(e+rng.integers(-delta,delta+1,len(e)),0,n)
    a=np.minimum(ss+delta,n);z=np.maximum(ee-delta,0);valid=z>a;low=np.zeros(len(s));low[valid]=bounds(cuts,a[valid],z[valid],Q,None,None)[0]
    high=bounds(cuts,np.maximum(0,ss-delta),np.minimum(n,ee+delta),Q,None,None)[1]
    rows.append(dict(group=name,phase=phase,method=f'jitter_{delta*2}ms',events=len(y),sample_violations=0,**metrics(low,high,y)))
   # E10: additional cumulative energy queries, candidate selection uses only known boundaries and initial interval totals
   lo,hi=bounds(cuts,s,e,Q,None,None); i,j=np.triu_indices(len(y),1); ambiguous=(lo[i]<=hi[j]+1e-6)&(lo[j]<=hi[i]+1e-6); degree=np.bincount(np.r_[i[ambiguous],j[ambiguous]],minlength=len(s));
   candidates=np.setdiff1d(np.unique(np.r_[s,e]),cuts); binj=np.searchsorted(cuts,candidates)-1; mass=Q[cuts[binj+1]]-Q[cuts[binj]]
   weights=np.zeros(n+1);np.add.at(weights,s,degree);np.add.at(weights,e,degree)
   # prefer boundaries incident to many unresolved comparisons and energetic bins, but diversify one per bin initially
   score=weights[candidates]*mass; order=np.argsort(-score,kind='stable'); first=[];rest=[];seen=set()
   for o in order:
    if binj[o] in seen:rest.append(o)
    else:first.append(o);seen.add(binj[o])
   order=np.array(first+rest,dtype=int)
   mids=(cuts[:-1]+cuts[1:])//2; mids=np.setdiff1d(mids,cuts)
   for fraction in [.1,.25,.5]:
    budget=min(int((len(cuts)-1)*fraction),len(candidates),len(mids));
    # target, random boundary, high-energy boundary, evenly spaced extra points, exact all-boundaries comparator
    methods={'decision_target':candidates[order[:budget]],'random_boundary':rng.choice(candidates,budget,replace=False),'energy_boundary':candidates[np.argsort(-mass,kind='stable')[:budget]],'uniform_midpoint':mids[np.linspace(0,len(mids)-1,budget,dtype=int)]}
    for method,extra in methods.items():
     cc=np.union1d(cuts,extra);l,h=bounds(cc,s,e,Q,None,None); acq.append(dict(group=name,phase=phase,fraction=fraction,method=method,queries=len(extra),base_reports=len(cuts)-1,**metrics(l,h,y)))
   cc=np.union1d(cuts,candidates);l,h=bounds(cc,s,e,Q,None,None);acq.append(dict(group=name,phase=phase,fraction=-1,method='all_event_boundaries',queries=len(candidates),base_reports=len(cuts)-1,**metrics(l,h,y)))
  print('tested',name,len(y),flush=True)
 pd.DataFrame(rows).to_csv(root/'CNC_E07_E09_results.csv',index=False);pd.DataFrame(acq).to_csv(root/'CNC_E10_results.csv',index=False)
if __name__=='__main__':run()
