"""Independent final verification; does not modify any frozen files."""
import itertools, json, hashlib, pickle, time
from pathlib import Path
import numpy as np,pandas as pd
from CNC_T01_T04 import speculative,bulk,bh,top,predict
R=Path('/mnt/data'); rng=np.random.default_rng(2026120811)
freeze=json.load(open(R/'CNC_MICHIGAN_freeze.json'))['sha256']; assert all(hashlib.sha256((R/k).read_bytes()).hexdigest()==v for k,v in freeze.items())
checks={'frozen_hashes':len(freeze),'exhaustive_states':0,'pair_extrema':0,'monotone_refinements':0,'two_round_cases':0,'first_batch_nonanticipation':0,'prediction_feasible':0,'clock_coupled_cases':0,'reserved_transcripts':0,'stored_benchmark_rows':0,'stored_robust_rows':0}
world=np.array(list(itertools.product(range(3),repeat=6))); worlds=np.c_[np.zeros(len(world),int),world.cumsum(1)]
for it in range(180):
 Q=worlds[rng.integers(len(worlds))]; c=np.unique(np.r_[0,rng.choice(np.arange(1,6),2,False),6]); s=np.array([0,2,4]);e=np.array([2,4,6]); k=1+it%2;g=1.
 W=worlds[(worlds[:,c]==Q[c]).all(1)]; Y=W[:,e]-W[:,s]; l,h=bh(c,s,e,Q); assert np.all(Y.min(0)>=l) and np.all(Y.max(0)<=h)
 # Pair extrema under unrestricted nonnegative mass: explicit per-bin objective minimum.
 for i,j in itertools.permutations(range(3),2):
  coef=((np.arange(6)>=s[i])&(np.arange(6)<e[i])).astype(int)-((np.arange(6)>=s[j])&(np.arange(6)<e[j])).astype(int)
  mn=sum((Q[b]-Q[a])*coef[a:b].min() for a,b in zip(c[:-1],c[1:]));assert mn==l[i]-h[j];checks['pair_extrema']+=1
 checks['exhaustive_states']+=len(W)
 for v in np.setdiff1d(np.arange(7),c):
  ll,hh=bh(np.union1d(c,[v]),s,e,Q);assert np.all(ll>=l) and np.all(hh<=h);checks['monotone_refinements']+=1
 pred=predict(c,Q[c],np.arange(7),'trend');assert np.allclose(pred[c],Q[c]) and np.all(np.diff(pred)>=-1e-12);checks['prediction_feasible']+=1
 # Scaled payload/network profile makes speculative requests possible even on small worlds.
 for rt,bw in [(0.,.001),(.1,.1),(50.,10.)]:
  base=bulk(c,s,e,Q,k,g,True);res=speculative(c,s,e,Q,k,g,rt,bw);parse=lambda x:[int(v) for v in x['trace'].split(';') if v];z=parse(res);b=parse(base);yy=np.sort(Q[e]-Q[s])[::-1];assert res['cert']==int(yy[k-1]-yy[k]>=g) and not res['wrong'] and set(z)<=set(b) and len(z)==len(set(z)) and res['rounds']<=2
  cost=lambda r:rt*r['rounds']+8*(16*r['queries']+40*r['rounds'])/(1000*bw);assert cost(res)<=cost(base)+rt+320/(1000*bw)+1e-8;checks['two_round_cases']+=1
  alt=W[rng.integers(len(W))];other=speculative(c,s,e,alt,k,g,rt,bw);assert other['firstsent']==res['firstsent'] and other['planlen']==res['planlen'];assert parse(other)[:res['planlen']]==z[:res['planlen']];checks['first_batch_nonanticipation']+=1
 # Discrete common-shift pair extrema, including partial observations.
 Q=np.r_[0,rng.integers(0,5,12).cumsum()];c=np.array([0,3,6,9,12]);s=np.array([2,6]);e=np.array([5,9]);shift=np.arange(-2,3);gap=[];lo=[];hi=[]
 for t in shift:
  l,h=bh(c,s+t,e+t,Q);lo.append(l[0]);hi.append(h[1]);coef=((np.arange(12)>=s[0]+t)&(np.arange(12)<e[0]+t)).astype(int)-((np.arange(12)>=s[1]+t)&(np.arange(12)<e[1]+t)).astype(int);mn=sum((Q[b]-Q[a])*coef[a:b].min() for a,b in zip(c[:-1],c[1:]));assert mn==l[0]-h[1];gap.append(mn)
 assert min(lo)-max(hi)<=min(gap);checks['clock_coupled_cases']+=1
# Replay actual stored reserved transcript against raw derived cumulative data.
cases=pickle.load(open(R/'CNC_FINAL_case_cache.pkl','rb')); lookup={(src,name):(Q,s,e) for src,name,Q,s,e,steps in cases};d=pd.read_csv(R/'CNC_FINAL_benchmark.csv');assert len(d)==9156 and not d.timeout.any() and d.wrong.sum()==0 and (d.cert==d.eligible.astype(int)).all();checks['stored_benchmark_rows']=len(d)
for key,gp in d.groupby(['source','group','step','k']):
 src,name,step,k=key;Q,s,e=lookup[src,name];n=len(Q)-1;c=np.unique(np.r_[0,np.arange(0,n,step),n]);gamma=.001*np.max(np.diff(Q[c]));b=bulk(c,s,e,Q,k,gamma,True);B=set(int(x) for x in b['trace'].split(';') if x)
 for r in gp[gp.method.str.startswith('proposed')].itertuples():
  z=[] if pd.isna(r.trace) else list(map(int,str(r.trace).split(';')));cc=np.union1d(c,z).astype(int);l,h=bh(cc,s,e,Q);a,_,_,gap=top(l,h,k);y=np.argsort(-(Q[e]-Q[s]),kind='stable')[:k];assert set(z)<=B and len(z)==len(set(z))==r.queries and r.rounds<=2 and (gap>=gamma)==bool(r.cert) and (not r.cert or set(a)==set(y));checks['reserved_transcripts']+=1
u=pd.read_csv(R/'CNC_U_results.csv');assert len(u)==21504 and u.wrong.sum()==0 and (u.cert<=u.full_cert).all();checks['stored_robust_rows']=len(u)
print(json.dumps(checks,indent=2));(R/'CNC_U05_audit_results.json').write_text(json.dumps(checks,indent=2))
