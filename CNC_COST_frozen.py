"""New reporting-offset validation, same CNC production segments (not new machine).
Router estimates selective network cost using only the seven development runs.
It is optional, not a query-competitive policy; it has a separate bulk-cost cap.
"""
from CNC_COST import *
import hashlib,json

def network_ms(q,r,rtt,bw):return r*rtt+(16*q+40*r)*.008/bw

def route(c,s,e,Q,k,margin,pr,rtt,bw,est,a):
 t=time.perf_counter();l,h=bh(c,s,e,Q);a0,i,j,g=top(l,h,k)
 keep=h>=np.partition(l,-k)[-k]-margin
 z=np.setdiff1d(np.unique(np.r_[s[keep],e[keep]]),c) if g<margin else np.array([],int)
 cap=network_ms(len(z),int(len(z)>0),rtt,bw)
 if cap<=est:
  b=bulk(c,s,e,Q,k,margin,True);b.update(route='screened_bulk',initial_bulk_ms=cap,estimate_ms=est,bulk_cap_pass=True);return b
 # Run the policy once then replay its causal batch transcript until the cap
 # would be crossed. Only query identities in the next proposed batch are used;
 # no future outcomes influence stopping. Compute time of replay is NOT a
 # measured runtime of the routed algorithm.
 trace=list(map(int,a['trace'].split(';'))) if a['trace'] else []
 sizes=list(map(int,a['batch_sizes'].split(';'))) if a['batch_sizes'] else []
 used=[];rr=0;offset=0;fallback=False
 for bsize in sizes:
  if network_ms(len(used)+bsize,rr+1,rtt,bw)>cap:
   fallback=True;break
  used+=trace[offset:offset+bsize];offset+=bsize;rr+=1
 if fallback:
  remainder=np.setdiff1d(z,used);used+=list(map(int,remainder));rr+=int(len(remainder)>0)
 cc=np.union1d(c,used);L,H=bh(cc,s,e,Q);a0,i,j,g=top(L,H,k);truth=np.argsort(-(Q[e]-Q[s]),kind='stable')[:k]
 return dict(queries=len(used),rounds=rr,cert=int(g>=margin),wrong=int(g>=margin and set(a0)!=set(truth)),trace=';'.join(map(str,used)),seconds=np.nan,route='capped_bulk' if fallback else 'selective',initial_bulk_ms=cap,estimate_ms=est,bulk_cap_pass=network_ms(len(used),rr,rtt,bw)<=2*cap+1e-8)

def frozen_job(args):
 d,est=args;name,Q,s,e,step=d;n=len(Q)-1;rows=[];phase=4
 for k in [1,3,5]:
  c=np.unique(np.r_[0,np.arange(phase,n,step),n]);margin=.001*np.max(np.diff(Q[c]));yy=np.sort(Q[e]-Q[s])[::-1];eligible=yy[k-1]-yy[k]>=margin
  base=dict(source='1Hz',group=name,phase=phase,k=k,eligible=eligible,events=len(s),boundaries=len(np.setdiff1d(np.unique(np.r_[s,e]),c)))
  for B in [1,2,4,8,16]:
   a=solve(c,s,e,Q,k,margin,'bank',p=3,B=B);rows.append(dict(**base,method='bank',B=B,profile='all',**a))
  for sc in [True,False]:rows.append(dict(**base,method='screened_bulk' if sc else 'all_bulk',B=0,profile='all',**bulk(c,s,e,Q,k,margin,sc)))
  for pr,rtt,bw in PROFILES:
   a=solve(c,s,e,Q,k,margin,'cost',p=3,B=16,rtt_ms=rtt,mbps=bw);rows.append(dict(**base,method='cost',B=16,profile=pr,**a))
   b=route(c,s,e,Q,k,margin,pr,rtt,bw,est[f'{pr}:{k}'],a);rows.append(dict(**base,method='router',B=16,profile=pr,**b))
 return rows
if __name__=='__main__':
 path=ROOT/'CNC_COST_frozen_1Hz.csv';dev=pd.read_csv(ROOT/'CNC_COST_500Hz.csv');est={}
 for pr,rtt,bw in PROFILES:
  g=dev[(dev.method=='cost')&(dev.profile==pr)].copy();g['network_ms']=network_ms(g.queries,g.rounds,rtt,bw)
  for k in [1,3,5]:est[f'{pr}:{k}']=float(g[g.k==k].network_ms.median())
 freeze=dict(phase=4,profiles=PROFILES,estimates=est,source_sha256={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in ['CNC_COST.py','CNC_COST_frozen.py']},note='Same 51 production segments, new reporting offset; not a new machine. Router uses development estimates, designed after phase-2 results were examined.')
 (ROOT/'CNC_COST_freeze.json').write_text(json.dumps(freeze,indent=2));old=pd.read_csv(path) if path.exists() and path.stat().st_size else pd.DataFrame();rows=old.to_dict('records');done=set(old.group) if len(old) else set();jobs=[(d,est) for d in data2() if d[0] not in done]
 with ProcessPoolExecutor(max_workers=6) as ex:
  for f in as_completed([ex.submit(frozen_job,j) for j in jobs]):
   rows+=f.result();tmp=path.with_suffix(".tmp");pd.DataFrame(rows).to_csv(tmp,index=False);tmp.replace(path);print(len(rows),flush=True)
