"""Post-freeze comparison: CAS-PG-inspired endpoint adapter, not ES reproduction."""
import os
for key in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[key]='1'
import numpy as np,pandas as pd,time,pickle,random
from pathlib import Path
from CNC_FINAL_robustness import verify,inputs,truth,PROFILES,bh,top
from CNC_T01_T04 import speculative,local_plan,bulk
from CNC_PMCA import predict
R=Path(__file__).parent

def compress(c,s,e,Q):
 coords=np.unique(np.r_[c,s,e]);return coords,np.searchsorted(coords,c),np.searchsorted(coords,s),np.searchsorted(coords,e),Q[coords]

def adapted(c0,s,e,Q,k,gamma,rule='row'):
 coords,c,s,e,raw=compress(c0,s,e,Q);obs=np.full(len(coords),np.nan);obs[c]=raw[c];trace=[];fallback=0
 while True:
  l,h=bh(c,s,e,obs);a,x,y,g=top(l,h,k)
  if g>=gamma:break
  # Mirror CAS-PG optimistic lower-loss selection for maximization of energy.
  A=np.argsort(-h,kind='stable')[:k];B=np.setdiff1d(np.arange(len(s)),A);i=A[np.argmin(l[A])];j=B[np.argmax(h[B])]
  row=i;z=np.setdiff1d([s[row],e[row]],c)
  if not len(z):row=j;z=np.setdiff1d([s[row],e[row]],c)
  if rule=='pair':z=np.setdiff1d([s[i],e[i],s[j],e[j]],c)
  if not len(z):
   z=np.setdiff1d(np.unique(np.r_[s,e]),c)
   if not len(z):break
   # Positive-margin stopping may fail when both blockers are exact.
   fallback+=1;pick=z[0]
  else:
   pred=predict(coords[c],obs[c],coords,'trend');scores=[]
   for v in z:
    cc=np.union1d(c,[v]);L,H=bh(cc,s,e,pred)
    score=(h[row]-H[row]) if rule=='row' else (L[i]-l[i]+h[j]-H[j])
    scores.append((score,-pred[v],-int(v)))
   pick=z[max(range(len(z)),key=lambda t:scores[t])]
  c=np.union1d(c,[pick]);obs[pick]=raw[pick];trace.append(int(coords[pick]))
 target=set(np.argsort(-(raw[e]-raw[s]),kind='stable')[:k]);return dict(queries=len(trace),rounds=len(trace),cert=int(g>=gamma),wrong=int(g>=gamma and set(a)!=target),trace=';'.join(map(str,trace)),fallback=fallback)

def free_prune(c,s,e,pred,k,z0):
 z=np.intersect1d(local_plan(c,s,e,pred,k),z0);cc=np.union1d(c,z);L,H=bh(cc,s,e,pred);a,_,_,gap=top(L,H,k)
 if gap<1:return np.array([],int),0,0
 old=len(z);w=np.zeros(len(s),bool);w[a]=True
 if len(z):
  j=np.searchsorted(cc,z);mass=pred[cc[j+1]]-pred[cc[j-1]]
  for v in z[np.lexsort((z,mass))]:
   trial=cc[cc!=v];L,H=bh(trial,s,e,pred)
   if L[w].min()-H[~w].max()>=1:cc=trial
 return np.setdiff1d(cc,c),old,1

def free_policy(c0,s,e,Q,k,gamma,rt,bw):
 coords,c,s,e,raw=compress(c0,s,e,Q);obs=np.full(len(coords),np.nan);obs[c]=raw[c];l,h=bh(c,s,e,obs);a,_,_,g=top(l,h,k);trace=[];r=0;old=0;new=0;valid=0;sent=0;success=0;predslack=np.nan;err=np.nan;error_sufficient=0
 if g<gamma:
  keep=h>=np.partition(l,-k)[-k]-gamma;z0=np.setdiff1d(np.unique(np.r_[s[keep],e[keep]]),c);fixed=40+rt*bw*125
  if 16*len(z0)>fixed:
   pred=predict(coords[c],(obs[c]-obs[c[0]])/gamma,coords,'trend');plan,old,valid=free_prune(c,s,e,pred,k,z0);new=len(plan)
   L,H=bh(np.union1d(c,plan),s,e,pred);predgap=top(L,H,k)[3]
   if len(plan) and predgap>=1 and 16*(len(z0)-len(plan))>fixed:
    predslack=(predgap-1)*gamma
    origin=obs[c[0]];c=np.union1d(c,plan);r+=1;sent=1;trace.extend(coords[plan].tolist());obs[c]=raw[c]
    # Post-purchase diagnostic, never an input to routing.
    err=float(np.max(np.abs(raw[plan]-origin-gamma*pred[plan])));error_sufficient=int(predslack>=4*err+1e-9)
    l,h=bh(c,s,e,obs);a,_,_,g=top(l,h,k);success=int(g>=gamma)
  if g<gamma:
   keep=h>=np.partition(l,-k)[-k]-gamma;z=np.intersect1d(np.setdiff1d(np.unique(np.r_[s[keep],e[keep]]),c),z0)
   if len(z):c=np.union1d(c,z);r+=1;trace.extend(coords[z].tolist());obs[c]=raw[c];l,h=bh(c,s,e,obs);a,_,_,g=top(l,h,k)
 target=set(np.argsort(-(raw[e]-raw[s]),kind='stable')[:k]);return dict(queries=len(trace),rounds=r,cert=int(g>=gamma),wrong=int(g>=gamma and set(a)!=target),trace=';'.join(map(str,trace)),oldplan=old,newplan=new,validplan=valid,firstsent=sent,firstsuccess=success,predslack=predslack,pred_error=err,error_sufficient=error_sufficient)

def run():
 verify();cases=pickle.load(open(R/'CNC_FINAL_case_cache.pkl','rb'));rows=[];rng=random.Random(81025)
 try:os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
 except OSError:pass
 for src,name,Q,s,e,steps in cases:
  for step in steps:
   c,g=inputs(Q,step)
   for k in [1,3,5]:
    _,og=truth(Q,s,e,k);eligible=og>=g;tasks=[]
    for rep in range(3):
     # Sequential adapter run once on every case; cheap policies repeated.
     if rep==0:tasks.extend([('CAS-PG-endpoint','all',rep,lambda:adapted(c,s,e,Q,k,g,'row')),('CAS-pair-endpoint','all',rep,lambda:adapted(c,s,e,Q,k,g,'pair'))])
     tasks.append(('screened_bulk','all',rep,lambda:bulk(c,s,e,Q,k,g,True)))
     for pf,(rt,bw) in PROFILES.items():tasks.extend([('frozen',pf,rep,lambda rt=rt,bw=bw:speculative(c,s,e,Q,k,g,rtt_ms=rt,mbps=bw)),('free_threshold',pf,rep,lambda rt=rt,bw=bw:free_policy(c,s,e,Q,k,g,rt,bw))])
    rng.shuffle(tasks)
    for m,pf,rep,fn in tasks:
     t=time.perf_counter_ns();d=fn();elapsed=(time.perf_counter_ns()-t)/1e6;d['wall_ms']=elapsed;rows.append(dict(source=src,group=name,step=step,k=k,eligible=eligible,method=m,profile=pf,rep=rep,**d))
  pd.DataFrame(rows).to_csv(R/'CNC_V3_comparison.csv',index=False);print(src,name,len(rows),flush=True)
 print('done',len(rows),flush=True)
if __name__=='__main__':run()
