from CNC_V3_comparison import *
from CNC_LIGHT import endpoint_plan
import inspect

def direct_prune(c,s,e,pred,k,z0):
 # One deletion pass over the original sufficient endpoint plan; no fixed-threshold deletion pass.
 z=np.intersect1d(endpoint_plan(c,s,e,pred,k),z0);cc=np.union1d(c,z);L,H=bh(cc,s,e,pred);a,_,_,gap=top(L,H,k)
 if gap<1:return np.array([],int),0,0
 old=len(z);w=np.zeros(len(s),bool);w[a]=True
 if len(z):
  j=np.searchsorted(cc,z);mass=pred[cc[j+1]]-pred[cc[j-1]]
  for v in z[np.lexsort((z,mass))]:
   trial=cc[cc!=v];L,H=bh(trial,s,e,pred)
   if L[w].min()-H[~w].max()>=1:cc=trial
 return np.setdiff1d(cc,c),old,1
exec(inspect.getsource(free_policy).replace('def free_policy(','def direct_policy(').replace('free_prune(c,s,e,pred,k,z0)','direct_prune(c,s,e,pred,k,z0)'),globals())
if __name__=='__main__':
 verify();cases=pickle.load(open(R/'CNC_FINAL_case_cache.pkl','rb'));rows=[];rng=random.Random(81027)
 try:os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
 except OSError:pass
 for src,name,Q,s,e,steps in cases:
  for step in steps:
   c,g=inputs(Q,step)
   for k in [1,3,5]:
    _,og=truth(Q,s,e,k);eligible=og>=g;tasks=[]
    for rep in range(3):
     for pf,(rt,bw) in PROFILES.items():
      tasks.extend([('direct_prune',pf,rep,lambda rt=rt,bw=bw:direct_policy(c,s,e,Q,k,g,rt,bw)),('frozen_repeat',pf,rep,lambda rt=rt,bw=bw:speculative(c,s,e,Q,k,g,rtt_ms=rt,mbps=bw))])
    rng.shuffle(tasks)
    for m,pf,rep,fn in tasks:
     t=time.perf_counter_ns();d=fn();elapsed=(time.perf_counter_ns()-t)/1e6;rows.append(dict(source=src,group=name,step=step,k=k,eligible=eligible,method=m,profile=pf,rep=rep,wall_ms=elapsed,**d))
  pd.DataFrame(rows).to_csv(R/'CNC_V3_direct.csv',index=False);print(src,name,len(rows),flush=True)
 print('done',len(rows))
