"""Matched serial benchmark. Frozen methods; all profiles rerun for adaptive comparators.
Five fast-policy repetitions everywhere; one broad slow-policy run, five on predefined representative groups.
Separate timing from network model; no actual network test.
"""
from CNC_FINAL_robustness import *
import platform,random,gc,signal
try:os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
except (AttributeError,OSError):pass
class TimeLimit(Exception):pass
def alarm(*args):raise TimeLimit()
signal.signal(signal.SIGALRM,alarm)
def methods(c,s,e,Q,k,g):
 d={}
 for name,(rt,bw) in PROFILES.items():
  d['proposed_'+name]=(lambda rt=rt,bw=bw:speculative(c,s,e,Q,k,g,rtt_ms=rt,mbps=bw),'fast',name)
  for label,fn in [('vector',solve_vector),('local',solve_local),('light',solve_light)]:
   d[label+'_'+name]=(lambda rt=rt,bw=bw,fn=fn:fn(c,s,e,Q,k,g,'cost',p=3,B=16,rtt_ms=rt,mbps=bw),'slow',name)
 for b in [1,2,4,8,16]:d['fixed'+str(b)]=(lambda b=b:old.solve(c,s,e,Q,k,g,'bank',p=3,B=b),'slow','all')
 for m in ['pgto','critical_split']:
  def f(m=m):
   r=seq(c,s,e,Q,k,g,m,limit=100000);r['rounds']=r['queries'];return r
  d[m]=(f,'slow','all')
 d['screened_bulk']=(lambda:bulk(c,s,e,Q,k,g,True),'fast','all');d['all_bulk']=(lambda:bulk(c,s,e,Q,k,g,False),'fast','all');d['two_sided_bulk']=(lambda:twoside(c,s,e,Q,k,g),'fast','all')
 return d
if __name__=='__main__':
 verify();cases=pickle.load(open(R/'CNC_FINAL_case_cache.pkl','rb'));path=R/'CNC_FINAL_benchmark.csv';rows=pd.read_csv(path).to_dict('records') if path.exists() else [];done={(r['source'],r['group'],int(r['step']),int(r['k'])) for r in rows};source=sys.argv[1] if len(sys.argv)>1 else 'all';maxgroups=int(sys.argv[2]) if len(sys.argv)>2 else 100;count=0;randomizer=random.Random(2026120803)
 for src,name,Q,s,e,steps in cases:
  if source!='all' and src!=source:continue
  names=[x[1] for x in cases if x[0]==src];repgroup=name in {names[0],names[len(names)//2],names[-1]}
  before=len(rows)
  for step in steps:
   c,g=inputs(Q,step)
   for k in [1,3,5]:
    if (src,name,step,k) in done:continue
    target,og=truth(Q,s,e,k);eligible=og>=g;D=methods(c,s,e,Q,k,g);tasks=[]
    for label,(fn,speed,profile) in D.items():
     reps=5 if speed=='fast' or (repgroup and step==steps[0]) else 1
     for rep in range(reps):tasks.append((label,fn,profile,rep))
    randomizer.shuffle(tasks)
    for label,fn,profile,rep in tasks:
     base=dict(source=src,group=name,step=step,k=k,eligible=eligible,method=label,profile=profile,rep=rep,events=len(s))
     try:
      signal.setitimer(signal.ITIMER_REAL,4.0);start=time.perf_counter_ns();r=fn();elapsed=(time.perf_counter_ns()-start)/1e6;signal.setitimer(signal.ITIMER_REAL,0)
      rows.append(dict(**base,timeout=False,wall_ms=elapsed,**r))
     except TimeLimit:
      signal.setitimer(signal.ITIMER_REAL,0);rows.append(dict(**base,timeout=True,wall_ms=np.nan))
    pd.DataFrame(rows).to_csv(path,index=False)
  if len(rows)>before:count+=1;print(src,name,len(rows),flush=True)
  if count>=maxgroups:break
 print('benchmark records',len(rows),flush=True)
