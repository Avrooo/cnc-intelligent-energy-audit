from CNC_V3_comparison import *

def cas_plan(c,s,e,pred,k,z0,rule='row'):
 cc=c.copy();p=[]
 while True:
  l,h=bh(cc,s,e,pred);a,x,y,g=top(l,h,k)
  if g>=1:return np.array(sorted(p),int)
  z=np.setdiff1d(z0,cc)
  if not len(z):return np.array([],int)
  A=np.argsort(-h,kind='stable')[:k];B=np.setdiff1d(np.arange(len(s)),A);i=A[np.argmin(l[A])];j=B[np.argmax(h[B])]
  row=i;v=np.intersect1d([s[row],e[row]],z)
  if not len(v):row=j;v=np.intersect1d([s[row],e[row]],z)
  if rule=='pair':v=np.intersect1d([s[i],e[i],s[j],e[j]],z)
  if not len(v):pick=z[0]
  else:
   scores=[]
   for b in v:
    L,H=bh(np.union1d(cc,[b]),s,e,pred);score=h[row]-H[row] if rule=='row' else L[i]-l[i]+h[j]-H[j];scores.append((score,-pred[b],-int(b)))
   pick=v[max(range(len(v)),key=lambda t:scores[t])]
  cc=np.union1d(cc,[pick]);p.append(pick)

def batched(c0,s,e,Q,k,gamma,rt,bw,rule='row'):
 coords,c,s,e,raw=compress(c0,s,e,Q);obs=np.full(len(coords),np.nan);obs[c]=raw[c];l,h=bh(c,s,e,obs);a,_,_,g=top(l,h,k);trace=[];r=0;sent=0;success=0;pl=0
 if g<gamma:
  keep=h>=np.partition(l,-k)[-k]-gamma;z0=np.setdiff1d(np.unique(np.r_[s[keep],e[keep]]),c);fixed=40+rt*bw*125
  if 16*len(z0)>fixed:
   pred=predict(coords[c],(obs[c]-obs[c[0]])/gamma,coords,'trend')
   if top(*bh(np.union1d(c,z0),s,e,pred),k)[3]>=1:
    plan=cas_plan(c,s,e,pred,k,z0,rule);pl=len(plan)
    if len(plan) and 16*(len(z0)-len(plan))>fixed and top(*bh(np.union1d(c,plan),s,e,pred),k)[3]>=1:
     c=np.union1d(c,plan);r+=1;sent=1;trace.extend(coords[plan].tolist());obs[c]=raw[c];l,h=bh(c,s,e,obs);a,_,_,g=top(l,h,k);success=int(g>=gamma)
  if g<gamma:
   keep=h>=np.partition(l,-k)[-k]-gamma;z=np.intersect1d(np.setdiff1d(np.unique(np.r_[s[keep],e[keep]]),c),z0)
   if len(z):c=np.union1d(c,z);r+=1;trace.extend(coords[z].tolist());obs[c]=raw[c];l,h=bh(c,s,e,obs);a,_,_,g=top(l,h,k)
 target=set(np.argsort(-(raw[e]-raw[s]),kind='stable')[:k]);return dict(queries=len(trace),rounds=r,cert=int(g>=gamma),wrong=int(g>=gamma and set(a)!=target),trace=';'.join(map(str,trace)),firstsent=sent,firstsuccess=success,planlen=pl)

if __name__=='__main__':
 verify();cases=pickle.load(open(R/'CNC_FINAL_case_cache.pkl','rb'));rows=[];rng=random.Random(81026)
 try:os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
 except OSError:pass
 for src,name,Q,s,e,steps in cases:
  for step in steps:
   c,g=inputs(Q,step)
   for k in [1,3,5]:
    _,og=truth(Q,s,e,k);eligible=og>=g;tasks=[]
    for rep in range(3):
     for pf,(rt,bw) in PROFILES.items():
      for rule in ['row','pair']:
       tasks.append(('CAS-batch-'+rule,pf,rep,lambda rt=rt,bw=bw,rule=rule:batched(c,s,e,Q,k,g,rt,bw,rule)))
    rng.shuffle(tasks)
    for m,pf,rep,fn in tasks:
     t=time.perf_counter_ns();d=fn();elapsed=(time.perf_counter_ns()-t)/1e6;rows.append(dict(source=src,group=name,step=step,k=k,eligible=eligible,method=m,profile=pf,rep=rep,wall_ms=elapsed,**d))
  pd.DataFrame(rows).to_csv(R/'CNC_V3_batch.csv',index=False);print(src,name,len(rows),flush=True)
 print('done',len(rows))
