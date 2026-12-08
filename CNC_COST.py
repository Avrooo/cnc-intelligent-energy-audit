import numpy as np,pandas as pd,time,itertools
from scipy.optimize import milp,Bounds,LinearConstraint
from scipy.sparse import coo_matrix
from CNC_E11_E17 import data1,data2,bh,top,score_split,TOL,ROOT,exact
from CNC_transfer_frozen import look

def plan_unit(c,s,e,Q,k,cache=None,stats=None):
 y=Q[e]-Q[s]; win=np.argsort(-y,kind='stable')[:k]; mask=np.zeros(len(s),bool);mask[win]=1
 l,h=bh(c,s,e,Q); z=np.setdiff1d(np.unique(np.r_[s,e]),c)
 if top(l,h,k)[3]>=1:return np.array([],int)
 active=mask|(h>=np.partition(l,-k)[-k]-1);ss=s[active];ee=e[active];ww=mask[active];ll=l[active];hh=h[active];N=len(ss)
 stats["rows"]+=N
 bins=np.unique(np.r_[np.searchsorted(c,ss,side='right')-1,np.searchsorted(c,ee,side='left')-1]);opts=[];groups=[];changes=[]
 for b in bins:
  A,B=c[b:b+2];mass=Q[B]-Q[A];key=(A,B)
  if mass<=0:continue
  if cache is not None and key in cache:
   idx0,oldinside,parts=cache[key];stats['hits']+=1
  else:
   zz=z[np.searchsorted(z,A,'right'):np.searchsorted(z,B,'left')]
   if not len(zz):continue
   idx0=np.flatnonzero((s<B)&(e>A));sl=s[idx0];er=e[idx0];oldinside=(sl<=A)&(B<=er);parts=[]
   for n in range(1,len(zz)+1):
    for sub in itertools.combinations(zz,n):
     cc=np.r_[A,sub,B];aa=cc[:-1];bb=cc[1:];parts.append((sub,cc,(sl[:,None]<=aa)&(bb<=er[:,None]),(sl[:,None]<bb)&(er[:,None]>aa)))
   if cache is not None:cache[key]=(idx0,oldinside,parts)
   stats['misses']+=1
  keep0=active[idx0];idx=np.searchsorted(np.flatnonzero(active),idx0[keep0]);w=ww[idx];oldL=mass*oldinside[keep0];group=[]
  for sub,cc,Lin,Hin in parts:
   m=np.diff(Q[cc]);L=Lin[keep0]@m;H=Hin[keep0]@m;gain=np.where(w,L-oldL,mass-H);keep=gain>1e-12
   if not keep.any():continue
   group.append(len(opts));opts.append(sub);changes.append((idx[keep],gain[keep]))
  if group:groups.append(group)
 M=len(opts);stats["options"]+=M;r=[];col=[];val=[];cost=[]
 for j,(ids,gains) in enumerate(changes):
  r.extend(ids);col.extend([j]*len(ids));val.extend(gains);cost.append(len(opts[j]))
 r.extend(range(N));col.extend([M]*N);val.extend(np.where(ww,-1.,1.));cost.append(0.)
 for j,g in enumerate(groups):r.extend([N+j]*len(g));col.extend(g);val.extend([1.]*len(g))
 A=coo_matrix((val,(r,col)),shape=(N+len(groups),M+1)).tocsc()
 low=np.r_[np.where(ww,-ll,hh)+.5,np.full(len(groups),-np.inf)];high=np.r_[np.full(N,np.inf),np.ones(len(groups))]
 t=time.perf_counter();res=milp(cost,integrality=np.r_[np.ones(M),0],bounds=Bounds(np.zeros(M+1),np.r_[np.ones(M),np.inf]),constraints=LinearConstraint(A,low,high),options={'time_limit':.25,'mip_rel_gap':0.,'presolve':False});elapsed=time.perf_counter()-t;stats["solver_seconds"]+=elapsed;stats["nonoptimal"]+=int(res.status!=0)
 if res.x is None:return np.array([],int)
 extra=np.array([x for j in np.flatnonzero(res.x[:M]>.5) for x in opts[j]],int);cc=np.union1d(c,extra);L,H=bh(cc,s,e,Q);a,x,j,g=top(L,H,k)
 return extra if g>=1 and set(a)==set(win) else np.array([],int)


from CNC_PMCA import predict
from CNC_V01_V02_V06 import witness
from concurrent.futures import ProcessPoolExecutor,as_completed
METHODS=['critical_width','critical_split','pgto','cas_margin','pmca','accelerated','hybrid','guarded','prefix_witness','witness']
from CNC_W01_W03 import family
def solve(c0,s,e,Q,k,margin,method,limit=100000,p=3,B=1,rtt_ms=1.,mbps=1.):
 coords=np.unique(np.r_[c0,s,e]);c=np.searchsorted(coords,c0);s=np.searchsorted(coords,s);e=np.searchsorted(coords,e);real=(Q[coords]-Q[c0[0]])/margin
 z=np.setdiff1d(np.unique(np.r_[s,e]),c);q=0;calls=0;fall=0;pending=[];W=np.array([],int);count=0;prefix=[];wr=0;plen=0;maxw=0;stats=dict(rows=0,hits=0,misses=0,options=0,solver_seconds=0.,nonoptimal=0);cache={};t=time.perf_counter();trace=[]; R=set(); bank=[]; outside=0; forced=0; rounds=0; checks=0; fails=0; sizes=[]
 while True:
  obs=np.full(len(coords),np.nan);obs[c]=real[c];l,h=bh(c,s,e,obs);a,i,j,g=top(l,h,k);cert=g>=1
  if cert or not len(z) or q>=limit:break
  now,_=witness(c,s,e,obs,k)
  if not len(now):break
  pred=predict(coords[c],obs[c],coords,'trend');v=None
  b=np.searchsorted(c,z)-1;mass=obs[c[b+1]]-obs[c[b]];pair=np.isin(z,[s[i],e[i],s[j],e[j]])*mass
  def greedy(m):
   oq=np.full(coords[-1]+1,np.nan);oq[coords[c]]=obs[c]
   if m=='critical_width':score=pair
   elif m=='critical_split':score=score_split(coords[c],coords[z],coords[s],coords[e],oq,i,j)
   else:score=look(coords[c],coords[z],coords[s],coords[e],oq,l,h,k,'pred_threshold')
   if np.max(score)<=1e-10:score=pair
   return int(z[np.lexsort((z,-mass,-score))[0]])
  if method=='prefix_witness' and q==0:
   prefix=list(plan_unit(c,s,e,pred,k,cache,stats));calls+=1;plen=len(prefix)
  if method=='prefix_witness' and prefix:v=int(prefix.pop(0))
  elif method in ('guarded','witness','prefix_witness'):
   if not len(np.setdiff1d(W,c)):
    W=now.copy();count=0;wr+=1;maxw=max(maxw,len(W))
   if method!='guarded' or count>=p:v=int(np.setdiff1d(W,c)[0]);count+=1
  chosen=np.array([],int)
  if v is None:
   if method in ('critical_width','critical_split','pgto'):v=greedy(method)
   elif method=='cas_margin':
    w=(s[i]<c[b+1])&(e[i]>c[b])&~((s[i]<=c[b])&(c[b+1]<=e[i]))&(mass>0);r=i if w.any() else j
    w=(s[r]<c[b+1])&(e[r]>c[b])&~((s[r]<=c[b])&(c[b+1]<=e[r]))&(mass>0);ix=np.flatnonzero(w);score=np.full(len(z),-np.inf)
    for u in ix:
     L,H=bh(np.union1d(c,[z[u]]),s[r:r+1],e[r:r+1],pred);score[u]=L[0]-l[r] if r==i else h[r]-H[0]
    if not len(ix):v=greedy('critical_split')
    else:
     if np.max(score)<=1e-10:score[ix]=mass[ix]*np.isin(z[ix],[s[r],e[r]])
     v=int(z[np.lexsort((z,-mass,-score))[0]])
   elif method in ('hybrid','guarded','bank','overlap','light','cost') and (method=='light' or (method!='cost' and (k==1 or len(now)<=2))):v=greedy('critical_split');pending=[]
   else:
    chosen=np.array([],int)
    if method in ('accelerated','hybrid','guarded','bank','overlap','cost') and len(pending):
     L,H=bh(np.union1d(c,pending),s,e,pred)
     if top(L,H,k)[3]>=1:chosen=np.array(pending,int)
    if not len(chosen):chosen=plan_unit(c,s,e,pred,k,cache,stats);calls+=1
    if len(chosen):
     pp=pred[e]-pred[s];win=np.argsort(-pp,kind='stable')[:k];w=np.zeros(len(s),bool);w[win]=True;tau=(pp[w].min()+pp[~w].max())/2
     active=np.where(w,l<tau+.5,h>tau-.5);ss=s[active];ee=e[active];ww=w[active];base=np.maximum(np.where(ww,tau+.5-l[active],h[active]-tau+.5),0).sum();gains=[]
     for u in chosen:
      L,H=bh(np.union1d(c,[u]),ss,ee,pred);gains.append(base-np.maximum(np.where(ww,tau+.5-L,H-tau+.5),0).sum())
     b2=np.searchsorted(c,chosen)-1;mm=obs[c[b2+1]]-obs[c[b2]];v=int(chosen[np.lexsort((chosen,-mm,-np.array(gains)))[0]]);pending=[int(u) for u in chosen if u!=v]
    else:v=greedy('pgto');pending=[];fall+=1
   if method=='guarded':count+=1
  # Bank disjoint necessary sets. Predicted certificates must hit any unhit banked witness.
  F=None
  def fam():
   nonlocal F
   if F is None:F=family(c,s,e,obs,k,multi=True)[0]
   return F
  if len(chosen):
   for W0 in bank:
    if not set(c).intersection(W0):
     checks+=1
     if not set(chosen).intersection(W0):fails+=1;chosen=np.array([],int);pending=[];v=greedy('critical_split');break
  score=pair
  rank=[int(v)]+[int(u) for u in pending if u!=v]+[int(u) for u in z[np.lexsort((z,-mass,-score))] if u!=v and u not in pending]
  planned=set([int(v)]+pending) if len(chosen) else {int(v)}
  selected=[];avail=set(map(int,z))
  cap=B
  if method=='cost':
   # Evaluate prefixes of the predicted certificate using only feasible predictions.
   # Two shape proxies; progress is reduction of threshold violations, normalized
   # separately per scenario, with a small penalty for longer stale plans.
   pref=[u for u in rank if u in planned][:B]
   if not pref:pref=[int(v)]
   gains=np.zeros(len(pref));
   for pp in (pred,predict(coords[c],obs[c],coords,'uniform')):
    pe=pp[e]-pp[s];win=np.argsort(-pe,kind='stable')[:k];mask=np.zeros(len(s),bool);mask[win]=True
    tau=(pe[win].min()+pe[~mask].max())/2
    def loss(L,H):return np.maximum(np.where(mask,tau+.5-L,H-tau+.5),0).sum()
    base=loss(l,h)
    if base>1e-12:
     for t0 in range(len(pref)):
      L,H=bh(np.union1d(c,pref[:t0+1]),s,e,pp)
      gains[t0]+=max(0.,1-loss(L,H)/base)/2
   # Costs in equivalent bytes; includes one application request/response.
   fixed=40.+rtt_ms*mbps*125.
   sizes0=np.arange(1,len(pref)+1)
   utility=gains/(fixed+16.*sizes0)/(1.+.02*(sizes0-1))
   cap=int(sizes0[np.argmax(utility)]) if np.max(utility)>0 else 1
  for _ in range(min(cap,limit-q)):
   if not avail or (selected and not (planned&avail)):break
   candidates=[u for u in rank if u in avail];v=candidates[0]
   if method=='light' or (method=='overlap' and planned&avail):
    FF=[w for w in fam() if not set(w).intersection(selected)];pool=candidates if method=='light' else [u for u in candidates if u in planned]
    if FF:v=max(pool,key=lambda u:sum(u in w for w in FF))
   if v not in R and outside>=p*len(bank):
    for w0 in sorted(fam(),key=len):
     w0=set(map(int,w0))
     if w0 and not w0.intersection(R) and not w0.intersection(selected):R.update(w0);bank.append(w0)
    if v not in R and outside>=p*len(bank):
     reserve=R&avail
     if not reserve:break
     v=next(u for u in candidates if u in reserve);forced+=1
   if v not in R:outside+=1
   selected.append(v);avail.remove(v)
  if not selected:break
  trace.extend(int(coords[u]) for u in selected);c=np.union1d(c,selected);z=np.setdiff1d(z,selected);q+=len(selected);pending=[u for u in pending if u not in selected];rounds+=1;sizes.append(len(selected))
 truth=np.argsort(-(real[e]-real[s]),kind='stable')[:k]
 return dict(queries=q,cert=int(cert),wrong=int(cert and set(a)!=set(truth)),plans=calls,fallback=fall,witness_rounds=wr,maxw=maxw,prefix_len=plen,seconds=time.perf_counter()-t,margin_found=g*margin,trace=';'.join(map(str,trace)),rounds=rounds,packing=len(bank),reserve=len(R),outside=outside,forced=forced,bound=len(R)+p*len(bank),max_bank=max(map(len,bank),default=0),checks=checks,fails=fails,batch_sizes=';'.join(map(str,sizes)))


# Baselines and reproducible evaluation. For screened bulk, retain every event
# that can still threaten a gamma-separated top-K decision; all its endpoints
# are queried in a single round. This uses no future values to select endpoints.
def bulk(c,s,e,Q,k,margin,screen=True):
 t=time.perf_counter();L,H=bh(c,s,e,Q);_,_,_,g=top(L,H,k)
 if g>=margin:z=np.array([],int)
 else:
  keep=H>=np.partition(L,-k)[-k]-margin if screen else np.ones(len(s),bool)
  z=np.setdiff1d(np.unique(np.r_[s[keep],e[keep]]),c)
 l,h=bh(np.union1d(c,z),s,e,Q);a,i,j,g=top(l,h,k);truth=np.argsort(-(Q[e]-Q[s]),kind='stable')[:k]
 return dict(queries=len(z),rounds=int(len(z)>0),cert=int(g>=margin),wrong=int(g>=margin and set(a)!=set(truth)),seconds=time.perf_counter()-t,trace=';'.join(map(str,z)))
PROFILES=[('constrained',.1,.1),('balanced',1.,1.),('remote',50.,10.)]
def job(args):
 src,(name,Q,s,e,step),records=args; rows=[];n=len(Q)-1
 for phase,k in records:
  c=np.unique(np.r_[0,np.arange(phase,n,step),n]); margin=.001*np.max(np.diff(Q[c])); yy=np.sort(Q[e]-Q[s])[::-1];eligible=yy[k-1]-yy[k]>=margin
  base=dict(source=src,group=name,phase=phase,k=k,eligible=eligible,events=len(s),boundaries=len(np.setdiff1d(np.unique(np.r_[s,e]),c)))
  for m,B in [('bank',1),('bank',2),('bank',4),('bank',8),('bank',16),('cost',16)]:
   if m=='cost':profiles=PROFILES
   else:profiles=[('all',0.,0.)]
   for pr,rtt,bw in profiles:
    a=solve(c,s,e,Q,k,margin,m,p=3,B=B,rtt_ms=rtt,mbps=bw);rows.append(dict(**base,method=m,B=B,profile=pr,**a))
  for sc in [True,False]:rows.append(dict(**base,method='screened_bulk' if sc else 'all_bulk',B=0,profile='all',**bulk(c,s,e,Q,k,margin,sc)))
 return rows
if __name__=='__main__':
 import sys
 src=sys.argv[1]; ds=list(data1() if src=='500Hz' else data2()); prev=pd.read_csv(ROOT/f'CNC_W04_W07_matched_{src}.csv'); used=set(prev.group)
 # New phase held out from W04 development; previously examined in earlier research.
 # All groups retained, including insufficiently separated cases.
 jobs=[]
 for d in ds:
  if src=='500Hz': rec=[(0,k) for k in [1,3,5]]
  else: rec=[(2,k) for k in [1,3,5]]
  jobs.append((src,d,rec))
 rows=[]
 with ProcessPoolExecutor(max_workers=4) as ex:
  for f in as_completed([ex.submit(job,j) for j in jobs]):
   rows+=f.result();pd.DataFrame(rows).to_csv(ROOT/f'CNC_COST_{src}.csv',index=False);print(src,len(rows),flush=True)
