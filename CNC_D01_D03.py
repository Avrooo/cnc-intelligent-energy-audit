import numpy as np,pandas as pd,time,itertools
from scipy.optimize import milp,Bounds,LinearConstraint
from scipy.sparse import coo_matrix
from CNC_E11_E17 import data1,data2,bh,top,score_split,TOL,ROOT,exact
from CNC_transfer_frozen import look

def plan(c,s,e,Q,k,cache=None,stats=None):
 y=Q[e]-Q[s]; win=np.argsort(-y,kind='stable')[:k]; mask=np.zeros(len(s),bool);mask[win]=1
 l,h=bh(c,s,e,Q); z=np.setdiff1d(np.unique(np.r_[s,e]),c)
 if top(l,h,k)[3]>TOL:return np.array([],int)
 active=mask|(h>=np.partition(l,-k)[-k]-0.002);ss=s[active];ee=e[active];ww=mask[active];ll=l[active];hh=h[active];N=len(ss)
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
 low=np.r_[np.where(ww,-ll,hh)+max(TOL*.51,1e-3),np.full(len(groups),-np.inf)];high=np.r_[np.full(N,np.inf),np.ones(len(groups))]
 t=time.perf_counter();res=milp(cost,integrality=np.r_[np.ones(M),0],bounds=Bounds(np.zeros(M+1),np.r_[np.ones(M),np.inf]),constraints=LinearConstraint(A,low,high),options={'time_limit':.25,'mip_rel_gap':0.,'presolve':False});elapsed=time.perf_counter()-t;stats["solver_seconds"]+=elapsed;stats["nonoptimal"]+=int(res.status!=0)
 if res.x is None:return np.array([],int)
 extra=np.array([x for j in np.flatnonzero(res.x[:M]>.5) for x in opts[j]],int);cc=np.union1d(c,extra);L,H=bh(cc,s,e,Q);a,x,j,g=top(L,H,k)
 return extra if g>TOL and set(a)==set(win) else np.array([],int)


def predict(c,q,coords,mode):
 pred=np.interp(coords,c,q)
 if mode=='trend':
  dt=np.diff(c);rate=np.diff(q)/dt;mid=(c[:-1]+c[1:])/2
  slope=np.zeros(len(rate));slope[1:-1]=(rate[2:]-rate[:-2])/(mid[2:]-mid[:-2]);slope=np.clip(slope,-2*rate/dt,2*rate/dt)
  j=np.clip(np.searchsorted(c,coords,side='right')-1,0,len(dt)-1);x=coords-c[j];pred+=.5*slope[j]*x*(x-dt[j]);pred=np.maximum.accumulate(pred)
 return pred

def solve(c0,s,e,Q,k,mode='trend',batch=False,limit=250,variant='cache'):
 coords=np.unique(np.r_[c0,s,e]);c=np.searchsorted(coords,c0);s=np.searchsorted(coords,s);e=np.searchsorted(coords,e);Q=Q[coords];z=np.setdiff1d(np.unique(np.r_[s,e]),c);maxn=len(z);q=0;fallback=0;calls=0;pending=[];cache={} if variant!='screen' else None;stats=dict(rows=0,hits=0,misses=0,options=0,solver_seconds=0.,nonoptimal=0,reuses=0);start=time.perf_counter()
 while True:
  obs=np.full(len(coords),np.nan);obs[c]=Q[c];l,h=bh(c,s,e,obs);a,x,y,g=top(l,h,k);cert=g>TOL
  if cert or q>=min(limit,maxn):break
  pred=predict(coords[c],obs[c],coords,mode)
  chosen=np.array([],int)
  if variant=='selective' and len(pending):
   L,H=bh(np.union1d(c,pending),s,e,pred);aa,xx,yy,gg=top(L,H,k);win=np.argsort(-(pred[e]-pred[s]),kind='stable')[:k]
   if gg>0.002 and set(aa)==set(win):chosen=np.array(pending,int);stats['reuses']+=1
  if not len(chosen):chosen=plan(c,s,e,pred,k,cache,stats);calls+=1
  if len(chosen):
   pp=pred[e]-pred[s];win=np.argsort(-pp,kind='stable')[:k];w=np.zeros(len(s),bool);w[win]=True;tau=(pp[w].min()+pp[~w].max())/2
   active=np.where(w,l<tau,h>tau);ss=s[active];ee=e[active];ww=w[active];base=np.maximum(np.where(ww,tau-l[active],h[active]-tau),0).sum();gains=[]
   for v in chosen:
    L,H=bh(np.union1d(c,[v]),ss,ee,pred);gains.append(base-np.maximum(np.where(ww,tau-L,H-tau),0).sum())
   j=np.searchsorted(c,chosen)-1;m=obs[c[j+1]]-obs[c[j]];v=chosen[np.lexsort((chosen,-m,-np.array(gains)))[0]];pending=[int(i) for i in chosen if i!=v] if variant=='selective' else []
  else:
   oq=np.full(coords[-1]+1,np.nan);oq[coords[c]]=obs[c];score=look(coords[c],coords[z],coords[s],coords[e],oq,l,h,k,'pred_threshold');j=np.searchsorted(c,z)-1;m=obs[c[j+1]]-obs[c[j]]
   if score.max()<=TOL:score=np.isin(z,[s[x],e[x],s[y],e[y]])*m
   v=z[np.lexsort((z,-m,-score))[0]];fallback+=1;pending=[]
  c=np.union1d(c,[v]);z=z[z!=v];q+=1
 truth=np.argsort(-(Q[e]-Q[s]),kind='stable')[:k]
 return dict(queries=q,cert=int(cert),wrong=int(cert and set(a)!=set(truth)),fallback=fallback,plans=calls,seconds=time.perf_counter()-start,**stats)

from CNC_PMCA import solve as original
from concurrent.futures import ProcessPoolExecutor,as_completed

def run_group(job):
 source,(name,Q,s,e,step),methods,phases=job;rows=[];n=len(Q)-1;order=np.sort(Q[e]-Q[s])[::-1]
 for phase in phases:
  c=np.unique(np.r_[0,np.arange(phase,n,step),n])
  for k in [1,3,5]:
   if order[k-1]-order[k]<=TOL:continue
   shift=(phase+k)%len(methods)
   for method in methods[shift:]+methods[:shift]:
    r=original(c,s,e,Q,k,'trend',False) if method=='original' else solve(c,s,e,Q,k,variant=method)
    rows.append(dict(source=source,group=name,phase=phase,k=k,method=method,**r))
 return rows
if __name__=='__main__':
 import sys
 source=sys.argv[1];ds=list(data1() if source=='500Hz' else data2());methods=['original','screen','cache','selective'];n=int(sys.argv[2]) if len(sys.argv)>2 else len(ds);ds=[ds[i] for i in np.linspace(0,len(ds)-1,n,dtype=int)];phases=lambda step:[0,step//4,step//2,3*step//4] if source=='500Hz' else [0,step//2];jobs=[(source,d,methods,phases(d[-1])) for d in ds];rows=[]
 with ProcessPoolExecutor(max_workers=4) as pool:
  futures=[pool.submit(run_group,j) for j in jobs]
  for f in as_completed(futures):
   r=f.result();rows+=r;pd.DataFrame(rows).to_csv(ROOT/f'CNC_D01_D03_{source}.csv',index=False);print(source,r[0]['group'],len(rows),flush=True)
