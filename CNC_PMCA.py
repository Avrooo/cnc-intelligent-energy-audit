import numpy as np,pandas as pd,time,itertools
from scipy.optimize import milp,Bounds,LinearConstraint
from scipy.sparse import coo_matrix
from CNC_E11_E17 import data1,data2,bh,top,score_split,TOL,ROOT,exact
from CNC_transfer_frozen import look

def plan(c,s,e,Q,k):
 y=Q[e]-Q[s]; win=np.argsort(-y,kind='stable')[:k]; mask=np.zeros(len(s),bool);mask[win]=1
 l,h=bh(c,s,e,Q); z=np.setdiff1d(np.unique(np.r_[s,e]),c)
 if top(l,h,k)[3]>TOL:return np.array([],int)
 active=mask|(h>=l[win].min()-TOL);ss=s[active];ee=e[active];ww=mask[active];ll=l[active];hh=h[active];N=len(ss)
 bins=np.unique(np.r_[np.searchsorted(c,ss,side='right')-1,np.searchsorted(c,ee,side='left')-1]);opts=[];groups=[];changes=[]
 for b in bins:
  A,B=c[b:b+2];zz=z[(z>A)&(z<B)];mass=Q[B]-Q[A]
  if not len(zz) or mass<=0:continue
  idx=np.flatnonzero((ss<B)&(ee>A));sl=ss[idx];er=ee[idx];w=ww[idx];oldL=mass*((sl<=A)&(B<=er));oldH=np.full(len(idx),mass);group=[]
  for n in range(1,len(zz)+1):
   for sub in itertools.combinations(zz,n):
    cc=np.r_[A,sub,B];aa=cc[:-1];bb=cc[1:];m=np.diff(Q[cc]);L=((sl[:,None]<=aa)&(bb<=er[:,None]))@m;H=((sl[:,None]<bb)&(er[:,None]>aa))@m
    gain=np.where(w,L-oldL,oldH-H);keep=gain>1e-12
    if not keep.any():continue
    group.append(len(opts));opts.append(sub);changes.append((idx[keep],gain[keep]))
  if group:groups.append(group)
 M=len(opts);r=[];col=[];val=[];cost=[]
 for j,(ids,gains) in enumerate(changes):
  r.extend(ids);col.extend([j]*len(ids));val.extend(gains);cost.append(len(opts[j]))
 r.extend(range(N));col.extend([M]*N);val.extend(np.where(ww,-1.,1.));cost.append(0.)
 for j,g in enumerate(groups):r.extend([N+j]*len(g));col.extend(g);val.extend([1.]*len(g))
 A=coo_matrix((val,(r,col)),shape=(N+len(groups),M+1)).tocsc()
 low=np.r_[np.where(ww,-ll,hh)+max(TOL*.51,1e-3),np.full(len(groups),-np.inf)];high=np.r_[np.full(N,np.inf),np.ones(len(groups))]
 t=time.perf_counter();res=milp(cost,integrality=np.r_[np.ones(M),0],bounds=Bounds(np.zeros(M+1),np.r_[np.ones(M),np.inf]),constraints=LinearConstraint(A,low,high),options={'time_limit':.25,'mip_rel_gap':0.,'presolve':False});elapsed=time.perf_counter()-t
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

def solve(c0,s,e,Q,k,mode='uniform',batch=False,limit=250):
 coords=np.unique(np.r_[c0,s,e]);c=np.searchsorted(coords,c0);s=np.searchsorted(coords,s);e=np.searchsorted(coords,e);Q=Q[coords];z=np.setdiff1d(np.unique(np.r_[s,e]),c);maxn=len(z);q=0;fallback=0;calls=0;pending=[];start=time.perf_counter()
 while True:
  obs=np.full(len(coords),np.nan);obs[c]=Q[c];l,h=bh(c,s,e,obs);a,x,y,g=top(l,h,k);cert=g>TOL
  if cert or q>=min(limit,maxn):break
  pred=predict(coords[c],obs[c],coords,mode)
  if not pending:chosen=plan(c,s,e,pred,k);calls+=1
  else:chosen=np.array(pending,int)
  if len(chosen):
   pp=pred[e]-pred[s];win=np.argsort(-pp,kind='stable')[:k];w=np.zeros(len(s),bool);w[win]=True;tau=(pp[w].min()+pp[~w].max())/2
   active=np.where(w,l<tau,h>tau);ss=s[active];ee=e[active];ww=w[active];base=np.maximum(np.where(ww,tau-l[active],h[active]-tau),0).sum();gains=[]
   for v in chosen:
    L,H=bh(np.union1d(c,[v]),ss,ee,pred);gains.append(base-np.maximum(np.where(ww,tau-L,H-tau),0).sum())
   j=np.searchsorted(c,chosen)-1;m=obs[c[j+1]]-obs[c[j]];v=chosen[np.lexsort((chosen,-m,-np.array(gains)))[0]];pending=[int(i) for i in chosen if i!=v] if batch else []
  else:
   oq=np.full(coords[-1]+1,np.nan);oq[coords[c]]=obs[c];score=look(coords[c],coords[z],coords[s],coords[e],oq,l,h,k,'pred_threshold');j=np.searchsorted(c,z)-1;m=obs[c[j+1]]-obs[c[j]]
   if score.max()<=TOL:score=np.isin(z,[s[x],e[x],s[y],e[y]])*m
   v=z[np.lexsort((z,-m,-score))[0]];fallback+=1
  c=np.union1d(c,[v]);z=z[z!=v];q+=1
 truth=np.argsort(-(Q[e]-Q[s]),kind='stable')[:k]
 return dict(queries=q,cert=int(cert),wrong=int(cert and set(a)!=set(truth)),fallback=fallback,plans=calls,seconds=time.perf_counter()-start)

def run(source,methods):
 rows=[];ds=data1() if source=='500Hz' else data2()
 for name,Q,s,e,step in ds:
  n=len(Q)-1;order=np.sort(Q[e]-Q[s])[::-1]
  for phase in [0,step//4,step//2,3*step//4]:
   c=np.unique(np.r_[0,np.arange(phase,n,step),n])
   for k in [1,3,5]:
    if order[k-1]-order[k]<=TOL:continue
    for method in methods:
     mode,batch=method.split('_');r=solve(c,s,e,Q,k,mode,batch=='batch');rows.append(dict(source=source,group=name,phase=phase,k=k,method=method,**r))
  pd.DataFrame(rows).to_csv(ROOT/f'CNC_PMCA_{source}.csv',index=False);print(source,name,len(rows),pd.DataFrame(rows).groupby('method').queries.mean().to_dict(),flush=True)
if __name__=='__main__':
 import sys;run(sys.argv[1],sys.argv[2:])
