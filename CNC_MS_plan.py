import numpy as np,pandas as pd,time,itertools
from scipy.optimize import milp,Bounds,LinearConstraint
from scipy.sparse import coo_matrix
from CNC_E11_E17 import data1,data2,bh,top,score_split,TOL,ROOT,exact
from CNC_transfer_frozen import look

def plan(c,s,e,Q,k,stats):
 y=Q[e]-Q[s]; win=np.argsort(-y,kind='stable')[:k]; mask=np.zeros(len(s),bool);mask[win]=1
 l,h=bh(c,s,e,Q); z=np.setdiff1d(np.unique(np.r_[s,e]),c)
 if top(l,h,k)[3]>TOL:return np.array([],int)
 active=mask|(h>=l[win].min()-TOL);ss=s[active];ee=e[active];ww=mask[active];ll=l[active];hh=h[active];N=len(ss)
 bins=np.unique(np.r_[np.searchsorted(c,ss,side='right')-1,np.searchsorted(c,ee,side='left')-1]);opts=[];groups=[];changes=[]
 for b in bins:
  A,B=c[b:b+2];zz=z[(z>A)&(z<B)];mass=Q[B]-Q[A]
  if not len(zz) or mass<=0:continue
  idx=np.flatnonzero((ss<B)&(ee>A));sl=ss[idx];er=ee[idx];w=ww[idx];oldL=mass*((sl<=A)&(B<=er));oldH=np.full(len(idx),mass);group=[]; local=[]
  for n in range(1,len(zz)+1):
   for sub in itertools.combinations(zz,n):
    cc=np.r_[A,sub,B];aa=cc[:-1];bb=cc[1:];m=np.diff(Q[cc]);L=((sl[:,None]<=aa)&(bb<=er[:,None]))@m;H=((sl[:,None]<bb)&(er[:,None]>aa))@m
    gain=np.where(w,L-oldL,oldH-H);keep=gain>1e-12
    if not keep.any():continue
    local.append((sub,np.maximum(gain,0)))
  stats[0]+=len(local)
  if local:
   G=np.array([v[1] for v in local]);costs=np.array([len(v[0]) for v in local]);ii=np.arange(len(local))
   for i,(sub,gain) in enumerate(local):
    dom=(costs<=costs[i])&np.all(G>=G[i],axis=1)&((costs<costs[i])|np.any(G>G[i],axis=1)|(ii<i))
    if dom.any():continue
    keep=gain>1e-12;group.append(len(opts));opts.append(sub);changes.append((idx[keep],gain[keep]))
  stats[1]+=len(group)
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


