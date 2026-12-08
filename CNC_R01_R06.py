import numpy as np,pandas as pd,time,itertools
from scipy.optimize import milp,Bounds,LinearConstraint
from scipy.sparse import coo_matrix
from CNC_E11_E17 import data1,data2,bh,top,score_split,TOL,ROOT,exact
from CNC_transfer_frozen import look

def oracle(c,s,e,Q,k):
 y=Q[e]-Q[s]; win=np.argsort(-y,kind='stable')[:k]; mask=np.zeros(len(s),bool);mask[win]=1
 l,h=bh(c,s,e,Q); z=np.setdiff1d(np.unique(np.r_[s,e]),c)
 if top(l,h,k)[3]>TOL:return dict(oracle=0,verified=1,options=0,active_bins=0,seconds=0,solver_status=0)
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
 t=time.perf_counter();res=milp(cost,integrality=np.r_[np.ones(M),0],bounds=Bounds(np.zeros(M+1),np.r_[np.ones(M),np.inf]),constraints=LinearConstraint(A,low,high),options={'time_limit':5.,'mip_rel_gap':0.,'presolve':False});elapsed=time.perf_counter()-t
 if res.x is None:return dict(oracle=-1,verified=0,options=M,active_bins=len(groups),seconds=elapsed,solver_status=res.status)
 extra=np.array([x for j in np.flatnonzero(res.x[:M]>.5) for x in opts[j]],int);cc=np.union1d(c,extra);L,H=bh(cc,s,e,Q);a,x,j,g=top(L,H,k)
 return dict(oracle=len(extra),verified=int(g>TOL and set(a)==set(win)),options=M,active_bins=len(groups),seconds=elapsed,solver_status=res.status,margin=g)

def two_step(c0,s,e,Q,k,limit=250):
 c=c0.copy();z=np.setdiff1d(np.unique(np.r_[s,e]),c);truth=np.argsort(-(Q[e]-Q[s]),kind='stable')[:k];maxn=len(z);bundles=0
 for q in range(min(limit,maxn)+1):
  l,h=bh(c,s,e,Q);a,x,y,g=top(l,h,k);cert=g>TOL
  if cert or q==min(limit,maxn):break
  j=np.searchsorted(c,z)-1;mass=Q[c[j+1]]-Q[c[j]];pair=np.isin(z,[s[x],e[x],s[y],e[y]])*mass
  score=look(c,z,s,e,Q,l,h,k,'pred_threshold')
  if score.max()<=TOL:score=score_split(c,z,s,e,Q,x,y)
  if score.max()<=TOL:score=pair
  best=np.lexsort((z,-mass,-score));chosen=best[0]
  pp=np.interp(e,c,Q[c])-np.interp(s,c,Q[c]);w=np.zeros(len(s),bool);w[np.argsort(-pp,kind='stable')[:k]]=1;tau=(pp[w].min()+pp[~w].max())/2
  active=np.where(w,l<tau,h>tau);ss=s[active];ee=e[active];ww=w[active];ll=l[active];hh=h[active];base=np.maximum(np.where(ww,tau-ll,hh-tau),0).sum()
  zs=np.searchsorted(z,ss);ze=np.searchsorted(z,ee);pairs=set(itertools.combinations(sorted(best[:6]),2))
  for ii,jj,si,ei in zip(zs,ze,ss,ee):
   if ii<len(z) and jj<len(z) and z[ii]==si and z[jj]==ei:pairs.add((ii,jj))
  if pairs and len(ss):
   coords=np.unique(np.r_[c,z,ss,ee]);cq=np.searchsorted(coords,c);sq=np.searchsorted(coords,ss);eq=np.searchsorted(coords,ee);zq=np.searchsorted(coords,z);pred=np.interp(coords,c,Q[c]);single={}
   def gain(ids):
    cc=np.union1d(cq,zq[list(ids)]);L,H=bh(cc,sq,eq,pred);return base-np.maximum(np.where(ww,tau-L,H-tau),0).sum()
   for i in set(itertools.chain.from_iterable(pairs))|{chosen}:single[i]=gain([i])
   bestgain=max(single.values());bp=None
   for i,jj in sorted(pairs):
    v=gain([i,jj])/2
    if v>bestgain+TOL:bestgain=v;bp=(i,jj)
   if bp is not None:chosen=max(bp,key=lambda u:(score[u],single[u],-z[u]));bundles+=1
  v=z[chosen];c=np.insert(c,np.searchsorted(c,v),v);z=np.delete(z,chosen)
 return dict(queries=q,cert=int(cert),wrong=int(cert and set(a)!=set(truth)),bundles=bundles)

def run(source):
 rows=[];ds=data1() if source=='500Hz' else data2()
 for name,Q,s,e,step in ds:
  n=len(Q)-1;order=np.sort(Q[e]-Q[s])[::-1]
  for phase in [0,step//4,step//2,3*step//4]:
   c=np.unique(np.r_[0,np.arange(phase,n,step),n])
   for k in [1,3,5]:
    if order[k-1]-order[k]<=TOL:continue
    o=oracle(c,s,e,Q,k);t=time.perf_counter();r=two_step(c,s,e,Q,k);rows.append(dict(source=source,group=name,phase=phase,k=k,**o,**r,policy_seconds=time.perf_counter()-t))
  pd.DataFrame(rows).to_csv(ROOT/f'CNC_R06_{source}.csv',index=False);print(source,name,len(rows),flush=True)

def verify():
 rng=np.random.default_rng(20261208);rows=[]
 for i in range(120):
  n=18;Q=np.r_[0,np.cumsum(rng.integers(0,20,n))].astype(float);b=np.unique(np.r_[0,rng.choice(np.arange(1,n),6,replace=False),n]);s=b[:-1];e=b[1:];m=rng.random(len(s))>.15;s=s[m];e=e[m];k=min(2,len(s)-1);c=np.unique(np.r_[0,np.arange(i%4,n,5),n]);v=np.sort(Q[e]-Q[s])[::-1]
  if k<1 or v[k-1]-v[k]<=TOL:continue
  opt,tested=exact(c,s,e,Q,k);o=oracle(c,s,e,Q,k);rows.append(dict(case=i,exhaustive=opt,subsets=tested,**o))
 pd.DataFrame(rows).to_csv(ROOT/'CNC_R05_exact_verification.csv',index=False);print('verified',len(rows),flush=True)
if __name__=='__main__':
 import sys
 if sys.argv[1]=='verify':verify()
 else:run(sys.argv[1])
