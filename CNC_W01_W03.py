import numpy as np,pandas as pd,itertools,time,sys
from pathlib import Path
from CNC_E11_E17 import data1,data2,bh,top,score_split
from CNC_V01_V02_V06 import witness
ROOT=Path(__file__).parent
EPS=1e-7
class Optimistic:
 def __init__(self,c,s,e,obs,k):
  self.c=c;self.s=s;self.e=e;self.k=k;self.all=np.union1d(c,np.r_[s,e]);self.l,self.h=bh(c,s,e,obs)
  left=np.searchsorted(c,s,side='right')-1;right=np.searchsorted(c,e,side='left')-1
  ix=np.r_[np.arange(len(s)),np.flatnonzero(right!=left)];b=np.r_[left,right[right!=left]];a=c[b];d=c[b+1]
  keep=~((s[ix]<=a)&(d<=e[ix]));self.ix=ix[keep];self.a=a[keep];self.d=d[keep];self.x=np.maximum(s[self.ix],self.a);self.y=np.minimum(e[self.ix],self.d);self.mass=obs[self.d]-obs[self.a]
 def bounds(self,W):
  C=np.setdiff1d(self.all,W,assume_unique=True);a,d,x,y=self.a,self.d,self.x,self.y
  inside=np.searchsorted(C,y,'right')-np.searchsorted(C,x,'left')>=2
  # leftmost / rightmost subbin is wholly outside the event
  outside=(C[np.searchsorted(C,a,'right')]<=x)|(C[np.searchsorted(C,d,'left')-1]>=y)
  L=self.l+np.bincount(self.ix,weights=self.mass*inside,minlength=len(self.s))
  U=self.h-np.bincount(self.ix,weights=self.mass*outside,minlength=len(self.s))
  return L,U
 def impossible(self,W):
  L,U=self.bounds(W); # conservative relaxed feasibility test, with gamma=1
  A=L-1+EPS;B=U-EPS;k=self.k
  lo=np.partition(B,-k-1)[-k-1];hi=np.partition(A,-k)[-k]
  if lo>hi:return True
  # t is feasible iff no event is simultaneously required in and forbidden in.
  # Open forbidden intervals (A_i,B_i); walk their union from lo.
  while True:
   bad=(A<lo)&(lo<B)
   if not bad.any():return False
   lo=B[bad].max()
   if lo>hi:return True
 def shrink(self,W,order):
  W=np.array(W,int)
  if not self.impossible(W):return W,False
  for z in order:
   trial=W[W!=z]
   if self.impossible(trial):W=trial
  return W,True

def family(c,s,e,obs,k,multi=False):
 l,h=bh(c,s,e,obs);a,i,j,g=top(l,h,k);W,_=witness(c,s,e,obs,k)
 if g>=1 or not len(W):return [],len(W),0
 obj=Optimistic(c,s,e,obs,k);z=np.setdiff1d(obj.all,c);b=np.searchsorted(c,z)-1;mass=obs[c[b+1]]-obs[c[b]]
 def supp(v):return (s[v]<c[b+1])&(e[v]>c[b])&~((s[v]<=c[b])&(c[b+1]<=e[v]))&(mass>0)
 seeds=[W]
 if multi:
  # Test alternative critical pairs through the same independent impossibility oracle.
  out=np.setdiff1d(np.arange(len(s)),a);js=out[np.argsort(-h[out],kind='stable')[:3]]
  for x in a:
   for y in js:
    if l[x]-h[y]<1:
     w=z[supp(x)|supp(y)]
     if len(w) and not any(np.array_equal(w,q) for q in seeds):seeds.append(w)
 out=[];tested=0
 for seed in seeds:
  orders=[seed] if not multi else [seed,seed[::-1]]
  for order in orders:
   w,valid=obj.shrink(seed,order);tested+=1
   if valid and len(w) and not any(np.array_equal(w,q) for q in out):out.append(w)
 if not out:out=[W] # previous proved witness, conservative fallback
 return out,len(W),tested

def packing(fam):
 used=set();p=0
 for w in sorted(fam,key=len):
  if not used.intersection(w):used.update(w);p+=1
 return p

def policy(c0,s,e,Q,k,margin,method):
 coords=np.unique(np.r_[c0,s,e]);c=np.searchsorted(coords,c0);s=np.searchsorted(coords,s);e=np.searchsorted(coords,e);real=(Q[coords]-Q[c0[0]])/margin
 q=0;rounds=0;sz=[];oldsz=[];nf=[];pack=[];shared=[];t=time.perf_counter();truth=np.argsort(-(real[e]-real[s]),kind='stable')[:k]
 while True:
  obs=np.full(len(coords),np.nan);obs[c]=real[c];l,h=bh(c,s,e,obs);a,i,j,g=top(l,h,k)
  if g>=1 or len(c)==len(coords) or q>=250:break
  if method=='old':W,_=witness(c,s,e,obs,k);fam=[W];old=len(W)
  else:fam,old,_=family(c,s,e,obs,k,multi=method=='overlap');W=min(fam,key=len) if fam else np.array([],int)
  if not len(W):break
  oldsz.append(old);sz.append(len(W));nf.append(len(fam));pack.append(packing(fam));shared.append(sum(map(len,fam))-len(set(np.concatenate(fam))))
  # Query a complete witness, in predicted gain order, stopping immediately on certification.
  # For overlap, also prioritize membership in other witnesses.
  b=np.searchsorted(c,W)-1;mass=obs[c[b+1]]-obs[c[b]]
  score=score_split(coords[c],coords[W],coords[s],coords[e],np.where(np.isin(np.arange(coords[-1]+1),coords[c]),np.interp(np.arange(coords[-1]+1),coords[c],obs[c]),np.nan),i,j)
  overlap=np.array([sum(v in w for w in fam) for v in W]);order=np.lexsort((W,-mass,-score,-overlap)) if method=='overlap' else np.lexsort((W,-mass,-score))
  rounds+=1
  for v in W[order]:
   c=np.union1d(c,[v]);q+=1;obs[v]=real[v];L,H=bh(c,s,e,obs)
   if top(L,H,k)[3]>=1 or q>=250:break
 return dict(queries=q,cert=int(g>=1),wrong=int(g>=1 and set(a)!=set(truth)),rounds=rounds,mean_w=np.mean(sz) if sz else 0,mean_old_w=np.mean(oldsz) if sz else 0,initial_w=sz[0] if sz else 0,initial_old_w=oldsz[0] if sz else 0,initial_family=nf[0] if sz else 0,initial_packing=pack[0] if sz else 0,initial_overlap=shared[0] if sz else 0,seconds=time.perf_counter()-t)

def synthetic():
 rng=np.random.default_rng(12456);rows=[]
 for case in range(400):
  n=16;Q=np.r_[0,np.cumsum(rng.integers(0,8,n))].astype(float);b=np.unique(np.r_[0,rng.choice(np.arange(1,n),7,False),n]);s=b[:-1];e=b[1:];keep=rng.random(len(s))>.18;s=s[keep];e=e[keep];k=min(int(rng.integers(1,4)),len(s)-1)
  if k<1:continue
  c=np.unique(np.r_[0,np.arange(case%4,n,4),n]);z=np.setdiff1d(np.unique(np.r_[s,e]),c);gamma=int(rng.integers(1,4));Q=Q/gamma;obs=np.full(len(Q),np.nan);obs[c]=Q[c];fam,old,_=family(c,s,e,obs,k,True);bad=0;best=-1;subs=0;certs=0;lower_violation=0
  for r in range(len(z)+1):
   for sub in itertools.combinations(z,r):
    subs+=1;L,H=bh(np.union1d(c,np.array(sub,int)),s,e,Q)
    if top(L,H,k)[3]>=1:
     certs+=1
     if best<0:best=r
     bad+=sum(not np.intersect1d(w,sub).size for w in fam)
  if best>=0:lower_violation=int(packing(fam)>best)
  rows.append(dict(case=case,old=old,new=min(map(len,fam)) if fam else 0,family=len(fam),packing=packing(fam),subsets=subs,certificates=certs,best=best,witness_violations=bad,packing_violation=lower_violation))
 pd.DataFrame(rows).to_csv(ROOT/'CNC_W02_synthetic.csv',index=False)

def job(x):
 source,(name,Q,s,e,step),records=x;rows=[];n=len(Q)-1
 for phase,k in records:
  c=np.unique(np.r_[0,np.arange(phase,n,step),n]);margin=.001*np.max(np.diff(Q[c]));order=np.sort(Q[e]-Q[s])[::-1];eligible=order[k-1]-order[k]>=margin
  if not eligible:continue
  for method in ['old','reduced','overlap']:
   r=policy(c,s,e,Q,k,margin,method);rows.append(dict(source=source,group=name,phase=phase,k=k,method=method,**r))
 return rows
if __name__=='__main__':
 if sys.argv[1]=='synthetic':synthetic()
 else:
  from concurrent.futures import ProcessPoolExecutor,as_completed
  source=sys.argv[1];prev=pd.read_csv(ROOT/f'CNC_V03_V05_{source}.csv');prev=prev[prev.method=='witness'];ds=list(data1() if source=='500Hz' else data2());jobs=[(source,d,list(prev[prev.group==d[0]][['phase','k']].itertuples(index=False,name=None))) for d in ds if d[0] in set(prev.group)];rows=[]
  with ProcessPoolExecutor(max_workers=4) as ex:
   for f in as_completed([ex.submit(job,x) for x in jobs]):
    rows+=f.result();pd.DataFrame(rows).to_csv(ROOT/f'CNC_W01_W03_{source}.csv',index=False);print(source,len(rows),flush=True)
