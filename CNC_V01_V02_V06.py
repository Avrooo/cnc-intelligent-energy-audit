import numpy as np,pandas as pd,itertools,time,struct
from pathlib import Path
from scipy.optimize import milp,Bounds,LinearConstraint
from scipy.sparse import coo_matrix
from CNC_E11_E17 import data1,data2,bh,top,score_split
from CNC_transfer_frozen import look
ROOT=Path(__file__).parent

def ok(g,margin):return g>=margin

def witness(c,s,e,Q,k):
 l,h=bh(c,s,e,Q);a,i,j,g=top(l,h,k); z=np.setdiff1d(np.unique(np.r_[s,e]),c)
 left=c[:-1];right=c[1:];mass=Q[right]-Q[left];active=np.zeros(len(left),bool)
 for v in (i,j):active|=(s[v]<right)&(e[v]>left)&~((s[v]<=left)&(right<=e[v]))
 bins=np.searchsorted(c,z)-1;return z[active[bins]&(mass[bins]>0)],g

def policy(c0,s,e,Q,k,margin,method):
 c=c0.copy();n=0;rounds=0;maxw=0;totalw=0;truth=np.argsort(-(Q[e]-Q[s]))[:k];start=time.perf_counter()
 while True:
  l,h=bh(c,s,e,Q);a,i,j,g=top(l,h,k)
  if ok(g,margin):return dict(queries=n,cert=1,wrong=int(set(a)!=set(truth)),rounds=rounds,maxw=maxw,totalw=totalw,seconds=time.perf_counter()-start)
  z=np.setdiff1d(np.unique(np.r_[s,e]),c)
  if not len(z):return dict(queries=n,cert=0,wrong=0,rounds=rounds,maxw=maxw,totalw=totalw,seconds=time.perf_counter()-start)
  W,_=witness(c,s,e,Q,k);maxw=max(maxw,len(W));totalw+=len(W);rounds+=1
  if method=='witness':
   if not len(W):raise RuntimeError('empty witness on certifiable problem')
   chosen=W
  else:
   zz=W if method=='witness_greedy' else z
   b=np.searchsorted(c,zz)-1;mass=Q[c[b+1]]-Q[c[b]]
   score=score_split(c,zz,s,e,Q,i,j) if method!='pgto' else look(c,zz,s,e,Q,l,h,k,'pred_threshold')
   if np.max(score)<=1e-10:score=np.isin(zz,[s[i],e[i],s[j],e[j]])*mass
   chosen=zz[[np.lexsort((zz,-mass,-score))[0]]]
  n+=len(chosen);c=np.union1d(c,chosen)

def oracle(c,s,e,Q,k,margin):
 # Scale to a unit decision margin; all comparisons use >= margin. No strict-margin mismatch.
 y=Q[e]-Q[s];win=np.argsort(-y,kind='stable')[:k];mask=np.zeros(len(s),bool);mask[win]=1
 l,h=bh(c,s,e,Q);g=top(l,h,k)[3]
 if ok(g,margin):return dict(oracle=0,verified=1,solver_status=0,gap=0.,margin_found=g,dual=0.)
 if y[win].min()-y[~mask].max()<margin:return dict(oracle=-1,verified=0,solver_status=2,gap=np.nan,margin_found=np.nan,dual=np.nan)
 # scale all gains, use same threshold gap (margin/2 on each side). Keep equality.
 Q0=Q;Q=(Q-Q[c[0]])/margin;l,h=bh(c,s,e,Q);z=np.setdiff1d(np.unique(np.r_[s,e]),c)
 active=mask|(h>l[win].min()-1);ss=s[active];ee=e[active];ww=mask[active];ll=l[active];hh=h[active];N=len(ss)
 bins=np.unique(np.r_[np.searchsorted(c,ss,side='right')-1,np.searchsorted(c,ee,side='left')-1]);opts=[];groups=[];changes=[]
 for b in bins:
  A,B=c[b:b+2];zz=z[np.searchsorted(z,A,'right'):np.searchsorted(z,B,'left')];mass=Q[B]-Q[A]
  if not len(zz) or mass<=0:continue
  idx=np.flatnonzero((ss<B)&(ee>A));sl=ss[idx];er=ee[idx];w=ww[idx];oldL=mass*((sl<=A)&(B<=er));group=[]
  for n in range(1,len(zz)+1):
   for sub in itertools.combinations(zz,n):
    cc=np.r_[A,sub,B];aa=cc[:-1];bb=cc[1:];q=np.diff(Q[cc]);L=((sl[:,None]<=aa)&(bb<=er[:,None]))@q;H=((sl[:,None]<bb)&(er[:,None]>aa))@q
    gain=np.where(w,L-oldL,mass-H);keep=gain>1e-12
    if not keep.any():continue
    group.append(len(opts));opts.append(sub);changes.append((idx[keep],gain[keep]))
  if group:groups.append(group)
 M=len(opts);r=[];col=[];val=[];cost=[]
 for j,(ids,gains) in enumerate(changes):r.extend(ids);col.extend([j]*len(ids));val.extend(gains);cost.append(len(opts[j]))
 r.extend(range(N));col.extend([M]*N);val.extend(np.where(ww,-1.,1.));cost.append(0.)
 for j,gr in enumerate(groups):r.extend([N+j]*len(gr));col.extend(gr);val.extend([1.]*len(gr))
 mat=coo_matrix((val,(r,col)),shape=(N+len(groups),M+1)).tocsc();low=np.r_[np.where(ww,-ll,hh)+.5,np.full(len(groups),-np.inf)];high=np.r_[np.full(N,np.inf),np.ones(len(groups))]
 res=milp(cost,integrality=np.r_[np.ones(M),0],bounds=Bounds(np.zeros(M+1),np.r_[np.ones(M),np.inf]),constraints=LinearConstraint(mat,low,high),options={'time_limit':5.,'mip_rel_gap':0.,'presolve':False})
 if res.x is None:return dict(oracle=-1,verified=0,solver_status=res.status,gap=np.nan,margin_found=np.nan,dual=np.nan)
 extra=np.array([x for j in np.flatnonzero(res.x[:M]>.5) for x in opts[j]],int);L,H=bh(np.union1d(c,extra),s,e,Q0);a,_,_,g=top(L,H,k)
 # comparison in original units is independently performed by caller for synthetic exactly representable values
 return dict(oracle=len(extra),verified=int(g>=margin and set(a)==set(win)),solver_status=res.status,gap=getattr(res,'mip_gap',np.nan),margin_found=g,dual=getattr(res,'mip_dual_bound',np.nan))

def synthetic():
 rng=np.random.default_rng(20261208);rows=[]
 for case in range(400):
  n=16; # use exactly representable dyadic values; many ties / near ties, zero bins and gaps
  Q=np.r_[0,np.cumsum(rng.integers(0,8,n))].astype(float)*2**(-int(rng.integers(0,18)))
  b=np.unique(np.r_[0,rng.choice(np.arange(1,n),7,False),n]);s=b[:-1];e=b[1:];keep=rng.random(len(s))>.18;s=s[keep];e=e[keep];k=min(int(rng.integers(1,4)),len(s)-1)
  if k<1:continue
  c=np.unique(np.r_[0,np.arange(case%4,n,4),n]);z=np.setdiff1d(np.unique(np.r_[s,e]),c);margin=(np.min(np.diff(Q)[np.diff(Q)>0]) if np.any(np.diff(Q)>0) else 1.)*int(rng.integers(1,4)); W,g=witness(c,s,e,Q,k);best=-1;total=0;miss=0;certs=0;subsets=0
  for r in range(len(z)+1):
   for sub in itertools.combinations(z,r):
    subsets+=1;L,H=bh(np.union1d(c,np.array(sub,int)),s,e,Q)
    if ok(top(L,H,k)[3],margin):
     certs+=1
     if best<0:best=r
     if not ok(g,margin) and not np.intersect1d(W,sub).size:miss+=1
  o=oracle(c,s,e,Q,k,margin);v=policy(c,s,e,Q,k,margin,'witness') if best>=0 else {'queries':-1,'rounds':-1,'wrong':0,'maxw':0};rows.append(dict(case=case,margin=margin,exhaustive=best,subsets=subsets,certificates=certs,witness_size=len(W),witness_misses=miss,witness_queries=v['queries'],witness_rounds=v['rounds'],maxw=v['maxw'],**o))
 pd.DataFrame(rows).to_csv(ROOT/'CNC_V02_V06_synthetic.csv',index=False)

def architecture(source,ds):
 old=pd.read_csv(ROOT/f'CNC_PMCA_comparison_{source}.csv');old=old[old.method=='trend_replan'];rows=[]
 # binary APPLICATION payload schema, no transport/security overhead. one bulk header 16 B, each timestamped value 16 B,
 # query request 16 B + timestamp 8 B; response 16 B + timestamp/value 16 B. events ID+energy 12 B; metadata ID+start+end 20 B.
 for name,Q,s,e,step in ds:
  n=len(Q)-1
  for _,r in old[old.group==name].iterrows():
   c=np.unique(np.r_[0,np.arange(int(r.phase),n,step),n]);q=int(r.queries);k=int(r.k);z=np.setdiff1d(np.unique(np.r_[s,e]),c);N=len(s);M=len(c);meta=16+20*N;periodic=16+16*M
   # struct sizes explicitly verified
   assert struct.calcsize('<Qd')==16 and struct.calcsize('<Id')==12 and struct.calcsize('<IQQ')==20
   rows.append(dict(source=source,group=name,phase=r.phase,k=k,events=N,base_points=M,queries=q,boundaries=len(z),raw_points=n+1,metadata=meta,periodic=periodic,edge_topk=16+12*k,direct_events=16+12*N,raw_history=16+16*(n+1)+meta,pmca=periodic+meta+56*q,pmca_sunk=56*q,all_boundary_sunk=32+24*len(z),all_boundary_total=periodic+meta+32+24*len(z),direct_events_sunk=16+12*N,pmca_ideal_batch_sunk=32+24*q,buffer_bytes=16*(n+1),sequential_rounds=q))
 return rows

def real_group(job):
 source,(name,Q,s,e,step)=job;rows=[];previous=pd.read_csv(ROOT/f'CNC_R05_oracle_{source}.csv');old=previous[previous.group==name]
 for _,r in old.iterrows():
  phase=int(r.phase);k=int(r.k);n=len(Q)-1;c=np.unique(np.r_[0,np.arange(phase,n,step),n]);masses=np.diff(Q[c]);margin=.001*np.max(masses);truth=np.sort(Q[e]-Q[s])[::-1];g=truth[k-1]-truth[k];z=np.setdiff1d(np.unique(np.r_[s,e]),c);m=int(np.bincount(np.searchsorted(c,z)-1,minlength=len(c)-1).max());o=oracle(c,s,e,Q,k,margin)
  base=dict(source=source,group=name,phase=phase,k=k,margin=margin,true_gap=g,old_oracle=r.oracle,m=m,**o)
  if g<margin:rows.append(dict(**base,method='margin_ineligible'));continue
  for method in ['witness','witness_greedy','critical','pgto']:
   v=policy(c,s,e,Q,k,margin,method);rows.append(dict(**base,method=method,**v))
 return rows

if __name__=='__main__':
 import sys
 from concurrent.futures import ProcessPoolExecutor,as_completed
 if sys.argv[1]=='synthetic':synthetic()
 else:
  source=sys.argv[1];ds=list(data1() if source=='500Hz' else data2());pd.DataFrame(architecture(source,ds)).to_csv(ROOT/f'CNC_V01_{source}.csv',index=False);rows=[]
  with ProcessPoolExecutor(max_workers=4) as pool:
   fs=[pool.submit(real_group,(source,d)) for d in ds]
   for f in as_completed(fs):
    r=f.result();rows+=r;pd.DataFrame(rows).to_csv(ROOT/f'CNC_V02_V06_{source}.csv',index=False);print(source,r[0]['group'],len(rows),flush=True)
