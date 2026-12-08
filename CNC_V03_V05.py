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
def solve(c0,s,e,Q,k,margin,method,limit=250,p=3):
 coords=np.unique(np.r_[c0,s,e]);c=np.searchsorted(coords,c0);s=np.searchsorted(coords,s);e=np.searchsorted(coords,e);real=(Q[coords]-Q[c0[0]])/margin
 z=np.setdiff1d(np.unique(np.r_[s,e]),c);q=0;calls=0;fall=0;pending=[];W=np.array([],int);count=0;prefix=[];wr=0;plen=0;maxw=0;stats=dict(rows=0,hits=0,misses=0,options=0,solver_seconds=0.,nonoptimal=0);cache={};t=time.perf_counter();trace=[]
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
   elif method in ('hybrid','guarded') and (k==1 or len(now)<=2):v=greedy('critical_split');pending=[]
   else:
    chosen=np.array([],int)
    if method in ('accelerated','hybrid','guarded') and len(pending):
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
  assert v in z
  trace.append(int(coords[v]));c=np.union1d(c,[v]);z=z[z!=v];q+=1;pending=[x for x in pending if x!=v]
 truth=np.argsort(-(real[e]-real[s]),kind='stable')[:k]
 return dict(queries=q,cert=int(cert),wrong=int(cert and set(a)!=set(truth)),plans=calls,fallback=fall,witness_rounds=wr,maxw=maxw,prefix_len=plen,seconds=time.perf_counter()-t,margin_found=g*margin,trace=';'.join(map(str,trace)))
def job(args):
 source,(name,Q,s,e,step),methods,phases=args;rows=[];n=len(Q)-1
 for phase in phases:
  c=np.unique(np.r_[0,np.arange(phase,n,step),n]);margin=.001*np.max(np.diff(Q[c]));order=np.sort(Q[e]-Q[s])[::-1];z=np.setdiff1d(np.unique(np.r_[s,e]),c);m=int(np.bincount(np.searchsorted(c,z)-1,minlength=len(c)-1).max())
  for k in [1,3,5]:
   eligible=bool(order[k-1]-order[k]>=margin)
   for method in methods:
    r=solve(c,s,e,Q,k,margin,method,limit=250)
    rows.append(dict(source=source,group=name,phase=phase,k=k,eligible=eligible,margin=margin,m=m,method=method,**r))
 return rows
if __name__=='__main__':
 import sys
 source=sys.argv[1];ds=list(data1() if source=='500Hz' else data2());num=int(sys.argv[2]);ds=[ds[i] for i in np.linspace(0,len(ds)-1,num,dtype=int)];rows=[];methods=METHODS if len(sys.argv)<4 else sys.argv[3].split(',');nph=int(sys.argv[4]) if len(sys.argv)>4 else 4
 with ProcessPoolExecutor(max_workers=4) as pool:
  fs=[pool.submit(job,(source,d,methods,[0,d[-1]//4,d[-1]//2,3*d[-1]//4][:nph])) for d in ds]
  for f in as_completed(fs):
   r=f.result();rows+=r;pd.DataFrame(rows).to_csv(ROOT/f'CNC_V03_V05_{source}.csv',index=False);print(source,r[0]['group'],len(rows),flush=True)
