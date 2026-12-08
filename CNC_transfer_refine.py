import numpy as np,pandas as pd,time
from CNC_E11_E17 import data1,data2,bh,top,score_split,TOL,ROOT

def look(c,z,s,e,Q,l,h,k,method):
 a,x,y,g=top(l,h,k); outside=np.setdiff1d(np.arange(len(s)),a); outside=outside[h[outside]>=l[x]-TOL]
 ids=np.r_[a,outside]; ss=s[ids];ee=e[ids];ll=l[ids];hh=h[ids]
 j=np.searchsorted(c,z)-1; A=c[j];B=c[j+1];m=Q[B]-Q[A];f=(z-A)/(B-A)
 relevant=np.r_[ss,ee]; rb=np.searchsorted(c,relevant,side='right')-1; rb2=np.searchsorted(c,relevant,side='left')-1
 ix=np.flatnonzero(np.isin(j,np.r_[rb,rb2])&(m>TOL));out=np.zeros(len(z))
 if not len(ix):return out
 aa=A[ix,None];bb=B[ix,None];zz=z[ix,None];mm=m[ix,None];ff=f[ix,None];sl=ss[None,:];er=ee[None,:]
 oldin=(sl<=aa)&(bb<=er);oldt=(sl<bb)&(er>aa)
 li=(sl<=aa)&(zz<=er);ri=(sl<=zz)&(bb<=er);lt=(sl<zz)&(er>aa);rt=(sl<bb)&(er>zz)
 oldgap=np.maximum(hh[k:][None,:]-ll[:k,None],0);score=np.zeros(len(ix))
 for frac,w in [(ff,.6),(np.zeros_like(ff),.2),(np.ones_like(ff),.2)]:
  L=ll+mm*(frac*li+(1-frac)*ri-oldin);H=hh+mm*(frac*lt+(1-frac)*rt-oldt)
  gap=np.maximum(H[:,None,k:]-L[:,:k,None],0)
  if method=='global_hinge': loss=gap.sum(axis=(1,2)); base=oldgap.sum()
  elif method=='global_count':
   scale=max(np.max(hh)*.02,TOL);loss=(gap/(gap+scale)).sum(axis=(1,2));base=(oldgap/(oldgap+scale)).sum()
  else:
   kth=np.partition(L,-k,axis=1)[:,-k];sel=np.argsort(-L,axis=1,kind='stable')[:,:k];mask=np.ones_like(H,dtype=bool);np.put_along_axis(mask,sel,False,axis=1)
   loss=np.maximum(np.max(np.where(mask,H,-np.inf),axis=1)-kth,0);base=max(-g,0)
  score+=w*(base-loss)
 out[ix]=score;return out

def solve(c0,s,e,Q,k,method,limit=250):
 c=c0.copy();z=np.setdiff1d(np.unique(np.r_[s,e]),c);truth=np.argsort(-(Q[e]-Q[s]),kind='stable')[:k];maxn=len(z)
 for q in range(min(limit,maxn)+1):
  l,h=bh(c,s,e,Q);a,x,y,g=top(l,h,k);cert=g>TOL
  if cert or q==min(limit,maxn):break
  j=np.searchsorted(c,z)-1;mass=Q[c[j+1]]-Q[c[j]];pair=np.isin(z,[s[x],e[x],s[y],e[y]])*mass
  if method=='critical_split':score=score_split(c,z,s,e,Q,x,y)
  elif method=='critical_width':score=pair
  elif method=='upper_priority':
   active=np.flatnonzero(h>=l[x]-TOL);i=active[np.argmax((h-l)[active])];score=np.isin(z,[s[i],e[i]])*mass
  elif method=='energy':score=mass
  else:score=look(c,z,s,e,Q,l,h,k,method)
  if score.max()<=TOL:score=pair
  idx=np.lexsort((z,-mass,-score))[0];v=z[idx];c=np.insert(c,np.searchsorted(c,v),v);z=np.delete(z,idx)
 return dict(queries=q,cert=int(cert),wrong=int(cert and set(a)!=set(truth)),candidates=maxn,base=len(c0)-1,events=len(s))

def run(source):
 rows=[];ds=data1() if source=='500Hz' else data2();methods=['critical_split','critical_width','upper_priority','energy','global_hinge','global_count','global_margin']
 for name,Q,s,e,step in ds:
  n=len(Q)-1;order=np.sort(Q[e]-Q[s])[::-1]
  for phase in [0,step//4,step//2,3*step//4]:
   c=np.unique(np.r_[0,np.arange(phase,n,step),n])
   for k in [1,3,5]:
    if order[k-1]-order[k]<=TOL:continue
    for method in methods:
     t=time.perf_counter();r=solve(c,s,e,Q,k,method);rows.append(dict(source=source,group=name,phase=phase,k=k,method=method,seconds=time.perf_counter()-t,**r))
  pd.DataFrame(rows).to_csv(ROOT/f'CNC_refine_{source}.csv',index=False);print(source,name,len(rows),flush=True)
if __name__=='__main__':
 import sys;run(sys.argv[1])
