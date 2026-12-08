import numpy as np,pandas as pd,time
from CNC_E11_E17 import data1,data2,bh,top,score_split,TOL,ROOT
from CNC_transfer_refine import solve as original

def solve(c0,s,e,Q,k,method,limit=250):
 if method in ('critical_split','critical_width'): return original(c0,s,e,Q,k,method,limit)
 c=c0.copy();z=np.setdiff1d(np.unique(np.r_[s,e]),c);truth=np.argsort(-(Q[e]-Q[s]),kind='stable')[:k];maxn=len(z)
 for q in range(min(limit,maxn)+1):
  l,h=bh(c,s,e,Q);a,x,y,g=top(l,h,k);cert=g>TOL
  if cert or q==min(limit,maxn):break
  j=np.searchsorted(c,z)-1;mass=Q[c[j+1]]-Q[c[j]];pair=np.isin(z,[s[x],e[x],s[y],e[y]])*mass
  point=np.interp(e,c,Q[c])-np.interp(s,c,Q[c]);a2=np.argsort(-point,kind='stable')[:k];b=np.setdiff1d(np.arange(len(s)),a2);xx=a2[np.argmin(l[a2])];yy=b[np.argmax(h[b])]
  if method=='pred_pair':score=score_split(c,z,s,e,Q,xx,yy)
  elif method=='pred_balanced':
   # threshold based on interpolated energy; reduce uncertainty of any predicted winner or rival
   tau=(point[a2].min()+point[b].max())/2;score=np.zeros(len(z));aa=c[j];bb=c[j+1];f=(z-aa)/(bb-aa)
   for i in np.r_[a2,b[h[b]>tau]]:
    oldin=(s[i]<=aa)&(bb<=e[i]);oldt=(s[i]<bb)&(e[i]>aa)
    li=(s[i]<=aa)&(z<=e[i]);ri=(s[i]<=z)&(bb<=e[i]);lt=(s[i]<z)&(e[i]>aa);rt=(s[i]<bb)&(e[i]>z)
    if i in a2:gain=mass*(f*li+(1-f)*ri-oldin);gap=max(tau-l[i],0)
    else:gain=mass*(oldt-f*lt-(1-f)*rt);gap=max(h[i]-tau,0)
    if gap>TOL:score+=np.minimum(gain,gap)/gap
  else:
   # Choose whichever unresolved critical pair is predicted to have more improvement.
   score=np.maximum(score_split(c,z,s,e,Q,xx,yy),score_split(c,z,s,e,Q,x,y))
  if score.max()<=TOL:score=score_split(c,z,s,e,Q,x,y)
  if score.max()<=TOL:score=pair
  idx=np.lexsort((z,-mass,-score))[0];v=z[idx];c=np.insert(c,np.searchsorted(c,v),v);z=np.delete(z,idx)
 return dict(queries=q,cert=int(cert),wrong=int(cert and set(a)!=set(truth)),candidates=maxn,base=len(c0)-1,events=len(s))

def run(source,methods):
 rows=[];ds=data1() if source=='500Hz' else data2()
 for name,Q,s,e,step in ds:
  n=len(Q)-1;order=np.sort(Q[e]-Q[s])[::-1]
  for phase in [0,step//4,step//2,3*step//4]:
   c=np.unique(np.r_[0,np.arange(phase,n,step),n])
   for k in [1,3,5]:
    if order[k-1]-order[k]<=TOL:continue
    for method in methods:
     t=time.perf_counter();r=solve(c,s,e,Q,k,method);rows.append(dict(source=source,group=name,phase=phase,k=k,method=method,seconds=time.perf_counter()-t,**r))
  pd.DataFrame(rows).to_csv(ROOT/f'CNC_fast_{source}.csv',index=False);print(source,name,len(rows),flush=True)
if __name__=='__main__':
 import sys;run(sys.argv[1],sys.argv[2:])
