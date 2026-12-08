import numpy as np,pandas as pd,time
from CNC_E11_E17 import data1,data2,bh,top,score_split,TOL,ROOT

def solve(c0,s,e,Q,k,method='cover',limit=250):
 c=c0.copy();z=np.setdiff1d(np.unique(np.r_[s,e]),c);truth=np.argsort(-(Q[e]-Q[s]),kind='stable')[:k];maxn=len(z)
 for q in range(min(limit,maxn)+1):
  l,h=bh(c,s,e,Q);a,x,y,g=top(l,h,k);cert=g>TOL
  if cert or q==min(limit,maxn):break
  # hypothetical cumulative values based solely on interpolation of acquired samples
  ps=np.interp(s,c,Q[c]);pe=np.interp(e,c,Q[c]);p=pe-ps;win=np.argsort(-p,kind='stable')[:k];w=np.zeros(len(s),bool);w[win]=True; tau=(p[win].min()+p[~w].max())/2
  gap=np.where(w,tau-l,h-tau);active=gap>TOL;score=np.zeros(len(z));
  js=np.searchsorted(c,s,side='right')-1;je=np.searchsorted(c,e,side='left')-1;A=c[js];B=c[js+1];C=c[je];D=c[je+1]
  # if query s, first partial bin now exact on left; if query e, last partial bin now exact on right.
  # same-bin case: new lower/upper determined by whether other boundary is already known.
  same=js==je;knowns=s==A;knowne=e==D
  ls=np.where(same,np.where(knowne,Q[B]-ps,0),l+np.where(knowns,0,Q[B]-ps));hs=np.where(same,Q[B]-ps,h-np.where(knowns,0,ps-Q[A]));
  le=np.where(same,np.where(knowns,pe-Q[A],0),l+np.where(knowne,0,pe-Q[C]));he=np.where(same,pe-Q[A],h-np.where(knowne,0,Q[D]-pe));
  gs=np.maximum(np.where(w,tau-ls,hs-tau),0);ge=np.maximum(np.where(w,tau-le,he-tau),0)
  cs=gs<=TOL;ce=ge<=TOL
  # If a single endpoint suffices, reward that endpoint; otherwise two endpoints required.
  den=np.maximum(gap,TOL);weights=[]
  for v,known,one,other,gain in [(s,knowns,cs,ce,gap-gs),(e,knowne,ce,cs,gap-ge)]:
   idx=np.flatnonzero(active&~known);pos=np.searchsorted(z,v[idx]);valid=(pos<len(z));idx=idx[valid];pos=pos[valid];valid=z[pos]==v[idx];idx=idx[valid];pos=pos[valid]
   weight=np.where(one,1.,np.where(other,0.,.5))+.05*np.clip(gain/den,0,1)
   np.add.at(score,pos,weight[idx])
  j=np.searchsorted(c,z)-1;mass=Q[c[j+1]]-Q[c[j]];score[mass<=TOL]=0
  if score.max()<=TOL:score=score_split(c,z,s,e,Q,x,y)
  if score.max()<=TOL:score=np.isin(z,[s[x],e[x],s[y],e[y]])*mass
  idx=np.lexsort((z,-mass,-score))[0];v=z[idx];c=np.insert(c,np.searchsorted(c,v),v);z=np.delete(z,idx)
 return dict(queries=q,cert=int(cert),wrong=int(cert and set(a)!=set(truth)),candidates=maxn,base=len(c0)-1,events=len(s))

def run(source):
 rows=[];ds=data1() if source=='500Hz' else data2()
 for name,Q,s,e,step in ds:
  n=len(Q)-1;order=np.sort(Q[e]-Q[s])[::-1]
  for phase in [0,step//4,step//2,3*step//4]:
   c=np.unique(np.r_[0,np.arange(phase,n,step),n])
   for k in [1,3,5]:
    if order[k-1]-order[k]<=TOL:continue
    t=time.perf_counter();r=solve(c,s,e,Q,k);rows.append(dict(source=source,group=name,phase=phase,k=k,method='cover',seconds=time.perf_counter()-t,**r))
  pd.DataFrame(rows).to_csv(ROOT/f'CNC_cover_{source}.csv',index=False);print(source,name,len(rows),flush=True)
if __name__=='__main__':
 import sys;run(sys.argv[1])
