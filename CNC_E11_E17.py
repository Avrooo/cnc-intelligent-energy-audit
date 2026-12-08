import numpy as np,pandas as pd,itertools
from pathlib import Path
from CNC_E07_E10 import load,bounds
ROOT=Path('/mnt/data'); TOL=1e-7
def bh(c,s,e,Q):return bounds(c,s,e,Q,None,None)
def top(l,h,k):
 a=np.argsort(-l,kind='stable')[:k]; b=np.setdiff1d(np.arange(len(l)),a); x=a[np.argmin(l[a])]; y=b[np.argmax(h[b])];return a,x,y,l[x]-h[y]
def score_split(c,z,s,e,Q,x,y):
 j=np.searchsorted(c,z)-1; a=c[j];b=c[j+1];mass=Q[b]-Q[a]; f=(z-a)/(b-a)
 def vals(i):
  l=s[i];r=e[i]; oldin=(l<=a)&(b<=r);oldtouch=(l<b)&(r>a)
  li=(l<=a)&(z<=r);ri=(l<=z)&(b<=r);lt=(l<z)&(r>a);rt=(l<b)&(r>z)
  return mass*(f*li+(1-f)*ri-oldin),mass*(oldtouch-f*lt-(1-f)*rt)
 return vals(x)[0]+vals(y)[1]
def solve(c0,s,e,Q,k,method,seed=0,limit=250):
 rng=np.random.default_rng(seed);c=c0.copy();truth=np.argsort(-(Q[e]-Q[s]),kind='stable')[:k];z=np.setdiff1d(np.unique(np.r_[s,e]),c);maxn=len(z);hist=[]
 for q in range(min(limit,maxn)+1):
  l,h=bh(c,s,e,Q);a,x,y,g=top(l,h,k);cert=g>TOL;est=np.argsort(-(l+h)/2,kind='stable')[:k];hist.append((q,cert,len(set(est)&set(truth))/k))
  if cert or q==min(limit,maxn):break
  j=np.searchsorted(c,z)-1;mass=Q[c[j+1]]-Q[c[j]];pair=np.isin(z,[s[x],e[x],s[y],e[y]])*mass
  if method=='critical_split':
   score=score_split(c,z,s,e,Q,x,y)
   if score.max()<=TOL:score=pair
  elif method=='critical_width':score=pair
  elif method=='upper_priority':
   active=np.flatnonzero(h>=l[x]-TOL);i=active[np.argmax((h-l)[active])];score=np.isin(z,[s[i],e[i]])*mass
  elif method=='energy':score=mass
  elif method=='uniform':score=c[j+1]-c[j]+.01*(1-np.abs((z-c[j])/(c[j+1]-c[j])-.5))
  else:score=rng.random(len(z))
  idx=np.lexsort((z,-mass,-score))[0];v=z[idx];c=np.insert(c,np.searchsorted(c,v),v);z=np.delete(z,idx)
 return dict(queries=q,cert=int(cert),wrong=int(cert and set(a)!=set(truth)),candidates=maxn,base=len(c0)-1,events=len(s)),hist
def data1():
 for name,d in load().items():
  Q=np.r_[0,np.cumsum(d['p'])]*.002;b=d['b'];s=b[:-1];e=b[1:];m=(e-s>=100)&(e-s<=4000);yield name,Q,s[m],e[m],500
def data2():
 cols=['time','Program_path','Program_line_number','Tool_ID','Spindle_smoothed_active_power','Label_09'];d=pd.read_csv(ROOT/'data_v1_0_1.csv',usecols=cols);t=pd.to_datetime(d.time);seg=((t.diff().dt.total_seconds()!=1)|(d.Label_09!=d.Label_09.shift())).cumsum()
 for n,g in d.groupby(seg):
  if len(g)<100:continue
  Q=np.r_[0,np.cumsum(g.Spindle_smoothed_active_power.to_numpy().clip(0))];keys=g[['Program_path','Program_line_number','Tool_ID']].fillna('').astype(str);b=np.r_[np.flatnonzero((keys!=keys.shift()).any(axis=1)),len(g)];s=b[:-1];e=b[1:];m=(e-s>=1)&(e-s<=8)&(g.Program_line_number.to_numpy()[s]>=0);s=s[m];e=e[m]
  if len(s)>=10:yield f'production_{n}',Q,s,e,5
def exact(c,s,e,Q,k):
 z=np.setdiff1d(np.unique(np.r_[s,e]),c);tested=0
 for r in range(len(z)+1):
  for subset in itertools.combinations(z,r):
   tested+=1;l,h=bh(np.union1d(c,np.array(subset,dtype=int)),s,e,Q)
   if top(l,h,k)[3]>TOL:return r,tested
 return -1,tested
def run():
 rows=[];curve=[];small=[];methods=['critical_split','critical_width','upper_priority','energy','uniform','random']
 for source,ds in [('500Hz',data1()),('1Hz',data2())]:
  for name,Q,s,e,step in ds:
   yy=Q[e]-Q[s];order=np.sort(yy)[::-1];n=len(Q)-1
   for phase in [0,step//4,step//2,3*step//4]:
    c=np.unique(np.r_[0,np.arange(phase,n,step),n])
    for k in [1,3,5]:
     if order[k-1]-order[k]<=TOL:continue
     for method in methods:
      r,hist=solve(c,s,e,Q,k,method,seed=2026+phase);rows.append(dict(source=source,group=name,phase=phase,k=k,method=method,**r))
      for budget in [0,1,2,5,10,20,50,100]:
       a=hist[min(budget,len(hist)-1)];curve.append(dict(source=source,group=name,phase=phase,k=k,method=method,budget=budget,cert=int(a[1]),recall=a[2]))
   if source=='500Hz':
    for start in [0,len(s)//2]:
     ss=s[start:start+6];ee=e[start:start+6];off=ss[0];end=ee[-1];q=Q[off:end+1]-Q[off];ss=ss-off;ee=ee-off;c=np.unique(np.r_[0,np.arange(0,end-off,step),end-off])
     for k in [1,3]:
      v=np.sort(q[ee]-q[ss])[::-1]
      if v[k-1]-v[k]<=TOL:continue
      opt,tested=exact(c,ss,ee,q,k)
      for m in ['critical_split','critical_width','energy']:
       r,_=solve(c,ss,ee,q,k,m);small.append(dict(group=name,start=start,k=k,oracle=opt,subsets=tested,method=m,**r))
   print(source,name,len(s),'rows',len(rows),flush=True)
   pd.DataFrame(rows).to_csv(ROOT/'CNC_E12_E17_topk.csv',index=False);pd.DataFrame(curve).to_csv(ROOT/'CNC_E16_budget.csv',index=False);pd.DataFrame(small).to_csv(ROOT/'CNC_E14_exact.csv',index=False)
if __name__=='__main__':run()
