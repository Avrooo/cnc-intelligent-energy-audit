import os
for v in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[v]='1'
import numpy as np,pandas as pd,time,sys
from concurrent.futures import ProcessPoolExecutor,as_completed
from CNC_E11_E17 import data1,data2,bh,top,TOL,ROOT
from CNC_PMCA import predict
from CNC_MS_plan import plan
from CNC_transfer_frozen import look

def trend(c,q):
 d=np.diff(c);r=np.diff(q)/d;m=(c[:-1]+c[1:])/2;sl=np.zeros(len(r));sl[1:-1]=(r[2:]-r[:-2])/(m[2:]-m[:-2]);return np.clip(np.divide(sl*d,2*r,out=np.zeros_like(r),where=r>0),-1,1)

def training(ds):
 rows=[]
 for name,Q,s,e,step in ds:
  n=len(Q)-1
  for phase in [0,step//4,step//2,3*step//4]:
   c=np.unique(np.r_[0,np.arange(phase,n,step),n]);d=np.diff(c);q=np.diff(Q[c]);mid=(c[:-1]+c[1:])//2;f=(mid-c[:-1])/d;a=trend(c,Q[c]);frac=np.divide(Q[mid]-Q[c[:-1]],q,out=np.zeros_like(q),where=q>0);true=np.divide(f-frac,f*(1-f),out=np.zeros_like(f),where=(f>0)&(f<1));mask=(q>1e-8)&(d==step);rows.extend(zip([name]*mask.sum(),a[mask],true[mask],(true-a)[mask]))
 return pd.DataFrame(rows,columns=['group','trend','shape','residual'])
def fit(tab):
 ix=np.digitize(tab.trend,[-1.01,-.5,-.15,.15,.5,1.01])-1
 return np.array([np.quantile(tab.residual[ix==j] if (ix==j).sum()>20 else tab.residual,[.2,.8]) for j in range(5)])
def scenarios(c,q,coords,model,corrupt=False):
 a=trend(c,q);ix=np.digitize(a,[-1.01,-.5,-.15,.15,.5,1.01])-1;dt=np.diff(c);j=np.clip(np.searchsorted(c,coords,side='right')-1,0,len(dt)-1);f=(coords-c[j])/dt[j];mass=np.diff(q);base=np.interp(coords,c,q);out=[]
 for v in [a,np.clip(a+model[ix,0],-1,1),np.clip(a+model[ix,1],-1,1)]:
  if corrupt:v=-v
  p=base+mass[j]*v[j]*f*(f-1);out.append(np.maximum.accumulate(p))
 return out

def solve(c0,s,e,Q,k,model,mode='multi',noise=0,corrupt=False,seed=1,limit=250):
 coords=np.unique(np.r_[c0,s,e]);c=np.searchsorted(coords,c0);s=np.searchsorted(coords,s);e=np.searchsorted(coords,e);Q=Q[coords];z=np.setdiff1d(np.unique(np.r_[s,e]),c);maxn=len(z);q=0;fallback=0;calls=0;start=time.perf_counter();stats=[0,0];rng=np.random.default_rng(seed);delta=noise*np.median((Q[e]-Q[s])[Q[e]>Q[s]]) if noise else 0.;raw=Q+rng.uniform(-delta,delta,len(Q));truth=np.argsort(-(Q[e]-Q[s]),kind='stable')[:k];miss=0
 while True:
  obs=np.full(len(coords),np.nan);obs[c]=np.maximum.accumulate(raw[c]);l,h=bh(c,s,e,obs);a,x,y,g=top(l,h,k);cert=g>TOL+4*delta;miss+=int(g>TOL and set(a)!=set(truth))
  if cert or q>=min(limit,maxn):break
  preds=scenarios(coords[c],obs[c],coords,model,corrupt) if mode=='multi' else [predict(coords[c],obs[c],coords,'trend')]
  votes=np.zeros(len(coords));gains=np.zeros(len(coords))
  for i,pred in enumerate(preds):
   chosen=plan(c,s,e,pred,k,stats);calls+=1
   if not len(chosen):continue
   weight=2. if i==0 else 1.;votes[chosen]+=weight
   pp=pred[e]-pred[s];win=np.argsort(-pp,kind='stable')[:k];w=np.zeros(len(s),bool);w[win]=True;tau=(pp[w].min()+pp[~w].max())/2
   active=np.where(w,l<tau,h>tau);ss=s[active];ee=e[active];ww=w[active];base=np.maximum(np.where(ww,tau-l[active],h[active]-tau),0).sum()
   for v in chosen:
    L,H=bh(np.union1d(c,[v]),ss,ee,pred);gains[v]+=weight*(base-np.maximum(np.where(ww,tau-L,H-tau),0).sum())/max(base,1e-12)
  j=np.searchsorted(c,z)-1;m=obs[c[j+1]]-obs[c[j]]
  if votes.max()>0:v=z[np.lexsort((z,-m,-gains[z],-votes[z]))[0]]
  else:
   oq=np.full(coords[-1]+1,np.nan);oq[coords[c]]=obs[c];score=look(coords[c],coords[z],coords[s],coords[e],oq,l,h,k,'pred_threshold')
   if score.max()<=TOL:score=np.isin(z,[s[x],e[x],s[y],e[y]])*m
   v=z[np.lexsort((z,-m,-score))[0]];fallback+=1
  c=np.union1d(c,[v]);z=z[z!=v];q+=1
 return dict(queries=q,cert=int(cert),wrong=int(cert and set(a)!=set(truth)),fallback=fallback,plans=calls,seconds=time.perf_counter()-start,options_before=stats[0],options_after=stats[1],delta=delta,unsafe_intermediate=miss)

def group_run(args):
 source,d,model,modes,subset=args;name,Q,s,e,step=d;rows=[];n=len(Q)-1;order=np.sort(Q[e]-Q[s])[::-1]
 for phase in ([0] if subset else [0,step//4,step//2,3*step//4]):
  c=np.unique(np.r_[0,np.arange(phase,n,step),n])
  for k in ([3] if subset else [1,3,5]):
   if order[k-1]-order[k]<=TOL:continue
   for mode,noise,corrupt in modes:
    r=solve(c,s,e,Q,k,model,mode,noise,corrupt,seed=2026+phase+k);rows.append(dict(source=source,group=name,phase=phase,k=k,method=mode,noise=noise,corrupt=int(corrupt),**r))
 return rows

def main(source,kind):
 dev=list(data1());tab=training(dev);tab.to_csv(ROOT/'CNC_MS_training.csv',index=False);ds=dev if source=='500Hz' else list(data2());models={d[0]:fit(tab[tab.group!=d[0]] if source=='500Hz' else tab) for d in ds};pd.DataFrame([dict(group=name,bin=j,q20=v[0],q80=v[1]) for name,model in models.items() for j,v in enumerate(model)]).to_csv(ROOT/f'CNC_MS_model_{source}.csv',index=False)
 modes=[('multi',0,False)] if kind=='main' else [('single',0,False)] if kind=='single' else [('multi',0,True),('multi',.01,False),('multi',.05,False)]
 rows=[];path=ROOT/f'CNC_MS_{source}_{kind}.csv'
 if kind=='stress' and source=='1Hz':ds=ds[::5]
 if len(sys.argv)>3:
  start,end=map(int,sys.argv[3:5]);ds=ds[start:end];path=ROOT/f'CNC_MS_{source}_{kind}_{start}_{end}.csv'
 with ProcessPoolExecutor(max_workers=4) as pool:
  jobs=[pool.submit(group_run,(source,d,models[d[0]],modes,kind=='stress')) for d in ds]
  for f in as_completed(jobs):
   r=f.result();rows+=r;pd.DataFrame(rows).to_csv(path,index=False);print(source,kind,r[0]['group'],len(rows),flush=True)
if __name__=='__main__':main(sys.argv[1],sys.argv[2])
