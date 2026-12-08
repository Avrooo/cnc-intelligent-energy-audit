"""Secondary timing robustness extension. Frozen acquisition unmodified.
Discrete 1 s timestamp grid; exact nonnegative sampled energy, no physical calibration.
"""
from CNC_FINAL_robustness import verify, R, speculative, bh, top
import numpy as np,pandas as pd,time
from pathlib import Path

def padded_cases():
 d=pd.read_csv(R/'ts_load_profile_CMX600V.txt',sep='\t',decimal=',');t=pd.to_datetime(d.iloc[:,0],format='%d.%m.%Y %H:%M:%S').astype('int64').to_numpy()//10**9;w=d.iloc[:,1].to_numpy().clip(0);m=pd.read_csv(R/'CNC_FINAL_CMX_events.csv');m=m[m.valid];a=pd.read_csv(R/'CNC_FINAL_CMX_audit.csv');eligible=set(a[a.eligible].group);Q=np.r_[0,np.cumsum(w)]
 for name,g in m.groupby(m.columns[4]):
  if name not in eligible:continue
  s=g.si.to_numpy();e=g.ei.to_numpy();lo=s[0]-20;hi=e[-1]+20;assert lo>=0 and hi<len(t) and np.all(np.diff(t[lo:hi+1])==1)
  yield name,Q[lo:hi+1]-Q[lo],s-lo,e-lo

def sets(a,b,d,model):
 if model=='shared':
  shift=np.arange(-d,d+1)[:,None];return a+shift,b+shift,a+shift,b+shift
 # independent start/end changes. zero-length core supported.
 return (a+d)[None,:],(b-d)[None,:],(a-d)[None,:],(b+d)[None,:]

def interval(c,x,y,obs):
 l=np.zeros(x.shape);h=l.copy();mask=x<y
 if mask.any():l[mask],h[mask]=bh(c,x[mask],y[mask],obs)
 return l,h

def assess(c,obs,a,b,k,geo,mode):
 nl,nh=bh(c,a,b,obs);sel,_,_,ng=top(nl,nh,k);win=np.zeros(len(a),bool);win[sel]=True;ix=np.flatnonzero(win);iy=np.flatnonzero(~win)
 ls,le,hs,he=geo;L,LU=interval(c,ls,le,obs);HL,H=interval(c,hs,he,obs)
 if mode=='envelope':gap=float(L[:,ix].min()-H[:,iy].max())
 else:gap=float(np.min(L[:,ix].min(axis=1)-H[:,iy].max(axis=1)))
 # candidate is uniquely fixed when nominal margin certified. If some pair's optimistic
 # separation is too small, no further acquisition can certify that candidate.
 optim=float(np.min(LU[:,ix].min(axis=1)-HL[:,iy].max(axis=1)))
 return sel,ng,gap,optim,L,H

def policy(c0,obs0,Q,a,b,k,geo,gamma,mode,maxrounds=4,batch=16):
 c=c0.copy();obs=obs0.copy();trace=[];rounds=0;ls,le,hs,he=geo
 t=time.perf_counter()
 for it in range(maxrounds+1):
  sel,ng,gap,optim,L,H=assess(c,obs,a,b,k,geo,'coupled');win=np.zeros(len(a),bool);win[sel]=True;ix=np.flatnonzero(win);iy=np.flatnonzero(~win)
  if gap>=gamma or it==maxrounds or (ng>=gamma and optim<gamma):break
  # nominal candidate may change if the nominal decision has not yet been certified.
  x=ix[np.argmin(L[:,ix],axis=1)];y=iy[np.argmax(H[:,iy],axis=1)];j=np.arange(len(x));bad=(L[j,x]-H[j,y])<gamma
  z=np.concatenate([ls[j,x][bad],le[j,x][bad],hs[j,y][bad],he[j,y][bad]])
  if ng<gamma:
   nl,nh=bh(c,a,b,obs);_,xx,yy,_=top(nl,nh,k);z=np.r_[z,a[xx],b[xx],a[yy],b[yy]]
  z=z[(z>c[0])&(z<c[-1])];z,freq=np.unique(z,return_counts=True);m=~np.isin(z,c);z=z[m];freq=freq[m]
  if not len(z):break
  jj=np.searchsorted(c,z);mass=obs[c[jj]]-obs[c[jj-1]];valid=mass>0;z=z[valid];freq=freq[valid];mass=mass[valid]
  if not len(z):break
  order=np.lexsort((z,-freq,-freq*mass));take=z[order[:batch]];obs[take]=Q[take];c=np.union1d(c,take);trace.extend(take.tolist());rounds+=1
 return sel,gap,len(trace),rounds,time.perf_counter()-t,trace

def run():
 verify();rng=np.random.default_rng(2026120803);rows=[];invalid=[]
 for name,Q,s,e in padded_cases():
  n=len(Q)-1
  for step in [5,60,300]:
   # same reporting phase inside original order; extra pad endpoints are initial data.
   c=np.unique(np.r_[0,np.arange(20,n-20,step),n-20,n]);gamma=.001*np.max(np.diff(Q[c]));obs0=np.full(len(Q),np.nan);obs0[c]=Q[c]
   for d in [0,1,2,5,10]:
    scenarios=[('shared',0,s,e)] if d==0 else [('shared',j,s+q,e+q) for j,q in enumerate([-d,0,d])]+[('independent',j,s+rng.integers(-d,d+1,len(s)),e+rng.integers(-d,d+1,len(e))) for j in range(3)]
    for model,rep,a,b in scenarios:
     if np.any(a>=b) or np.any(a[1:]<b[:-1]):invalid.append((name,step,d,model,rep));continue
     geo=sets(a,b,d,model);ls,le,hs,he=geo;assert ls.min()>=0 and hs.min()>=0 and le.max()<=n and he.max()<=n
     allb=np.unique(np.r_[a,b,ls.ravel(),le.ravel(),hs.ravel(),he.ravel()]);cf=np.union1d(c,allb);fo=np.full(len(Q),np.nan);fo[cf]=Q[cf]
     for k in [1,3,5]:
      r=speculative(c,a,b,Q,k,gamma,rtt_ms=.1,mbps=.1);z=np.array([int(x) for x in r['trace'].split(';') if x],int);cc=np.union1d(c,z);obs=obs0.copy();obs[z]=Q[z]
      truth=np.argsort(-(Q[e]-Q[s]),kind='stable')[:k];truthmask=np.zeros(len(s),bool);truthmask[truth]=True;truthgap=float((Q[e]-Q[s])[truthmask].min()-(Q[e]-Q[s])[~truthmask].max())
      # Full info reference uses exact energy at all endpoints; exact for shared discrete offsets,
      # conservative sufficient condition for independent nonoverlapping events.
      fsel,fng,fg,_,_,_=assess(cf,fo,a,b,k,geo,'coupled');fenv=assess(cf,fo,a,b,k,geo,'envelope')[2]
      # Independently check full shared oracle against exhaustive top-k per offset.
      if model=='shared':
       vals=Q[he]-Q[hs];fwin=np.zeros(len(a),bool);fwin[fsel]=True;exactgap=float(np.min(vals[:,fwin].min(axis=1)-vals[:,~fwin].max(axis=1)));assert abs(exactgap-fg)<1e-5
      sel,ng,gg,_,_,_=assess(cc,obs,a,b,k,geo,'coupled');env=assess(cc,obs,a,b,k,geo,'envelope')[2]
      # prior independent box applied even to shared scenario for comparison.
      ig=sets(a,b,d,'independent');igap=assess(cc,obs,a,b,k,ig,'coupled')[2];ifull=assess(np.arange(n+1),Q,a,b,k,ig,'coupled')[2]
      assert igap<=env+1e-5 and env<=gg+1e-5 and gg<=fg+1e-5
      base=dict(group=name,step=step,delta=d,model=model,rep=rep,k=k,margin=gamma,truthgap=truthgap,nominal_cert=r['cert'],nominal_queries=r['queries'],nominal_rounds=r['rounds'],full_cert=int(fg>=gamma),full_env_cert=int(fenv>=gamma),full_independent_cert=int(ifull>=gamma),full_gap=fg)
      def add(method,ss,gap,q,rounds,seconds=0,trace=[]):
       cert=gap>=gamma;wrong=cert and (set(ss)!=set(truth) or truthgap<gamma);assert not wrong,(name,step,d,model,rep,k,method,gap,truthgap);assert not cert or fg>=gamma;rows.append(dict(**base,method=method,gap=gap,cert=int(cert),wrong=int(wrong),extra_queries=q,extra_rounds=rounds,seconds=seconds,trace=';'.join(map(str,trace))))
      add('independent_box',sel,igap,0,0);add('offset_envelope',sel,env,0,0);add('coupled_existing',sel,gg,0,0)
      # all uncertain endpoints (one batch); skip if already certified, or impossibility proven.
      rem=np.setdiff1d(allb,cc);add('all_boundary',fsel,fg,len(rem) if gg<gamma else 0,int(gg<gamma and len(rem)>0))
      # Stronger one-round robust bulk: if nominal candidate is fixed, retrieve endpoints
      # only for pairs that fail the current robust separation at any admissible offset.
      # Pairs already safe remain safe by monotonicity. Same impossibility gate as targeted.
      sel,ng,gg,opt,L,H=assess(cc,obs,a,b,k,geo,'coupled');win=np.zeros(len(a),bool);win[sel]=True
      if gg>=gamma or (ng>=gamma and opt<gamma):bb=np.array([],int)
      elif ng<gamma:bb=rem
      else:
       badwin=(L[:,win]-H[:,~win].max(axis=1)[:,None])<gamma
       badlose=(L[:,win].min(axis=1)[:,None]-H[:,~win])<gamma
       bb=np.setdiff1d(np.unique(np.r_[ls[:,win][badwin],le[:,win][badwin],hs[:,~win][badlose],he[:,~win][badlose]]),cc)
      assert set(bb)<=set(rem)
      cb=np.union1d(cc,bb);ob=obs.copy();ob[bb]=Q[bb];bs,bng,bg,_,_,_=assess(cb,ob,a,b,k,geo,'coupled');assert (bg>=gamma)==(fg>=gamma)
      add('screened_robust_bulk',bs,bg,len(bb),int(len(bb)>0))
      for rounds,batch in [(1,16),(4,16),(8,32)]:
       ss,gap,q,rr,seconds,tr=policy(cc,obs,Q,a,b,k,geo,gamma,'coupled',rounds,batch);assert set(tr)<=set(rem);add(f'critical_{rounds}x{batch}',ss,gap,q,rr,seconds,tr)
  pd.DataFrame(rows).to_csv(R/'CNC_U_results.csv',index=False);pd.DataFrame(invalid,columns=['group','step','delta','model','rep']).to_csv(R/'CNC_U_invalid.csv',index=False);print(name,len(rows),flush=True)
 print('done',len(rows),len(invalid))
if __name__=='__main__':run()
