"""Full-information sufficient-condition comparator; not an implementable policy.
Reproduce exact perturbations using original seeds/order. Compare robust eligibility
if every sampled cumulative value were available; cannot establish necessity of abstention.
"""
from CNC_FINAL_robustness import *
cases=pickle.load(open(R/'CNC_FINAL_case_cache.pkl','rb'));rows=[];rng=np.random.default_rng(2026120801)
for src,name,Q,s,e,steps in cases:
 p=np.diff(Q);n=len(p)
 for step in steps:
  c,gamma=inputs(Q,step)
  for rho in [0,.005,.01,.02,.05,.10]:
   for model in (['none'] if rho==0 else ['iid','report_correlated','event_correlated']):
    for rep in range(1 if rho==0 else 3):
     if model=='none':v=Q.copy()
     else:
      if model=='iid':u=rng.uniform(-rho,rho,n)
      elif model=='report_correlated':u=np.repeat(rng.uniform(-rho,rho,len(c)-1),np.diff(c))
      else:
       u=np.full(n,rng.uniform(-rho,rho));errs=rng.uniform(-rho,rho,len(s))
       for a,b,z in zip(s,e,errs):u[a:b]=z
      v=np.r_[0,np.cumsum(p*(1+u))]
     _,g=inputs(v,step);y=v[e]-v[s];L=y/(1+rho);H=y/(1-rho)
     for k in [1,3,5]:
      a,_,_,gap=top(L,H,k);rows.append(dict(source=src,group=name,step=step,k=k,rho=rho,model=model,rep=rep,full_info_robust=int(gap>=g),observed_gap=truth(v,s,e,k)[1]))
noise=pd.DataFrame(rows);prev=pd.read_csv(R/'CNC_FINAL_noise.csv');keys=['source','group','step','k','rho','model','rep'];x=prev.merge(noise,on=keys,validate='one_to_one',suffixes=('','_oracle'));assert len(x)==len(prev)==len(noise);assert np.allclose(x.observed_gap,x.observed_gap_oracle,rtol=1e-10,atol=1e-8);assert (x.robust_cert<=x.full_info_robust).all();x.drop(columns='observed_gap_oracle').to_csv(R/'CNC_FINAL_noise_with_oracle.csv',index=False)
rows=[];rng=np.random.default_rng(2026120802)
for src,name,Q,s,e,steps in cases:
 if src!='CMX600V':continue
 n=len(Q)-1
 for step in steps:
  c,gamma=inputs(Q,step)
  for delta in [0,1,2,5,10]:
   for model,rep in ([('none',0)] if not delta else [('global_early',0),('global_late',0)]+[('independent',i) for i in range(3)]):
    if model=='none':a,b=s.copy(),e.copy()
    elif model.startswith('global'):
     q=delta if model=='global_late' else -delta;a=np.clip(s+q,0,n);b=np.clip(e+q,0,n)
    else:a=np.clip(s+rng.integers(-delta,delta+1,len(s)),0,n);b=np.clip(e+rng.integers(-delta,delta+1,len(e)),0,n)
    if np.any(a>=b) or np.any(a[1:]<b[:-1]):continue
    L=np.maximum(Q[np.maximum(b-delta,0)]-Q[np.minimum(a+delta,n)],0);H=Q[np.minimum(b+delta,n)]-Q[np.maximum(a-delta,0)]
    for k in [1,3,5]:
     sel,_,_,gap=top(L,H,k);rows.append(dict(source=src,group=name,step=step,k=k,delta=delta,model=model,rep=rep,full_info_robust=int(gap>=gamma),observed_gap=truth(Q,a,b,k)[1]))
prev=pd.read_csv(R/'CNC_FINAL_timestamp.csv');prev=prev[~prev.invalid];keys=['source','group','step','k','delta','model','rep'];y=prev.merge(pd.DataFrame(rows),on=keys,validate='one_to_one',suffixes=('','_oracle'));assert len(y)==len(prev)==len(rows);assert np.allclose(y.observed_gap,y.observed_gap_oracle,rtol=1e-10,atol=1e-8);assert (y.robust_cert<=y.full_info_robust).all();y.drop(columns='observed_gap_oracle').to_csv(R/'CNC_FINAL_timestamp_with_oracle.csv',index=False)
print(x.groupby('rho')[['observed_cert','robust_cert','full_info_robust']].sum().to_string());print(y.groupby('delta')[['observed_cert','robust_cert','full_info_robust']].sum().to_string())
