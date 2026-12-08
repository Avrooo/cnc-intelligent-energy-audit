import numpy as np,pandas as pd
from pathlib import Path
R=Path('/mnt/data');p={'low':(.1,.1),'balanced':(1.,1.),'remote':(50.,10.)}
for kind,var in [('noise','rho'),('timestamp','delta')]:
 x=pd.read_csv(R/f'CNC_FINAL_{kind}_with_oracle.csv');fields=['observed_cert','observed_wrong','nominal_wrong_reference','nominal_margin_failure','robust_cert','robust_wrong_reference','robust_margin_failure','full_info_robust'];g=x.groupby(var)[fields].sum();g.insert(0,'trials',x.groupby(var).size());g['coverage_pct']=100*g.robust_cert/g.trials;g['fraction_full_info_pct']=100*g.robust_cert/g.full_info_robust;g.to_csv(R/f'CNC_FINAL_{kind}_summary.csv');print(kind,g.to_string())
x=pd.read_csv(R/'CNC_FINAL_benchmark.csv');keys=['source','group','step','k','eligible','method','profile'];a=x.groupby(keys,as_index=False).agg(comp_ms=('wall_ms','median'),q=('queries','median'),rounds=('rounds','median'),cert=('cert','min'),q_min=('queries','min'),q_max=('queries','max'),rep=('rep','size'),timing_min=('wall_ms','min'),timing_max=('wall_ms','max'));assert not x.timeout.any() and not x.wrong.any() and (x.cert==x.eligible).all() and (a.q_min==a.q_max).all();a.to_csv(R/'CNC_FINAL_benchmark_case_medians.csv',index=False);a=a[a.eligible];z=[];comparisons=[];rng=np.random.default_rng(2026120804)
for profile,(r,b) in p.items():
 f=a[a.profile.isin([profile,'all'])].copy();f['cost']=f.comp_ms+r*f.rounds+8*(16*f.q+40*f.rounds)/(b*1000);f['net']=f.cost-f.comp_ms;f['bytes']=16*f.q+40*f.rounds
 s=f.groupby(['source','step','method']).agg(n=('q','size'),queries=('q','sum'),rounds=('rounds','sum'),bytes=('bytes','sum'),comp=('comp_ms','median'),cost=('cost','median'),net=('net','median')).reset_index();s['profile']=profile;z.append(s)
 for (src,step),g in s.groupby(['source','step']):
  prop='proposed_'+profile;best=g[g.method!=prop].sort_values('cost').iloc[0].method;ff=f[(f.source==src)&(f.step==step)];pivot=ff.pivot(index=['group','k'],columns='method',values='cost');assert not pivot.isna().any().any();group_indices=[np.flatnonzero(pivot.index.get_level_values(0)==group) for group in pivot.index.get_level_values(0).unique()];u=pivot[prop].to_numpy();expost=pivot.drop(columns=prop).min(axis=1).to_numpy()
  for comparator in sorted({best,'screened_bulk'}):
   v=pivot[comparator].to_numpy();boots=[]
   for _ in range(3000):
    ii=np.concatenate([group_indices[i] for i in rng.integers(0,len(group_indices),len(group_indices))]);den=np.median(v[ii]);boots.append(100*(1-np.median(u[ii])/den))
   comparisons.append(dict(source=src,step=step,profile=profile,comparator=comparator,is_best_median=comparator==best,n=len(u),proposed_ms=np.median(u),baseline_ms=np.median(v),improvement_pct=100*(1-np.median(u)/np.median(v)),lo=np.quantile(boots,.025),hi=np.quantile(boots,.975),wins=int(np.sum(u<v)),ties=int(np.sum(u==v)),wins_against_expost_best=int(np.sum(u<expost)),expost_best_median_ms=np.median(expost)))
pd.concat(z).to_csv(R/'CNC_FINAL_benchmark_summary.csv',index=False);c=pd.DataFrame(comparisons);c.to_csv(R/'CNC_FINAL_benchmark_comparisons.csv',index=False);print(c[c.is_best_median].to_string(index=False));print('repeated groups',a[a.rep==5].groupby('method').size().to_dict());print('runtime noise',a[(a.rep==5)&(a.method=='proposed_low')].assign(spread=lambda d:(d.timing_max-d.timing_min)/d.comp_ms).spread.median())
