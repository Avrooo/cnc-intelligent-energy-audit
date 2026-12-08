import numpy as np,pandas as pd
from pathlib import Path
ROOT=Path(__file__).resolve().parent
rng=np.random.default_rng(20261208); out=[]
for src in ['500Hz','1Hz']:
 p=pd.read_csv(ROOT/f'CNC_PMCA_{src}.csv');b=pd.read_csv(ROOT/f'CNC_R06_comparison_{src}.csv');d=p.merge(b[['group','phase','k','pred_threshold','critical_split','critical_width','oracle']],on=['group','phase','k'],validate='many_to_one');d.to_csv(ROOT/f'CNC_PMCA_comparison_{src}.csv',index=False)
 for method,x in d.groupby('method'):
  z=x.assign(diff=x.pred_threshold-x.queries);g=z.groupby('group').agg(diff=('diff','sum'),n=('diff','size'),pgto=('pred_threshold','sum'));i=rng.integers(0,len(g),(10000,len(g)));boot=g['diff'].to_numpy()[i].sum(axis=1)/g['n'].to_numpy()[i].sum(axis=1);pct=100*g['diff'].to_numpy()[i].sum(axis=1)/g['pgto'].to_numpy()[i].sum(axis=1)
  out.append(dict(source=src,method=method,groups=len(g),cases=len(x),queries=x.queries.sum(),pgto=x.pred_threshold.sum(),original=x.critical_split.sum(),simple=x.critical_width.sum(),oracle=x.oracle.sum(),cert=x.cert.sum(),wrong=x.wrong.sum(),better=(z['diff']>0).sum(),equal=(z['diff']==0).sum(),worse=(z['diff']<0).sum(),median_seconds=x.seconds.median(),mean_savings=z['diff'].mean(),ci_low=np.quantile(boot,.025),ci_high=np.quantile(boot,.975),pct_savings=100*z['diff'].sum()/x.pred_threshold.sum(),pct_ci_low=np.quantile(pct,.025),pct_ci_high=np.quantile(pct,.975),fallback=x.fallback.sum(),below_oracle=(x.queries<x.oracle).sum()))
  if method=='trend_replan': print(src,x.groupby('k')[['queries','pred_threshold','critical_split','oracle']].mean().to_string())
r=pd.DataFrame(out);r.to_csv(ROOT/'CNC_PMCA_summary.csv',index=False);print(r.to_string(index=False))
