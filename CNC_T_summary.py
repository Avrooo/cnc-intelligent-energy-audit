import pandas as pd,numpy as np
rows=[];allrows=[];bt=[];rng=np.random.default_rng(3917)
for src in ['500Hz','1Hz','reserved_proxy']:
 x=pd.read_csv(f'CNC_T_{src}.csv'); y=x[x.eligible].copy(); y['bytes']=16*y.queries+40*y.rounds;y['comp']=1000*y.seconds
 for nm,r,b in [('low',.1,.1),('balanced',1,1),('remote',50,10)]:y[nm]=y.comp+r*y.rounds+8*y.bytes/(b*1000)
 z=y.groupby('method').agg(n=('queries','size'),q=('queries','sum'),r=('rounds','sum'),bytes=('bytes','sum'),comp=('comp','median'),low=('low','median'),balanced=('balanced','median'),remote=('remote','median'),first=('firstsuccess','sum'),sent=('firstsent','sum')).reset_index();z.insert(0,'dataset',src);rows.append(z);allrows.append(y)
 base=x[x.method=='screened_bulk'].set_index(['group','phase','k']); violations=0
 for v in x[x.method.str.startswith('speculative')].itertuples():
  ref=base.loc[(v.group,v.phase,v.k)]; parse=lambda a:set(map(int,str(a).split(';'))) if pd.notna(a) else set(); violations+=int(not parse(v.trace)<=parse(ref.trace) or v.rounds>2 or v.queries>ref.queries or bool(v.cert)!=bool(v.eligible))
 print(src,'violations',violations,'cert mismatch',((x.cert!=x.eligible)|(x.wrong>0)).sum());print(z.round(3).to_string(index=False))
 for profile in ['low','balanced','remote']:
  v=y.pivot(index=['group','phase','k'],columns='method',values=profile);a=f'speculative_{profile}'
  # Bootstrap ratio of medians at recording/segment level, paired cluster resampling.
  for b in ['screened_bulk','two_sided_bulk','vector_adaptive','local_adaptive']:
   groups=[g[[a,b]].to_numpy() for _,g in v.groupby(level='group')]; vals=[]
   for _ in range(2000):
    q=np.concatenate([groups[i] for i in rng.integers(0,len(groups),len(groups))]); med=np.median(q,axis=0);vals.append(100*(1-med[0]/med[1]))
   bt.append(dict(dataset=src,profile=profile,baseline=b,reduction=100*(1-v[a].median()/v[b].median()),lo=np.quantile(vals,.025),hi=np.quantile(vals,.975),wins=int((v[a]<v[b]).sum()),n=len(v)))
pd.concat(rows).to_csv('CNC_T_summary.csv',index=False);pd.DataFrame(bt).to_csv('CNC_T_bootstrap.csv',index=False)
y=allrows[-1];y['machine']=y.group.str.split('_dataset').str[0];print('\nPER NEW MACHINE');print(y.groupby(['machine','method'])[['low','balanced','remote']].median().round(2).to_string());print('\nBOOTSTRAP reserved');print(pd.DataFrame(bt).query('dataset=="reserved_proxy"').round(2).to_string(index=False))
