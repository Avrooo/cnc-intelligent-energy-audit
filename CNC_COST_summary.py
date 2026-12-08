import pandas as pd,numpy as np
from pathlib import Path
R=Path(__file__).parent
profiles=[('constrained',.1,.1),('balanced',1.,1.),('remote',50.,10.)]
rows=[];individual=[];boots=[]
for study,fn in [('development','CNC_COST_500Hz.csv'),('cross_machine','CNC_COST_1Hz.csv'),('new_offset','CNC_COST_frozen_1Hz.csv')]:
 d=pd.read_csv(R/fn);assert not d.duplicated(['group','phase','k','method','B','profile']).any();assert not (d.cert!=d.eligible.astype(int)).any();assert not d.wrong.any();assert not (d.queries>d.bound).any();assert not (d.outside>3*d.packing).any()
 for pr,rtt,bw in profiles:
  g=d[d.eligible & d.profile.isin(['all',pr])].copy();g['payload']=16*g.queries+40*g.rounds;g['network_ms']=g.rounds*rtt+g.payload*.008/bw;g['total_ms']=g.network_ms+1000*g.seconds
  g['policy']=np.where(g.method=='bank','fixed_'+g.B.astype(str),g.method)
  b=g[g.method=='screened_bulk'].copy();already=b.rounds==0
  for method in ['direct_events','trusted_edge']:
   x=b.copy();x['policy']=method;x['payload']=np.where(already,0,40+12*(x.events if method=='direct_events' else x.k));x['network_ms']=x.rounds*rtt+x.payload*.008/bw;x['total_ms']=np.nan;x['queries']=np.nan;g=pd.concat([g,x],ignore_index=True)
  g['study']=study;g['network_profile']=pr;individual.append(g)
  for pol,x in g.groupby('policy'):
   rows.append(dict(study=study,profile=pr,policy=pol,cases=len(x),queries=x.queries.sum(min_count=1),rounds=x.rounds.sum(),payload_bytes=x.payload.sum(),network_ms=x.network_ms.sum(),median_network_ms=x.network_ms.median(),median_total_ms=x.total_ms.median() if x.total_ms.notna().all() else np.nan,combined_ms=x.total_ms.sum() if x.total_ms.notna().all() else np.nan))
  if study!='development':
   best=g[g.policy.str.startswith('fixed')].groupby('policy').network_ms.sum().idxmin()
   for target in ['cost','router'] if study=='new_offset' else ['cost']:
    a=g[g.policy==best].merge(g[g.policy==target],on=['group','phase','k'],suffixes=('_base','_new'));cl=a.groupby('group')[['network_ms_base','network_ms_new']].sum().to_numpy();rng=np.random.default_rng(812);x=cl[rng.integers(0,len(cl),(5000,len(cl)))].sum(1);pct=100*(1-x[:,1]/x[:,0]);boots.append(dict(study=study,profile=pr,policy=target,baseline=best,reduction=100*(1-cl[:,1].sum()/cl[:,0].sum()),low=np.quantile(pct,.025),high=np.quantile(pct,.975),better=(a.network_ms_new<a.network_ms_base).sum(),equal=np.isclose(a.network_ms_new,a.network_ms_base).sum(),worse=(a.network_ms_new>a.network_ms_base).sum()))
pd.DataFrame(rows).to_csv(R/'CNC_COST_summary.csv',index=False);pd.DataFrame(boots).to_csv(R/'CNC_COST_bootstrap.csv',index=False)
print(pd.DataFrame(rows).query("study=='new_offset' and policy in ['cost','router','screened_bulk','direct_events','trusted_edge','fixed_16','fixed_8','fixed_1']").to_string(index=False));print(pd.DataFrame(boots).round(2).to_string(index=False))
