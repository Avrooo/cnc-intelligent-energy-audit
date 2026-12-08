import pandas as pd,numpy as np
from pathlib import Path
R=Path(__file__).parent;allrows=[];cost=[];audit=[]
for src in ['500Hz','1Hz']:
 d=pd.concat([pd.read_csv(R/f'CNC_W04_W07{v}_{src}.csv') for v in ['', '_extra','_batch3']],ignore_index=True)
 o=pd.read_csv(R/('CNC_V06_oracle_1Hz.csv' if src=='1Hz' else 'CNC_V02_V06_500Hz.csv')).drop_duplicates(['group','phase','k'])
 d=d.merge(o[['group','phase','k','oracle']],on=['group','phase','k'],validate='many_to_one');assert len(d)==(360 if src=='500Hz' else 837)
 d['bound_violation']=d.queries>d.bound;d['packing_violation']=d.packing>d.oracle;d['competitive_violation']=d.queries>(d.max_bank+d.p)*d.oracle
 d.to_csv(R/f'CNC_W04_W07_matched_{src}.csv',index=False)
 for (method,p,B),g in d.groupby(['method','p','B']):
  allrows.append(dict(source=src,method=method,p=p,B=B,cases=len(g),queries=g.queries.sum(),rounds=g.rounds.sum(),cert=g.cert.sum(),wrong=g.wrong.sum(),forced=g.forced.sum(),median_ms=1000*g.seconds.median(),oracle=g.oracle.sum(),max_ratio=(g.queries/g.oracle.replace(0,np.nan)).max(),witness_checks=g.checks.sum(),failed_checks=g.fails.sum(),max_witness=g.max_bank.max(),bound_violations=g.bound_violation.sum(),packing_violations=g.packing_violation.sum(),competitive_violations=g.competitive_violation.sum()))
 base=pd.read_csv(R/f'CNC_V03_V05_{src}.csv');base=base[base.eligible]
 for method,g in base.groupby('method'):
  allrows.append(dict(source=src,method=method,p=np.nan,B=1,cases=len(g),queries=g.queries.sum(),rounds=g.queries.sum(),cert=g.cert.sum(),wrong=g.wrong.sum(),median_ms=1000*g.seconds.median()))
 v=pd.read_csv(R/f'CNC_V01_{src}.csv');v=v[['group','phase','k','direct_events_sunk','all_boundary_sunk','raw_history','edge_topk']]
 for B,g in d[(d.method=='bank')&(d.p==3)].groupby('B'):
  g=g.merge(v,on=['group','phase','k'],validate='one_to_one');g['payload_bytes']=16*g.queries+40*g.rounds
  for rtt in [1,10,50,100,200]:
   for mbps in [1,10,100]:
    # modeled query and response payload; no protocol overhead beyond assumed header, no server time
    t=g.rounds*rtt/1000+8*g.payload_bytes/(mbps*1e6)
    direct=(rtt/1000+8*g.direct_events_sunk/(mbps*1e6))
    cost.append(dict(source=src,p=3,B=B,rtt_ms=rtt,mbps=mbps,cases=len(g),q=g.queries.sum(),rounds=g.rounds.sum(),payload_bytes=g.payload_bytes.sum(),direct_bytes=g.direct_events_sunk.sum(),boundary_bytes=g.all_boundary_sunk.sum(),edge_bytes=g.edge_topk.sum(),median_network_ms=t.median()*1000,median_with_recorded_compute_ms=(t+g.seconds).median()*1000,median_direct_network_ms=direct.median()*1000,beats_direct_network_cases=(t<direct).sum()))
pd.DataFrame(allrows).to_csv(R/'CNC_W04_W07_summary.csv',index=False);pd.DataFrame(cost).to_csv(R/'CNC_W07_latency_model.csv',index=False)
