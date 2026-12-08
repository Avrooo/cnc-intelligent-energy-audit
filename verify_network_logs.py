from pathlib import Path
import json,hashlib
import pandas as pd
R=Path(__file__).resolve().parent
x=pd.read_csv(R/'CNC_NETWORK_trials.csv'); keys=['source','group','step','k']
assert len(x)==495 and x.groupby(keys+['profile','method']).size().eq(3).all()
assert x.groupby(keys).ngroups==11 and x.eligible.sum()==405
assert x.cert.astype(bool).eq(x.eligible).all() and x.wrong.sum()==0
assert (x.app_bytes==16*x.queries+40*x.rounds).all()
for row in x.itertuples():
 b=json.loads(row.batches); flat=[i for s in b for i in s]
 assert len(b)==row.rounds and len(flat)==row.queries and len(set(flat))==len(flat)
 assert ';'.join(map(str,flat))==(str(row.trace) if pd.notna(row.trace) else '')
assert x.groupby(keys+['profile','method']).trace.nunique(dropna=False).max()==1
assert x.loc[x.method=='proposed','rounds'].max()<=2
manifest=json.loads((R/'CNC_MICHIGAN_freeze.json').read_text())['sha256']
assert all(hashlib.sha256((R/k).read_bytes()).hexdigest()==v for k,v in manifest.items())
m=x[x.eligible].groupby(keys+['profile','method']).wall_ms.median().unstack(); rows=[]
for profile,g in m.groupby('profile'):
 for comparator in ['bulk','CAS-row','CAS-pair','vector']:
  a=g[comparator]-g.proposed; rows.append(dict(profile=profile,comparator=comparator,n=len(a),median_difference_ms=a.median(),q25_ms=a.quantile(.25),q75_ms=a.quantile(.75),proposed_faster=int((a>0).sum()),pooled_reduction_pct=100*(1-g.proposed.median()/g[comparator].median())))
print(pd.DataFrame(rows).to_string(index=False)); print('PASS: log and manifest integrity')
