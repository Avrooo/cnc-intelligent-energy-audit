"""Check published snapshots and a small data-free algorithm replay."""
from pathlib import Path
import hashlib,json
import numpy as np
import pandas as pd
R=Path(__file__).resolve().parent
f=json.loads((R/'CNC_MICHIGAN_freeze.json').read_text())['sha256']
assert len(f)==42
for n,h in f.items(): assert hashlib.sha256((R/n).read_bytes()).hexdigest()==h,n
b=pd.read_csv(R/'CNC_FINAL_benchmark.csv'); assert len(b)==9156 and not b.timeout.any() and b.wrong.sum()==0 and (b.cert==b.eligible.astype(int)).all()
k=b[['source','group','step','k','eligible']].drop_duplicates();assert len(k)==174 and k.eligible.sum()==155
u=pd.read_csv(R/'CNC_U_results.csv');assert len(u)==21504 and u.wrong.sum()==0 and (u.cert<=u.full_cert).all()
n=pd.read_csv(R/'CNC_FINAL_noise.csv');assert len(n)==8004 and n.robust_wrong_reference.sum()==0
assert sum(len(pd.read_csv(R/x)) for x in ['CNC_V3_comparison.csv','CNC_V3_batch.csv','CNC_V3_direct.csv'])==10266
from CNC_T01_T04 import speculative, bulk
Q=np.array([0.,3.,6.,7.,8.,9.,10.]); c=np.array([0,3,6]); s=np.array([0,2,4]); e=np.array([2,4,6]);
for rt,bw in [(0.1,0.1),(1.,1.),(50.,10.)]:
    z=speculative(c,s,e,Q,1,1.,rt,bw);base=bulk(c,s,e,Q,1,1.,True)
    assert z['cert']==1 and z['wrong']==0 and z['rounds']<=2 and z['queries']<=base['queries']
print('PASS: 42 frozen hashes; 174 cases; 9,156 benchmark rows; 8,004 noise trials; 21,504 timing evaluations; 10,266 follow-up executions; synthetic replay.')
