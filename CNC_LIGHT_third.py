"""Reserved-data runner: canonical NPZ input prepared from raw data without using ranking outcomes.
Each file: Q (nondecreasing cumulative energy on regular native grid), s/e (disjoint
integer event endpoints, sorted), dt (native period seconds). Phase 0; report
interval max(1 second, 5 native samples), rounded up to native grid. No tuning.
"""
from CNC_LIGHT_benchmark import job
from CNC_LIGHT import ROOT
import numpy as np,pandas as pd,sys
from pathlib import Path

def main(folder):
    rows=[];files=sorted(Path(folder).glob('*.npz'))
    if not files:raise ValueError('No canonical reserved NPZ recordings provided')
    for f in files:
        d=np.load(f,allow_pickle=False);Q=np.asarray(d['Q'],float);s=np.asarray(d['s']);e=np.asarray(d['e']);dt=float(d['dt'])
        assert dt>0 and np.all(np.isfinite(Q)) and np.all(np.diff(Q)>=0) and Q.ndim==1
        assert len(s)==len(e) and len(s)>=10 and s.dtype.kind in 'iu' and e.dtype.kind in 'iu'
        assert np.all(s>=0) and np.all(e<len(Q)) and np.all(s<e) and np.all(s[1:]>=e[:-1])
        step=max(5,int(np.ceil(1/dt)));rows+=job(('reserved',(f.stem,Q,s,e,step),0))
    pd.DataFrame(rows).to_csv(ROOT/'CNC_LIGHT_reserved.csv',index=False)
if __name__=='__main__':main(sys.argv[1])
