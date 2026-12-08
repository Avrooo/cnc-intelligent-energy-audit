"""Unmodified T01–T04 algorithms; secondary recorded-signal proxy only.
Use nominal 0.1 s sample duration (no timestamps), active Layer labels and contiguous
sequence-number runs of 0.2–8 s, 1 s periodic reports, phase zero, K=1,3,5.
The README's warning flags all rows; these are not validated physical energies.
"""
import hashlib,json,zipfile
from pathlib import Path
import numpy as np,pandas as pd
ROOT=Path('/mnt/data')
# Hash exact code before any performance evaluation; no tuning after upload.
modules=sorted(ROOT.glob('CNC_*.py'))
freeze={'sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in modules if p.name!='CNC_MICHIGAN_audit.py'},'protocol':__doc__,'input_sha256':hashlib.sha256((ROOT/'archive.zip').read_bytes()).hexdigest()}
(ROOT/'CNC_MICHIGAN_freeze.json').write_text(json.dumps(freeze,indent=2))
from CNC_T01_T04 import job2
from concurrent.futures import ProcessPoolExecutor,as_completed

def prepare():
 rows=[];cases=[]
 with zipfile.ZipFile(ROOT/'archive.zip') as z:
  meta=pd.read_csv(z.open('train.csv')).set_index(' No' if ' No' in pd.read_csv(z.open('train.csv')).columns else pd.read_csv(z.open('train.csv')).columns[0])
  for name in sorted(n for n in z.namelist() if n.startswith('experiment_') and n.endswith('.csv')):
   d=pd.read_csv(z.open(name)); n=len(d);p=d.Machining_Process;seq=d.M1_sequence_number;w=d.S1_OutputPower.to_numpy(float);active=p.str.startswith('Layer').to_numpy();s=np.flatnonzero((p.ne(p.shift())|seq.ne(seq.shift())).to_numpy());e=np.r_[s[1:],n];m=active[s]&(e-s>=2)&(e-s<=80);s=s[m];e=e[m];f=d.M1_CURRENT_FEEDRATE.eq(50);x=d.X1_ActualPosition.eq(198);g=d.M1_CURRENT_PROGRAM_NUMBER.ne(0);bad=(f|x|g).to_numpy();stagecount=int((p.ne(p.shift()).to_numpy()&active).sum());unflagged=int(sum(not bad[a:b].any() for a,b in zip(s,e)));Q=np.r_[0,np.cumsum(np.maximum(w,0))*.1];run=int(name[11:13]);rows.append(dict(run=name,rows=n,active_stage_runs=stagecount,active_block_events=len(s),flag_feed=int(f.sum()),flag_position=int(x.sum()),flag_program=int(g.sum()),flag_union=int(bad.sum()),unflagged_candidate_events=unflagged,missing_spindle=int((~np.isfinite(w)).sum()),negative_spindle=int((w<0).sum()),machining_finalized=meta.loc[run,'machining_finalized'],primary_eligible=bool(unflagged>=10),proxy_eligible=bool(len(s)>=10 and np.isfinite(w).all())))
   if rows[-1]['proxy_eligible']:cases.append(('Michigan_proxy',(name,Q,s,e,10),0))
 pd.DataFrame(rows).to_csv(ROOT/'CNC_MICHIGAN_audit.csv',index=False)
 return cases
if __name__=='__main__':
 cases=prepare(); print('cases',len(cases),flush=True);rows=[]
 with ProcessPoolExecutor(max_workers=2) as ex:
  for f in as_completed([ex.submit(job2,c) for c in cases]):
   rows+=f.result();print(len(rows),flush=True)
 pd.DataFrame(rows).to_csv(ROOT/'CNC_MICHIGAN_proxy.csv',index=False)
