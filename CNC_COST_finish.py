from CNC_COST import *
from pathlib import Path
src='1Hz'; path=ROOT/f'CNC_COST_{src}.csv';old=pd.read_csv(path);ds=list(data2());done=set(old.group);jobs=[(src,d,[(2,k) for k in [1,3,5]]) for d in ds if d[0] not in done];rows=old.to_dict('records')
with ProcessPoolExecutor(max_workers=6) as ex:
 for f in as_completed([ex.submit(job,j) for j in jobs]):
  rows+=f.result();pd.DataFrame(rows).to_csv(path,index=False);print(len(rows),flush=True)
