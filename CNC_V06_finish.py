from CNC_V01_V02_V06 import *
from concurrent.futures import ProcessPoolExecutor,as_completed

def run(d):
 name,Q,s,e,step=d;rows=[];old=pd.read_csv(ROOT/'CNC_R05_oracle_1Hz.csv');old=old[old.group==name]
 for _,r in old.iterrows():
  n=len(Q)-1;phase=int(r.phase);k=int(r.k);c=np.unique(np.r_[0,np.arange(phase,n,step),n]);margin=.001*np.max(np.diff(Q[c]));t=np.sort(Q[e]-Q[s])[::-1];g=t[k-1]-t[k];o=oracle(c,s,e,Q,k,margin);rows.append(dict(source='1Hz',group=name,phase=phase,k=k,margin=margin,true_gap=g,old_oracle=r.oracle,**o))
 return rows
if __name__=='__main__':
 prior=pd.read_csv(ROOT/'CNC_V02_V06_1Hz.csv').drop_duplicates(['group','phase','k']);cols=['source','group','phase','k','margin','true_gap','old_oracle','oracle','verified','solver_status','gap','margin_found','dual'];prior=prior[cols];done=set(prior.group);ds=[d for d in data2() if d[0] not in done];rows=[]
 with ProcessPoolExecutor(max_workers=4) as pool:
  for f in as_completed([pool.submit(run,d) for d in ds]):
   rows+=f.result();pd.concat([prior,pd.DataFrame(rows)],ignore_index=True).to_csv(ROOT/'CNC_V06_oracle_1Hz.csv',index=False);print(len(rows),flush=True)
