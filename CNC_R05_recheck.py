from CNC_R01_R06 import *
import sys
source=sys.argv[1];rows=[]
for name,Q,s,e,step in (data1() if source=='500Hz' else data2()):
 n=len(Q)-1;order=np.sort(Q[e]-Q[s])[::-1]
 for phase in [0,step//4,step//2,3*step//4]:
  c=np.unique(np.r_[0,np.arange(phase,n,step),n])
  for k in [1,3,5]:
   if order[k-1]-order[k]<=TOL:continue
   rows.append(dict(source=source,group=name,phase=phase,k=k,**oracle(c,s,e,Q,k)))
 pd.DataFrame(rows).to_csv(ROOT/f'CNC_R05_oracle_{source}.csv',index=False)
print('done',source,len(rows))
