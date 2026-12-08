import pandas as pd
from pathlib import Path
R=Path('/mnt/data');d=pd.read_csv(R/'CNC_U_results.csv')
for keys,file in [(['model','delta','method'],'CNC_U_summary.csv'),(['model','step','method'],'CNC_U_reporting_summary.csv')]:
 x=d if 'delta' in keys else d[d.delta>0]
 g=x.groupby(keys).agg(n=('cert','size'),cert=('cert','sum'),full=('full_cert','sum'),q=('extra_queries','sum'),r=('extra_rounds','sum'),wrong=('wrong','sum')).reset_index();g['coverage']=g.cert/g.n;g['oracle_recovery']=g.cert/g.full;g.to_csv(R/file,index=False)
