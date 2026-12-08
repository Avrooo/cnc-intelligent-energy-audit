from CNC_RESERVED_proxy import *
if __name__=='__main__':
 cases=prepare()
 prev=pd.read_csv(ROOT/'CNC_RESERVED_proxy_results.csv')
 seen=set(prev.group)
 cases=[c for c in cases if c[1][0] not in seen]
 rows=[]
 with ProcessPoolExecutor(max_workers=4) as ex:
  for f in as_completed([ex.submit(job,c) for c in cases]):
   rows+=f.result()
 result=pd.concat([prev,pd.DataFrame(rows)],ignore_index=True)
 assert result.group.nunique()==47 and len(result)==987
 result.to_csv(ROOT/'CNC_RESERVED_complete_results.csv',index=False)
 print('Complete',result.shape,flush=True)
