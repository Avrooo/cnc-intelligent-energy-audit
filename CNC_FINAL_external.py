"""Frozen algorithm; Graz follows original 500 Hz protocol; CMX uses native 1 Hz power/MES production events grouped by order, positive import energy (left rectangle), no gap imputation. 5 s primary reports; 60 and 300 s predeclared long-cycle stress scenarios. K=1,3,5; zero phase; margin .001 maximum report energy."""
import numpy as np,pandas as pd,zipfile,io,json,hashlib,orjson,sys
from pathlib import Path
from CNC_T01_T04 import speculative,twoside,bulk
R=Path('/mnt/data'); freeze=json.load(open(R/'CNC_MICHIGAN_freeze.json')); assert all(hashlib.sha256((R/k).read_bytes()).hexdigest()==v for k,v in freeze['sha256'].items()); print('verified',len(freeze['sha256']),flush=True)

def evaluate(name,Q,s,e,step,source):
 n=len(Q)-1;c=np.unique(np.r_[0,np.arange(0,n,step),n]);margin=.001*np.max(np.diff(Q[c]));y=np.sort(Q[e]-Q[s])[::-1];rows=[]
 if margin<=0 or len(s)<10:return rows
 for k in [1,3,5]:
  b=dict(source=source,group=name,step=step,k=k,eligible=bool(y[k-1]-y[k]>=margin),events=len(s),duration_ratio=float(np.median(e-s)/step),margin=margin)
  for label,fn in [('screened_bulk',lambda:bulk(c,s,e,Q,k,margin,True)),('two_sided_bulk',lambda:twoside(c,s,e,Q,k,margin)),('speculative_balanced',lambda:speculative(c,s,e,Q,k,margin)),('speculative_low',lambda:speculative(c,s,e,Q,k,margin,rtt_ms=.1,mbps=.1)),('speculative_remote',lambda:speculative(c,s,e,Q,k,margin,rtt_ms=50,mbps=10))]:rows.append(dict(**b,method=label,**fn()))
 return rows

def germany():
 d=pd.read_csv(R/'ts_load_profile_CMX600V.txt',sep='\t',decimal=',');t=pd.to_datetime(d.iloc[:,0],format='%d.%m.%Y %H:%M:%S');w=d.iloc[:,1].to_numpy();ti=t.astype('int64').to_numpy()//10**9
 m=pd.read_csv(R/'MES_Export_timestamps_CMX600V.txt',sep='\t'); m['s']=pd.to_datetime(m.iloc[:,0],format='%d.%m.%Y %H:%M:%S').astype('int64')//10**9;m['e']=pd.to_datetime(m.iloc[:,1],format='%d.%m.%Y %H:%M:%S').astype('int64')//10**9;m=m[m.iloc[:,3].str.strip()=='production'].sort_values('s').copy();s=m.s.to_numpy();e=m.e.to_numpy();si=np.searchsorted(ti,s);ei=np.searchsorted(ti,e);valid=(si<len(ti))&(ei<len(ti));valid &= (ti[np.minimum(si,len(ti)-1)]==s)&(ti[np.minimum(ei,len(ti)-1)]==e)&(e>s)&(ei-si==e-s);m['valid']=valid;m['si']=si;m['ei']=ei;m['positive_Wh']=np.nan;m['net_Wh']=np.nan;Q=np.r_[0,np.cumsum(w.clip(0))];N=np.r_[0,np.cumsum(w)];m.loc[valid,'positive_Wh']=(Q[ei[valid]]-Q[si[valid]])/3600;m.loc[valid,'net_Wh']=(N[ei[valid]]-N[si[valid]])/3600;m.to_csv(R/'CNC_FINAL_CMX_events.csv',index=False)
 rows=[]; audits=[]
 for name,g in m.groupby(m.columns[4]):
  g=g[g.valid]; a=g.si.to_numpy();b=g.ei.to_numpy();ok=len(a)>=10 and np.all(a[1:]>=b[:-1]) and (ti[b[-1]]-ti[a[0]]==b[-1]-a[0]) if len(a) else False;audits.append(dict(group=name,events=len(a),eligible=ok,median_duration_s=float(np.median(b-a)) if len(a) else np.nan))
  if ok:
   lo=a[0];hi=b[-1];q=Q[lo:hi+1]-Q[lo]
   for step in [5,60,300]: rows+=evaluate(name,q,a-lo,b-lo,step,'CMX600V')
 pd.DataFrame(audits).to_csv(R/'CNC_FINAL_CMX_audit.csv',index=False);pd.DataFrame(rows).to_csv(R/'CNC_FINAL_CMX_results.csv',index=False);print('CMX',len(m),sum(valid),audits,flush=True)

def graz():
 o=zipfile.ZipFile(next(R.glob('*Machining*.zip'))); i=zipfile.ZipFile(io.BytesIO(o.read(o.namelist()[0]))); orig=[]
 for n in i.namelist():
  if '/Raw Datasets (.json)/' in n and n.endswith('.json') and not n.endswith('config.json'):
   with i.open(n) as f:
    # header line sometimes compact; use full parse for robust check
    h=orjson.loads(f.read())['Header'];orig.append((n,h['TimeStamp'],h['FileID']['Actual']))
 pd.DataFrame(orig,columns=['file','timestamp','actual']).to_csv(R/'CNC_FINAL_original_headers.csv',index=False);times={x[1] for x in orig}; ids={x[2] for x in orig}; rows=[];aud=[]
 with zipfile.ZipFile(R/'w35nf2fw5m-1.zip') as z:
  for n in sorted(x for x in z.namelist() if x.endswith('.json')):
   d=orjson.loads(z.read(n));h=d['Header'];cols={(x['Name'],x['Axis']):j for j,x in enumerate(h['SignalListHFData'])}; ix=[cols[k] for k in [('Cycle','CYCLE'),('Power','SP1')]];a=np.array([[r[j] for j in ix] for obj in d['Payload'] if 'HFData' in obj for r in obj['HFData']],float); b=np.unique([int(obj['HFBlockEvent']['HFProbeCounter']-a[0,0]) for obj in d['Payload'] if 'HFBlockEvent' in obj]);b=b[(b>=0)&(b<len(a))];s=b[:-1];e=b[1:];m=(e-s>=100)&(e-s<=4000);s=s[m];e=e[m];distinct=h['TimeStamp'] not in times and h['FileID']['Actual'] not in ids;ok=bool(distinct and np.all(np.diff(a[:,0])==1) and np.isfinite(a).all() and len(s)>=10);aud.append(dict(group=n,timestamp=h['TimeStamp'],actual=h['FileID']['Actual'],samples=len(a),events=len(s),distinct_header=distinct,continuous=bool(np.all(np.diff(a[:,0])==1)),negative_power=int(sum(a[:,1]<0)),eligible=ok));del d
   if ok: rows+=evaluate(n,np.r_[0,np.cumsum(a[:,1].clip(0))]*.002,s,e,500,'Graz')
   pd.DataFrame(aud).to_csv(R/'CNC_FINAL_Graz_audit.csv',index=False);pd.DataFrame(rows).to_csv(R/'CNC_FINAL_Graz_results.csv',index=False);print(n,len(a),len(s),ok,flush=True)
if __name__=='__main__':
 if sys.argv[1]=='germany':germany()
 else:graz()
