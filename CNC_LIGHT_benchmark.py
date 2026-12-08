from CNC_LIGHT import *
import os,sys,json,hashlib

def job(args):
    source,(name,Q,s,e,step),phase=args
    n=len(Q)-1;c=np.unique(np.r_[0,np.arange(phase,n,step),n]);margin=.001*np.max(np.diff(Q[c]));yy=np.sort(Q[e]-Q[s])[::-1];rows=[]
    for k in [1,3,5]:
        base=dict(source=source,group=name,phase=phase,k=k,eligible=bool(yy[k-1]-yy[k]>=margin),events=len(s))
        # Identical profile, fresh run for each comparator; no timing replay.
        methods=[('original_adaptive',old.solve,'cost',16),('vector_adaptive',solve_vector,'cost',16),('light_adaptive',solve_light,'cost',16),('fixed8',old.solve,'bank',8),('fixed16',old.solve,'bank',16)]
        for label,fn,m,B in methods:
            a=fn(c,s,e,Q,k,margin,m,p=3,B=B,rtt_ms=1,mbps=1);rows.append(dict(**base,method=label,**a))
        for sc in [True,False]:rows.append(dict(**base,method='screened_bulk' if sc else 'all_bulk',**bulk(c,s,e,Q,k,margin,sc)))
    return rows
if __name__=='__main__':
    source=sys.argv[1];path=ROOT/f'CNC_LIGHT_{source}.csv';ds=list(data1() if source=='500Hz' else data2());phase=0 if source=='500Hz' else 4
    if source!='500Hz' and len(sys.argv)>2:ds=[ds[i] for i in np.unique(np.linspace(0,len(ds)-1,int(sys.argv[2]),dtype=int))]
    rows=[]
    with ProcessPoolExecutor(max_workers=4) as ex:
        for f in as_completed([ex.submit(job,(source,d,phase)) for d in ds]):
            rows+=f.result();pd.DataFrame(rows).to_csv(path,index=False);print(source,len(rows),flush=True)
