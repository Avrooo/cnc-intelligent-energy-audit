"""Post-reserved diagnostic development; frozen modules unchanged."""
import numpy as np,pandas as pd,time,inspect
from CNC_LIGHT import *
from CNC_RESERVED_proxy import prepare

def local_plan(c,s,e,Q,k,cache=None,stats=None):
    z=endpoint_plan(c,s,e,Q,k,cache,stats)
    if len(z)<2:return z
    y=Q[e]-Q[s];win=np.zeros(len(s),bool);win[np.argsort(-y,kind='stable')[:k]]=True
    theta=(y[win].min()+y[~win].max())/2
    cc=np.union1d(c,z);L,H=bh(cc,s,e,Q);slack=np.where(win,L-theta-.5,theta-.5-H)
    if np.min(slack)<-1e-8:return z
    j=np.searchsorted(cc,z);mass=Q[cc[j+1]]-Q[cc[j-1]]
    for b in z[np.lexsort((z,mass))]:
        j=np.searchsorted(cc,b);a=cc[j-1];d=cc[j+1];ix=np.flatnonzero((s<d)&(e>a))
        if not len(ix):cc=np.delete(cc,j);continue
        ss=s[ix];ee=e[ix];q1=Q[b]-Q[a];q2=Q[d]-Q[b]
        dl=q1*((ss<=a)&(b<=ee))+q2*((ss<=b)&(d<=ee))-(q1+q2)*((ss<=a)&(d<=ee))
        du=(q1+q2)*((ss<d)&(ee>a))-q1*((ss<b)&(ee>a))-q2*((ss<d)&(ee>b))
        loss=np.where(win[ix],dl,du)
        if np.all(slack[ix]>=loss+1e-10):cc=np.delete(cc,j);slack[ix]-=loss
    zz=np.setdiff1d(cc,c);l,h=bh(cc,s,e,Q)
    return zz if l[win].min()-h[~win].max()>=1 else z

src=inspect.getsource(old.solve)
start=src.index('   gains=np.zeros(len(pref));');end=src.index('   # Costs in equivalent bytes',start)
base=src[:start]+"   gains=sum(fast_gain(c,s,e,pp,pref,l,h,k) for pp in (pred,predict(coords[c],obs[c],coords,'uniform')))/2\n"+src[end:]
exec(base.replace('def solve(','def solve_local(').replace('plan_unit(c,s,e,pred,k,cache,stats)','local_plan(c,s,e,pred,k,cache,stats)'),globals())

def twoside(c,s,e,Q,k,margin):
    t=time.perf_counter();l,h=bh(c,s,e,Q);a,_,_,g=top(l,h,k);truth=np.argsort(-(Q[e]-Q[s]),kind='stable')[:k]
    z=np.setdiff1d(np.unique(np.r_[s,e]),c);q=0;rounds=0;trace=[]
    if g<margin:
        out=h<np.partition(l,-k)[-k]-margin
        rivals=(len(h)-np.searchsorted(np.sort(h),l-margin,side='right'))-1
        inside=rivals<k
        batch=np.setdiff1d(np.unique(np.r_[s[~(out|inside)],e[~(out|inside)]]),c)
        if len(batch):c=np.union1d(c,batch);q+=len(batch);rounds+=1;trace.extend(batch.tolist())
        l,h=bh(c,s,e,Q);a,_,_,g=top(l,h,k)
        if g<margin:
            batch=np.setdiff1d(z,c)
            if len(batch):c=np.union1d(c,batch);q+=len(batch);rounds+=1;trace.extend(batch.tolist())
            l,h=bh(c,s,e,Q);a,_,_,g=top(l,h,k)
    return dict(queries=q,rounds=rounds,cert=int(g>=margin),wrong=int(g>=margin and set(a)!=set(truth)),seconds=time.perf_counter()-t,trace=';'.join(map(str,trace)))

def speculative(c0,s,e,Q,k,margin,rtt_ms=1.,mbps=1.):
    """One speculative certificate then screened retrieval. No inherited witness-count guarantee.
    Exact observed checks in original units, prediction only in scaled units."""
    t=time.perf_counter();coords=np.unique(np.r_[c0,s,e]);c=np.searchsorted(coords,c0);s=np.searchsorted(coords,s);e=np.searchsorted(coords,e);raw=Q[coords]
    obs=np.full(len(coords),np.nan);obs[c]=raw[c];l,h=bh(c,s,e,obs);a,_,_,g=top(l,h,k);q=0;r=0;trace=[];planlen=0;firstsuccess=0;firstsent=0
    if g<margin:
        keep=h>=np.partition(l,-k)[-k]-margin;z0=np.setdiff1d(np.unique(np.r_[s[keep],e[keep]]),c)
        fixed=40+rtt_ms*mbps*125
        if 16*len(z0)>fixed:
            pred=predict(coords[c],(obs[c]-obs[c[0]])/margin,coords,'trend');plan=local_plan(c,s,e,pred,k);plan=np.intersect1d(plan,z0);planlen=len(plan)
            L,H=bh(np.union1d(c,plan),s,e,pred)
            if len(plan) and top(L,H,k)[3]>=1 and 16*(len(z0)-len(plan))>fixed:
                c=np.union1d(c,plan);q+=len(plan);r+=1;firstsent=1;trace.extend(coords[plan].tolist());obs[c]=raw[c];l,h=bh(c,s,e,obs);a,_,_,g=top(l,h,k);firstsuccess=int(g>=margin)
        if g<margin:
            keep=h>=np.partition(l,-k)[-k]-margin;z=np.setdiff1d(np.unique(np.r_[s[keep],e[keep]]),c);z=np.intersect1d(z,z0)
            if len(z):c=np.union1d(c,z);q+=len(z);r+=1;trace.extend(coords[z].tolist());obs[c]=raw[c];l,h=bh(c,s,e,obs);a,_,_,g=top(l,h,k)
    truth=np.argsort(-(raw[e]-raw[s]),kind='stable')[:k]
    return dict(queries=q,rounds=r,cert=int(g>=margin),wrong=int(g>=margin and set(a)!=set(truth)),seconds=time.perf_counter()-t,trace=';'.join(map(str,trace)),planlen=planlen,firstsuccess=firstsuccess,firstsent=firstsent)

def job2(arg):
    source,(name,Q,s,e,step),phase=arg;n=len(Q)-1;c=np.unique(np.r_[0,np.arange(phase,n,step),n]);margin=.001*np.max(np.diff(Q[c]));y=np.sort(Q[e]-Q[s])[::-1];rows=[]
    for k in [1,3,5]:
        base=dict(source=source,group=name,phase=phase,k=k,eligible=bool(y[k-1]-y[k]>=margin),events=len(s),duration_ratio=float(np.median(e-s)/step))
        for label,fn in [('local_adaptive',solve_local),('light_adaptive',solve_light),('vector_adaptive',solve_vector)]:
            res=fn(c,s,e,Q,k,margin,'cost',p=3,B=16,rtt_ms=1,mbps=1);rows.append(dict(**base,method=label,**res))
        for label,fn in [('screened_bulk',lambda:bulk(c,s,e,Q,k,margin,True)),('two_sided_bulk',lambda:twoside(c,s,e,Q,k,margin)),('speculative_balanced',lambda:speculative(c,s,e,Q,k,margin)),('speculative_low',lambda:speculative(c,s,e,Q,k,margin,rtt_ms=.1,mbps=.1)),('speculative_remote',lambda:speculative(c,s,e,Q,k,margin,rtt_ms=50,mbps=10))]:
            rows.append(dict(**base,method=label,**fn()))
    return rows
if __name__=='__main__':
    import sys
    source=sys.argv[1]
    if source=='reserved_proxy':cases=prepare()
    elif source=='500Hz':cases=[(source,x,0) for x in data1()]
    else:cases=[(source,x,4) for x in data2()]
    if len(sys.argv)>2:cases=[cases[i] for i in np.unique(np.linspace(0,len(cases)-1,int(sys.argv[2]),dtype=int))]
    rows=[]
    with ProcessPoolExecutor(max_workers=4) as ex:
        for f in as_completed([ex.submit(job2,x) for x in cases]):
            rows+=f.result();pd.DataFrame(rows).to_csv(ROOT/f'CNC_T_{source}.csv',index=False);print(source,len(rows),flush=True)
