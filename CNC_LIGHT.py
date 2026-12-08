"""Lightweight prospective certificate planner. Exact observed certificate and witness budget unchanged."""
import numpy as np
from CNC_COST import *
from CNC_COST_frozen import network_ms
from pathlib import Path
import inspect

def endpoint_plan(c,s,e,Q,k,cache=None,stats=None):
    y=Q[e]-Q[s]; win=np.argsort(-y,kind='stable')[:k]; w=np.zeros(len(s),bool);w[win]=True
    l,h=bh(c,s,e,Q)
    if top(l,h,k)[3]>=1:return np.array([],int)
    a=y[w].min();b=y[~w].max()
    if a-b<1:return np.array([],int)
    theta=(a+b)/2
    needed=np.where(w,l<theta+.5,h>theta-.5)
    z=np.setdiff1d(np.unique(np.r_[s[needed],e[needed]]),c)
    L,H=bh(np.union1d(c,z),s,e,Q)
    return z if top(L,H,k)[3]>=1 else np.array([],int)

def prefix_losses(c,s,e,Q,queries,w,tau):
    """Evaluate all prefixes at once. Nondecreasing prefixes tighten event bounds.
    For each event the left/right containing bins determine both tight bounds."""
    if not len(queries):return np.empty(0)
    queries=np.asarray(queries);B=len(queries);N=len(s)
    # For each event, original containing bins for both endpoints.
    j=np.searchsorted(c,s,side='right')-1;k=np.searchsorted(c,e,side='left')-1
    ls=c[j];rs=c[j+1];le=c[k];re=c[k+1]
    # For query at start, it belongs to the left edge of start-containing bin;
    # query at end belongs to right edge of end-containing bin.
    def edges(t,left,right,kind):
        v=queries[:,None];tt=t[None,:]
        leftok=v<=tt if kind=='start' else v<tt
        rightok=v>tt if kind=='start' else v>=tt
        L=np.maximum.accumulate(np.where(leftok,v,left[None,:]),axis=0)
        R=np.minimum.accumulate(np.where(rightok,v,right[None,:]),axis=0)
        return np.maximum(L,left[None,:]),np.minimum(R,right[None,:])
    A,Bb=edges(s,ls,rs,'start');C,D=edges(e,le,re,'end')
    qa=Q[Bb]-Q[A];qb=Q[D]-Q[C]
    lowa=np.where((s[None,:]==A)&(np.minimum(e[None,:],Bb)==Bb),qa,0.)
    lowb=np.where((np.maximum(s[None,:],C)==C)&(e[None,:]==D),qb,0.)
    same=A==C;middle=Q[C]-Q[Bb]
    L=np.where(same,lowa,lowa+lowb+middle);H=np.where(same,qa,qa+qb+middle)
    return np.maximum(np.where(w[None,:],tau+.5-L,H-tau+.5),0.).sum(axis=1)

def fast_gain(c,s,e,pp,pref,l,h,k):
    pe=pp[e]-pp[s];win=np.argsort(-pe,kind='stable')[:k];w=np.zeros(len(s),bool);w[win]=True
    tau=(pe[win].min()+pe[~w].max())/2
    violations=np.maximum(np.where(w,tau+.5-l,h-tau+.5),0.)
    active=violations>0;base=violations.sum()
    if base<=1e-12:return np.zeros(len(pref))
    return np.maximum(0.,1-prefix_losses(c,s[active],e[active],pp,pref,w[active],tau)/base)

# Reuse original code with one controlled replacement to exact vectorized batch score;
# lightweight variant additionally uses endpoint plan instead of MILP. Keep witness logic intact.
import CNC_COST as old
src=inspect.getsource(old.solve)
start=src.index('   gains=np.zeros(len(pref));');end=src.index('   # Costs in equivalent bytes',start)
new='   gains=sum(fast_gain(c,s,e,pp,pref,l,h,k) for pp in (pred,predict(coords[c],obs[c],coords,\'uniform\')))/2\n'
base=src[:start]+new+src[end:]
# No need to loop individual candidate queries using bh repeatedly: keep existing code for fair isolated ablation.
exec(base.replace('def solve(', 'def solve_vector('),globals())
exec(base.replace('def solve(', 'def solve_light(').replace('plan_unit(c,s,e,pred,k,cache,stats)','endpoint_plan(c,s,e,pred,k,cache,stats)'),globals())

def verify():
    rng=np.random.default_rng(20261208);err=0.;n=0
    for _ in range(1000):
        F=np.r_[0,np.cumsum(rng.random(30))];c=np.unique(np.r_[0,30,rng.choice(np.arange(1,30),5,False)]);edges=np.unique(np.r_[0,30,rng.choice(np.arange(1,30),12,False)]);s=edges[:-1];e=edges[1:];z=np.setdiff1d(np.unique(np.r_[s,e]),c);rng.shuffle(z);w=rng.random(len(s))>.5;tau=rng.uniform(0,5)
        if not len(z):continue
        f=prefix_losses(c,s,e,F,z,w,tau);g=[]
        for i in range(len(z)):
            L,H=bh(np.union1d(c,z[:i+1]),s,e,F);g.append(np.maximum(np.where(w,tau+.5-L,H-tau+.5),0).sum())
        err=max(err,np.max(np.abs(f-g)));n+=len(z)
    assert err<1e-9,(err,n)
    print('prefix checks',n,'max discrepancy',err)

if __name__=='__main__':verify()
