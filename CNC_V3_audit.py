import json
from CNC_V3_comparison import *
from itertools import combinations

def parse(v):return set(map(int,str(v).split(';'))) if pd.notna(v) and str(v) else set()
# Replay same case-level actual endpoint sets; compare with matched screened bulk.
x=pd.read_csv(R/'CNC_V3_comparison.csv');keys=['source','group','step','k'];b=x[(x.method=='screened_bulk')&(x.rep==0)].set_index(keys);n=0
for row in x[x.method.isin(['free_threshold','frozen'])].itertuples():
 ref=b.loc[(row.source,row.group,row.step,row.k)];assert parse(row.trace)<=parse(ref.trace);assert len(parse(row.trace))==row.queries<=ref.queries;assert row.rounds<=2;assert row.cert==row.eligible and not row.wrong;n+=1
print('transcript bounds',n)
# Audit deletion minimality on real predicted plans and stress exact error bound with small integer traces.
cases=pickle.load(open(R/'CNC_FINAL_case_cache.pkl','rb'));checks=0;plans=0;h=[]
for src,name,Q,s,e,steps in cases:
 for step in steps:
  c0,gamma=inputs(Q,step);coords,c,s1,e1,raw=compress(c0,s,e,Q);obs=np.full(len(coords),np.nan);obs[c]=raw[c];L,H=bh(c,s1,e1,obs)
  for k in [1,3,5]:
   keep=H>=np.partition(L,-k)[-k]-gamma;z0=np.setdiff1d(np.unique(np.r_[s1[keep],e1[keep]]),c)
   pred=predict(coords[c],(obs[c]-obs[c[0]])/gamma,coords,'trend');z,old,valid=free_prune(c,s1,e1,pred,k,z0)
   if valid:
    cc=np.union1d(c,z);l,u=bh(cc,s1,e1,pred);a,_,_,g=top(l,u,k);w=np.zeros(len(s1),bool);w[a]=True;plans+=1
    for q in z:
     ll,hh=bh(cc[cc!=q],s1,e1,pred);assert ll[w].min()-hh[~w].max()<1;checks+=1
   _,og=truth(Q,s,e,k)
   if og<gamma or len(z0)>10:continue
   # Exact enumeration of ALL endpoint sets when full unobserved endpoint universe <=10.
   allz=np.setdiff1d(np.unique(np.r_[s1,e1]),c)
   if len(allz)>10:continue
   nopt=None
   for m in range(len(allz)+1):
    for qq in combinations(allz,m):
     l,u=bh(np.union1d(c,qq).astype(int),s1,e1,raw)
     if top(l,u,k)[3]>=gamma:nopt=m;break
    if nopt is not None:break
   assert nopt is not None
   h.append(dict(source=src,group=name,step=step,k=k,universe=len(allz),opt=nopt))
pd.DataFrame(h).to_csv(R/'CNC_V3_small_oracle.csv',index=False)
rng=np.random.default_rng(9128);syn=0;qual=0;minimal=0;pairchecks=0
for i in range(600):
 n0=24;c=np.unique(np.r_[0,np.arange(0,n0,6),n0]);q=np.r_[0,np.cumsum(rng.integers(0,30,n0))].astype(float);bnd=np.sort(rng.choice(np.arange(1,n0),8,replace=False));s=bnd[::2];e=bnd[1::2];k=1+i%3;pred=q.copy()
 # independent alternative completions with exactly the same bin masses; integer allocations
 for a,b in zip(c[:-1],c[1:]):
  weights=rng.multinomial(int(q[b]-q[a]),np.ones(b-a)/(b-a));pred[a+1:b+1]=q[a]+np.cumsum(weights)
 gamma=1.;l,u=bh(c,s,e,q);z0=np.setdiff1d(np.unique(np.r_[s,e]),c);z,old,valid=free_prune(c,s,e,pred,k,z0)
 if valid:
  cc=np.union1d(c,z);L,H=bh(cc,s,e,pred);A,_,_,gg=top(L,H,k);w=np.zeros(len(s),bool);w[A]=True
  ll,hh=bh(cc,s,e,q);actual=ll[w].min()-hh[~w].max();eps=np.max(np.abs(q[cc]-pred[cc]));assert actual>=gg-4*eps-1e-9
  if gg>=gamma+4*eps:assert actual>=gamma;qual+=1
  for j in z:
   ll,hh=bh(cc[cc!=j],s,e,pred);assert ll[w].min()-hh[~w].max()<1;minimal+=1
  syn+=1
 # Exact fixed-partition pair coefficient check: compare arbitrary actual/pred pair margin.
 cc=np.union1d(c,z0);L,H=bh(cc,s,e,pred);ll,hh=bh(cc,s,e,q);eps=np.max(np.abs(q[cc]-pred[cc]));assert np.all((ll[:,None]-hh[None,:]) >= L[:,None]-H[None,:]-4*eps-1e-9);pairchecks+=len(s)**2
out={'transcript_bounds':n,'real_valid_plans':plans,'real_single_deletion_checks':checks,'synthetic_cases':600,'synthetic_valid_plans':syn,'synthetic_sufficient_error_cases':qual,'synthetic_deletion_checks':minimal,'synthetic_pair_checks':pairchecks,'small_oracle_cases':len(h)};print(out);(R/'CNC_V3_audit.json').write_text(json.dumps(out,indent=2))
