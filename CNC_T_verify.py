from CNC_T01_T04 import *

def verify():
 rng=np.random.default_rng(7612);rows=[]
 for i in range(1000):
  n=35;Q=np.r_[0,np.cumsum(rng.integers(0,40,n))].astype(float);b=np.sort(rng.choice(np.arange(1,n),rng.integers(7,18),False));b=np.r_[0,b,n];s=b[:-1];e=b[1:];m=rng.random(len(s))>.15;s=s[m];e=e[m];k=min(int(rng.integers(1,6)),len(s)-1);c=np.unique(np.r_[0,np.arange(i%7,n,7),n]);g=float(rng.choice([.01,1,5,10]));y=np.sort(Q[e]-Q[s])[::-1];eligible=y[k-1]-y[k]>=g
  base=bulk(c,s,e,Q,k,g,True);bs=set(map(int,base['trace'].split(';'))) if base['trace'] else set()
  for prof,r,bw in [('low',.1,.1),('balanced',1.,1.),('remote',50.,10.)]:
   res=speculative(c,s,e,Q,k,g,rtt_ms=r,mbps=bw);qs=list(map(int,res['trace'].split(';'))) if res['trace'] else [];C=lambda d:r*d['rounds']+8*(16*d['queries']+40*d['rounds'])/(1000*bw);extra=r+8*40/(1000*bw)
   bad=int(bool(res['cert'])!=eligible or res['wrong'] or not set(qs)<=bs or len(set(qs))!=len(qs) or res['rounds']>2 or C(res)>C(base)+extra+1e-8)
   rows.append(dict(case=i,profile=prof,eligible=eligible,cert=res['cert'],queries=res['queries'],bulk_queries=base['queries'],rounds=res['rounds'],cost_ms=C(res),bulk_cost_ms=C(base),violation=bad))
 d=pd.DataFrame(rows);d.to_csv(ROOT/'CNC_T_synthetic.csv',index=False);print(d.agg({'eligible':'sum','cert':'sum','violation':'sum','rounds':'max'}))
if __name__=='__main__':verify()
