"""Application-paced loopback TCP; frozen planner code instrumented only at retrieval sites."""
import os
for v in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[v]='1'
import socket,struct,threading,time,inspect,hashlib,json,random
from pathlib import Path
import numpy as np,pandas as pd
import CNC_T01_T04 as t, CNC_V3_batch as b, CNC_LIGHT as light, CNC_COST as cost
from CNC_FINAL_robustness import prepare,inputs,truth,PROFILES
R=Path('/mnt/data');HERE=Path(__file__).parent
manifest=json.loads((HERE/'CNC_MICHIGAN_freeze.json').read_text())['sha256'];assert all(hashlib.sha256((HERE/k).read_bytes()).hexdigest()==v for k,v in manifest.items())
def build(src,glob,name,reps):
 for a,z in reps:
  assert a in src,a
  src=src.replace(a,z)
 exec(src,glob);return glob[name]
spec=build(inspect.getsource(t.speculative),dict(vars(t)),'speculative', [('mbps=1.):','mbps=1.,fetch=None):'),('raw=Q[coords]','raw=np.full(len(coords),np.nan);raw[c]=Q[c0]'),('obs[c]=raw[c];l,h=bh(c,s,e,obs);a,_,_,g=top(l,h,k);firstsuccess','raw[plan]=fetch(coords[plan]);obs[c]=raw[c];l,h=bh(c,s,e,obs);a,_,_,g=top(l,h,k);firstsuccess'),('obs[c]=raw[c];l,h=bh(c,s,e,obs);a,_,_,g=top(l,h,k)\n    truth','raw[z]=fetch(coords[z]);obs[c]=raw[c];l,h=bh(c,s,e,obs);a,_,_,g=top(l,h,k)\n    truth'),("truth=np.argsort(-(raw[e]-raw[s]),kind='stable')[:k]","truth=a"),('planlen=planlen,','selected=a.tolist(),planlen=planlen,')])
batch=build(inspect.getsource(b.batched),dict(vars(b)),'batched', [("rule='row'):","rule='row',fetch=None):"),('coords,c,s,e,raw=compress(c0,s,e,Q);','coords=np.unique(np.r_[c0,s,e]);c=np.searchsorted(coords,c0);s=np.searchsorted(coords,s);e=np.searchsorted(coords,e);raw=np.full(len(coords),np.nan);raw[c]=Q[c0];'),('obs[c]=raw[c];l,h=bh(c,s,e,obs);a,_,_,g=top(l,h,k);success','raw[plan]=fetch(coords[plan]);obs[c]=raw[c];l,h=bh(c,s,e,obs);a,_,_,g=top(l,h,k);success'),('obs[c]=raw[c];l,h=bh(c,s,e,obs);a,_,_,g=top(l,h,k)\n target','raw[z]=fetch(coords[z]);obs[c]=raw[c];l,h=bh(c,s,e,obs);a,_,_,g=top(l,h,k)\n target'),("target=set(np.argsort(-(raw[e]-raw[s]),kind='stable')[:k])","target=set(a)"),('planlen=pl)','planlen=pl,selected=a.tolist())')])
vec=build(light.base.replace('def solve(','def solve_vector('),dict(vars(light)),'solve_vector',[('mbps=1.):','mbps=1.,fetch=None):'),('real=(Q[coords]-Q[c0[0]])/margin','real=np.full(len(coords),np.nan);origin=Q[c0[0]];real[c]=(Q[c0]-origin)/margin'),('trace.extend(int(coords[u]) for u in selected);','real[selected]=(fetch(coords[selected])-origin)/margin;trace.extend(int(coords[u]) for u in selected);'),("truth=np.argsort(-(real[e]-real[s]),kind='stable')[:k]","truth=a"),("batch_sizes=';'.join(map(str,sizes)))","batch_sizes=';'.join(map(str,sizes)),selected=a.tolist())")])
bulk=build(inspect.getsource(cost.bulk),dict(vars(cost)),'bulk',[('screen=True):','screen=True,fetch=None):'),('l,h=bh(np.union1d(c,z),s,e,Q);','Q[z]=fetch(z) if len(z) else [];l,h=bh(np.union1d(c,z),s,e,Q);'),("truth=np.argsort(-(Q[e]-Q[s]),kind='stable')[:k]","truth=a"),("trace=';'.join(map(str,z)))","trace=';'.join(map(str,z)),selected=a.tolist())")])
HEADER=struct.Struct('!II12x')
def rx(sock,n):
 buf=bytearray()
 while len(buf)<n:
  q=sock.recv(n-len(buf))
  if not q:raise EOFError
  buf.extend(q)
 return bytes(buf)
def send(sock,p,rt,bw):
 time.sleep(rt/2000+len(p)*8/(bw*1e6));sock.sendall(p)
class Historian:
 def __init__(self,Q,rt,bw,allowed):
  self.q=Q;self.rt=rt;self.bw=bw;self.allowed=set(map(int,allowed));self.requests=[];self.nbytes=0;self.net=0.;self.errors=[]
  self.listener=socket.socket();self.listener.bind(('127.0.0.1',0));self.listener.listen(1);self.client=socket.create_connection(self.listener.getsockname());self.client.setsockopt(socket.IPPROTO_TCP,socket.TCP_NODELAY,1);self.client.settimeout(10);self.server,_=self.listener.accept();self.server.setsockopt(socket.IPPROTO_TCP,socket.TCP_NODELAY,1);self.thread=threading.Thread(target=self.serve,daemon=True);self.thread.start()
 def serve(self):
  try:
   while True:
    n,tag=HEADER.unpack(rx(self.server,20));idx=np.frombuffer(rx(self.server,n*8),dtype='>i8');assert all(int(i) in self.allowed for i in idx);send(self.server,HEADER.pack(n,tag)+np.asarray(self.q[idx],dtype='>f8').tobytes(),self.rt,self.bw)
  except EOFError:pass
  except Exception as exc:self.errors.append(repr(exc))
 def fetch(self,idx):
  idx=np.asarray(idx,dtype=np.int64);assert len(idx)>0 and not set(idx).intersection(i for batch in self.requests for i in batch);tag=len(self.requests)+1;req=HEADER.pack(len(idx),tag)+np.asarray(idx,dtype='>i8').tobytes();start=time.perf_counter_ns();send(self.client,req,self.rt,self.bw);n,tg=HEADER.unpack(rx(self.client,20));assert n==len(idx) and tag==tg;data=rx(self.client,n*8);self.net+=(time.perf_counter_ns()-start)/1e6;self.nbytes+=len(req)+20+len(data);self.requests.append(idx.tolist());return np.frombuffer(data,dtype='>f8').astype(float)
 def close(self):
  self.client.close();self.thread.join(2);self.server.close();self.listener.close();assert not self.errors,self.errors

def run():
 print('verified frozen hashes',len(manifest),flush=True);prep_src=inspect.getsource(prepare); prep_src=prep_src[:prep_src.index(" a=pd.read_csv(R/'CNC_FINAL_Graz_audit.csv')")]+" return out\n"; scope=dict(prepare.__globals__);exec(prep_src,scope);cases=scope['prepare']();selected=[]
 for src in ['CMX600V']:
  group=[v for v in cases if v[0]==src]
  for j,i in enumerate([0,len(group)//2,len(group)-1]):
   _,name,Q,s,e,steps=group[i]
   for step in steps:selected.append((src,name,Q,s,e,step,[1,3,5][j]))
 print('cases',len(selected),flush=True);rows=pd.read_csv(R/'CNC_NETWORK_trials.csv').to_dict('records');rng=random.Random(20261208)
 for src,name,Q,s,e,step,k in selected:
  c,g=inputs(Q,step);target,gap=truth(Q,s,e,k);eligible=gap>=g;initial=np.full(len(Q),np.nan);initial[c]=Q[c];allowed=np.unique(np.r_[s,e]);tasks=[(p,rt,bw,m,rep) for p,(rt,bw) in PROFILES.items() for m in ['proposed','bulk','CAS-row','CAS-pair','vector'] for rep in range(3)];rng.shuffle(tasks)
  for profile,rt,bw,m,rep in tasks:
   H=Historian(Q,rt,bw,allowed)
   try:
    start=time.perf_counter_ns()
    if m=='proposed':res=spec(c,s,e,initial.copy(),k,g,rt,bw,H.fetch)
    elif m=='bulk':res=bulk(c,s,e,initial.copy(),k,g,True,H.fetch)
    elif m.startswith('CAS'):res=batch(c,s,e,initial.copy(),k,g,rt,bw,m.split('-')[1],H.fetch)
    else:res=vec(c,s,e,initial.copy(),k,g,'cost',p=3,B=16,rtt_ms=rt,mbps=bw,fetch=H.fetch)
    wall=(time.perf_counter_ns()-start)/1e6
   finally:H.close()
   flat=[i for z in H.requests for i in z];assert len(flat)==res['queries'] and len(H.requests)==res['rounds'];assert ';'.join(map(str,flat))==res['trace'];assert H.nbytes==16*len(flat)+40*len(H.requests)
   A=np.union1d(c,flat).astype(int);L,U=t.bh(A,s,e,Q);sel,_,_,actualgap=t.top(L,U,k);assert bool(res['cert'])==(actualgap>=g);assert bool(res['cert'])==eligible;assert not res['cert'] or set(res['selected'])==target==set(sel)
   if rep==0:
    if m=='proposed':ref=t.speculative(c,s,e,Q,k,g,rt,bw)
    elif m=='bulk':ref=cost.bulk(c,s,e,Q,k,g,True)
    elif m.startswith('CAS'):ref=b.batched(c,s,e,Q,k,g,rt,bw,m.split('-')[1])
    else:ref=light.solve_vector(c,s,e,Q,k,g,'cost',p=3,B=16,rtt_ms=rt,mbps=bw)
    assert ref['trace']==res['trace'] and ref['cert']==res['cert'],(src,name,step,k,m,profile,ref['trace'],res['trace'])
   rows.append(dict(source=src,group=name,step=step,k=k,eligible=eligible,profile=profile,method=m,rep=rep,queries=len(flat),rounds=len(H.requests),app_bytes=H.nbytes,wall_ms=wall,network_ms=H.net,local_ms=wall-H.net,cert=res['cert'],wrong=0,trace=res['trace'],batches=json.dumps(H.requests)))
  pd.DataFrame(rows).to_csv(R/'CNC_NETWORK_trials.csv',index=False);print(src,name,step,k,len(rows),flush=True)
if __name__=='__main__':run()
