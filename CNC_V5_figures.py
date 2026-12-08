from pathlib import Path
import numpy as np,pandas as pd,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle,FancyBboxPatch,Polygon
from matplotlib.lines import Line2D
from matplotlib.colors import TwoSlopeNorm,ListedColormap
import shutil, os
R=Path(os.environ.get('CNC_ROOT',Path(__file__).parent)); F=R/'V5_figures'; D=R/'V5_figure_data'; F.mkdir(exist_ok=True);D.mkdir(exist_ok=True)
navy='#284E70'; orange='#C27832'; teal='#378574'; gray='#919DA8'; red='#B34D4D'; dark='#26333D'; pale='#EFF4F7'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.labelsize':8,'axes.titlesize':9,'axes.titleweight':'bold','legend.fontsize':7,'xtick.labelsize':7,'ytick.labelsize':7,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.75,'lines.linewidth':1.25,'svg.fonttype':'none','pdf.fonttype':42,'savefig.facecolor':'white'})
def save(f,n,line=False):
 f.savefig(F/f'Fig{n:02}.png',dpi=350,bbox_inches='tight',pad_inches=.08)
 f.savefig(F/f'Fig{n:02}.svg',bbox_inches='tight',pad_inches=.08)
 f.savefig(F/f'Fig{n:02}.pdf',bbox_inches='tight',pad_inches=.08)
 f.savefig(F/f'Fig{n:02}.tiff',dpi=1200 if line else 600,bbox_inches='tight',pad_inches=.08,pil_kwargs={'compression':'tiff_lzw'})
 plt.close(f);print('Figure',n,flush=True)
def title(ax,t): ax.set_title(t,loc='left',pad=6)
def box(ax,x,y,w,h,head,body='',color=navy,fc='white',fs=7.2):
 ax.add_patch(Rectangle((x,y),w,h,facecolor=fc,edgecolor=color,lw=1))
 ax.text(x+w/2,y+h*(.70 if body else .5),head,ha='center',va='center',color=color,fontsize=fs,fontweight='bold')
 if body:ax.text(x+w/2,y+h*.30,body,ha='center',va='center',fontsize=fs-.6,linespacing=1.2,color=dark)
def arrow(ax,x,y,u,v,color=navy,ls='-',rad=0):ax.annotate('',(u,v),(x,y),arrowprops=dict(arrowstyle='-|>',lw=1.0,color=color,linestyle=ls,connectionstyle=f'arc3,rad={rad}',shrinkA=0,shrinkB=0))
def canvas(w=7,h=4):
 f,a=plt.subplots(figsize=(w,h));a.set_xlim(0,14);a.set_ylim(0,8);a.axis('off');return f,a
# 1. architecture original conceptual line-art
f,a=canvas(7,4.45)
for x,w,label,col in [(0,3.45,'PHYSICAL\nMANUFACTURING',gray),(3.6,3.65,'INFORMATION\nINFRASTRUCTURE',gray),(7.4,6.6,'REMOTE INTELLIGENCE',navy)]:
 a.add_patch(Rectangle((x,.25),w,7.35,fc='#F8FAFB',ec=col,lw=.65));a.text(x+w/2,7.12,label,ha='center',va='center',fontsize=7.1,fontweight='bold',color=dark)
# simplified machine cross section, no photographic claim
for xy,w,h in [((.63,4.85),2.1,1.65),((.93,5.1),1.5,1.15)]:a.add_patch(Rectangle(xy,w,h,fc='white',ec=dark,lw=1))
a.add_patch(Rectangle((1.5,5.85),.34,.38,fc=gray,ec=dark));a.plot([1.67,1.67],[5.85,5.43],color=dark);a.add_patch(Rectangle((1.26,5.22),.85,.16,fc=orange,ec=dark));a.plot([1.05,2.30],[5.18,5.18],color=dark);a.text(1.7,4.55,'CNC machine (concept)',ha='center',fontsize=8)
box(a,.35,2.9,2.75,1.2,'Power / controller','Native sampled\nhistory',gray);box(a,.35,.75,2.75,1.35,'NC / MES','Known event\nboundaries',gray)
arrow(a,1.7,4.48,1.7,4.1,gray);box(a,3.9,5.1,3.05,1.35,'Historian','Stored cumulative\nvalues',navy);box(a,3.9,3.1,3.05,1.35,'Periodic reports','Initial values\nand times',navy);box(a,3.9,.75,3.05,1.35,'Restricted interface','Exact timestamp\nqueries',navy)
arrow(a,3.1,3.5,3.9,5.75,gray);arrow(a,5.4,5.1,5.4,4.45);arrow(a,3.1,1.42,3.9,1.42,gray)
box(a,7.75,5.4,2.75,1.2,'Physics reasoning','Bounds and\nscreening',navy);box(a,10.85,5.4,2.75,1.2,'Prospective profile','Conserved bin\ntotals',orange);box(a,10.85,3.5,2.75,1.2,'Boundary selection','Pruning and\ncost gate',orange);box(a,7.75,3.5,2.75,1.2,'Actual verification','Actual values\nonly',teal);box(a,7.75,.75,5.85,1.45,'Energy-audit priorities','Certified top-K or explicit abstention',teal)
arrow(a,6.95,3.8,7.75,6);arrow(a,10.5,6,10.85,6,orange);arrow(a,12.22,5.4,12.22,4.7,orange);arrow(a,10.85,4.1,10.5,4.1,teal);arrow(a,9.1,3.5,9.1,2.2,teal);arrow(a,6.95,1.42,7.75,3.8,teal);arrow(a,7.75,4.4,6.95,1.8,navy,'--',.20);a.text(7.18,2.65,'query /\nreply',ha='center',fontsize=6.8);arrow(a,10.5,3.6,11.2,3.5,navy,'--',-.45);a.text(11.8,2.85,'fallback if unresolved',ha='center',fontsize=7,color=navy)
save(f,1)
# 2: exact toy physical geometry, all values explicitly illustrative
inc=np.array([3,3,1,1,1,1]);C=np.r_[0,inc.cumsum()];events=[(0,2),(2,4),(4,6)];A=np.array([0,3,6]);Aq=np.array([0,2,3,6]);pd.DataFrame({'cell':np.arange(6),'increment':inc}).to_csv(D/'illustrative_bins.csv',index=False)
def bounds(A,C,events):
 out=[]
 for s,e in events:
  b=[(C[v]-C[u],u,v) for u,v in zip(A[:-1],A[1:])];out.append((sum(m for m,u,v in b if u>=s and v<=e),sum(m for m,u,v in b if u<e and v>s)))
 return np.array(out)
def intervals(ax,bs,lab,co=navy,offset=0):
 for i,(l,u) in enumerate(bs):ax.plot([l,u],[i+offset]*2,'|-',color=co,ms=6,lw=1.6,label=lab if i==0 else None)
 ax.set_yticks(range(len(bs)),[f'$E_{i+1}$' for i in range(len(bs))]);ax.invert_yaxis() if not ax.yaxis_inverted() else None
f,axs=plt.subplots(2,2,figsize=(7,4.45),layout='constrained');a,b,c,d=axs.flat
for ax in [a,b]:
 for i,(s,e) in enumerate(events):ax.axvspan(s,e,color=[navy,orange,teal][i],alpha=.09);ax.text((s+e)/2,.95,f'$I_{i+1}$',transform=ax.get_xaxis_transform(),ha='center',va='top')
a.stairs(inc,np.arange(7),color=navy);a.set(xlabel='Sample boundary',ylabel='Energy increment (arb. unit)',ylim=(0,4));title(a,'(a) Disjoint manufacturing events')
b.plot(range(7),C,'--',color=gray,label='Hidden reference');b.scatter(A,C[A],color=navy,zorder=5,label='Initial observations');b.scatter([2],[C[2]],marker='D',color=teal,label='Additional observation');b.set(xlabel='Sample boundary',ylabel='Cumulative energy');b.legend(loc='upper left',frameon=False);title(b,'(b) Cumulative observations')
c.bar([1.5,4.5],[7,3],width=2.75,color=navy,alpha=.18,edgecolor=navy);c.text(1.5,3.5,'Mass 7\nunknown allocation',ha='center');c.text(4.5,1.5,'Mass 3',ha='center');c.axvline(2,ls='--',color=teal);c.text(2.05,6,'query',color=teal);c.set(xlabel='Sample boundary',ylabel='Conserved bin mass',xlim=(0,6));title(c,'(c) Allocation simplex in each bin')
intervals(d,bounds(A,C,events),'Before',gray,-.09);intervals(d,bounds(Aq,C,events),'After query at 2',teal,.09);d.set(xlabel='Admissible event energy',xlim=(-.3,10.5));d.legend(frameon=False);title(d,'(d) Coupled refinement of bounds');save(f,2)
# 3: exact Eq 5, unequal rates and nonzero clipped slope
xobs=np.array([0.,3.,6.,9.,12.]);yobs=np.array([0.,3.,12.,27.,33.]);dt=np.diff(xobs);rate=np.diff(yobs)/dt;mid=(xobs[:-1]+xobs[1:])/2;slope=np.zeros(len(rate));slope[1:-1]=(rate[2:]-rate[:-2])/(mid[2:]-mid[:-2]);slope=np.clip(slope,-2*rate/dt,2*rate/dt)
x=np.linspace(0,12,481);j=np.clip(np.searchsorted(xobs,x,side='right')-1,0,len(dt)-1);z=x-xobs[j];pred=yobs[j]+rate[j]*z+.5*slope[j]*z*(z-dt[j]);dr=rate[j]+slope[j]*(z-dt[j]/2);assert dr.min()>=-1e-9
pd.DataFrame(dict(t=x,prospective=pred,rate=dr)).to_csv(D/'illustrative_prediction.csv',index=False)
f,axs=plt.subplots(2,2,figsize=(7,4.4),layout='constrained');a,b,c,d=axs.flat
a.plot(xobs,yobs,':',color=gray);a.scatter(xobs,yobs,c=navy);a.set(xlabel='Time (arb. unit)',ylabel='Cumulative energy');title(a,'(a) Initial observed partition')
for p,col,lab in [(1,gray,'Uniform'),(2,teal,'Late allocation'),(0.5,orange,'Early allocation')]:
 yy=np.array([yobs[z]+(yobs[z+1]-yobs[z])*((t-xobs[z])/dt[z])**p for t,z in zip(x,j)]);b.plot(x,yy,color=col,ls='--',label=lab)
b.scatter(xobs,yobs,c=navy,s=14,zorder=5);b.legend(frameon=False,loc='upper left');b.set(xlabel='Time',ylabel='Admissible cumulative energy');title(b,'(b) Multiple feasible completions')
c.step(xobs,np.r_[rate,rate[-1]],where='post',color=gray,ls=':',label='Bin mean');c.plot(x,dr,c=orange,label='Clipped linear rate');c.axhline(0,color=dark,lw=.5);c.legend(frameon=False);c.set(xlabel='Time',ylabel='Nonnegative rate');title(c,'(c) Eq. (5): within-bin rate')
d.plot(x,pred,c=orange,label='Prospective completion');d.scatter(xobs,yobs,c=navy,label='Observed');v=np.array([2,5,7,11]);d.scatter(v,np.interp(v,x,pred),marker='x',c=orange,label='Prospective endpoints');d.axvspan(2,5,color=orange,alpha=.08);d.axvspan(7,11,color=teal,alpha=.08);d.text(3.5,17.5,r'$\widehat E_1$',ha='center',color=orange);d.text(9,13,r'$\widehat E_2$',ha='center',color=teal);d.set(xlabel='Time',ylabel='Cumulative energy');d.legend(frameon=False,loc='upper left');title(d,'(d) Hypothetical boundary values');save(f,3)
# 4: rigorously computed conceptual pruning counterexample
X=np.array([4,4,0,0,1,1,1,1,.5,.5]);Q=np.r_[0,X.cumsum()];I=[(0,2),(4,6),(8,10)];O=np.array([0,1,4,5,8,9,10]);P=np.array([2,6]);B0=bounds(O,Q,I);B1=bounds(np.union1d(O,P),Q,I);B2=bounds(np.union1d(O,[6]),Q,I);theta=5;gamma=1;assert B1[0,0]-B1[1:,1].max()>=gamma and B2[0,0]-B2[1:,1].max()>=gamma and B2[0,0]<theta+gamma/2
pd.DataFrame({'event':np.arange(1,4),'initial_L':B0[:,0],'initial_U':B0[:,1],'plan_L':B1[:,0],'plan_U':B1[:,1],'pruned_L':B2[:,0],'pruned_U':B2[:,1]}).to_csv(D/'illustrative_pruning.csv',index=False)
f,axs=plt.subplots(3,2,figsize=(7,5.9),layout='constrained');a,b,c,d,e,g=axs.flat
for ax,bs,name in [(a,B0,'(a) Unresolved initial ranking'),(b,B1,'(b) Predicted top-1 and full plan'),(c,B1,'(c) Fixed threshold: feasible'),(e,B2,'(e) Moving threshold: feasible'),(g,B2,'(f) Actual verification: example')]:
 intervals(ax,bs,'Admissible energy',teal if ax==g else orange if ax!=a else gray);ax.set_xlim(-.3,9);ax.set_xlabel('Event energy (arb. unit)');title(ax,name)
b.scatter([8,2,1],range(3),marker='x',color=orange,zorder=5);c.axvline(theta,color=navy,ls='--',label=r'$\theta=5$');c.legend(frameon=False,loc='lower right');e.axvline(theta,color=navy,ls='--');e.axvspan(2.5,3.5,color=teal,alpha=.25);e.text(3,1.5,r'$\Theta$',ha='center',color=teal);g.axvline(3,color=teal,ls='--');g.text(5.9,1.1,'gap = 2 ≥ 1',color=teal)
d.set_xlim(0,5);d.set_ylim(0,3);d.axis('off');title(d,'(d) Delete predicted boundary 2');
for y,positions in [(2.1,[1,2,4]),(.9,[1,4])]:
 d.plot([1,4],[y,y],c=navy);d.scatter(positions,[y]*len(positions),c=orange if y>1 else navy,zorder=3);d.text(.05,y,'Before' if y>1 else 'After',va='center');
d.text(1.5,2.35,'mass 4',ha='center');d.text(3,2.35,'mass 0',ha='center');d.text(2.5,1.15,'merged mass 4',ha='center');d.annotate('',(2.5,1.35),(2.5,1.95),arrowprops={'arrowstyle':'->'});d.text(2.5,.25,'Conservation: $\Delta L_1=4$, $\Delta U_j=0$',ha='center');save(f,4)
# 5 nominal path diagram
f,a=canvas(7,4.7);box(a,4.6,6.9,4.8,.8,'Initial reports and events');box(a,4.6,5.65,4.8,.8,'Actual certificate check','',teal);arrow(a,7,6.9,7,6.45,teal);box(a,.15,5.65,3.75,.8,'No retrieval','Already certified',teal);arrow(a,4.6,6.05,3.9,6.05,teal);a.text(4.22,6.18,'yes',fontsize=7);box(a,4.6,4.35,4.8,.8,'Screened endpoints $B_0$','',navy);arrow(a,7,5.65,7,5.15);a.text(7.15,5.34,'no',fontsize=7);box(a,4.6,3.05,4.8,.8,'Prediction, pruning, cost gate','',orange);arrow(a,7,4.35,7,3.85);box(a,.15,1.9,4.05,.8,'Round 1: retrieve $B_0$','',navy);box(a,5,1.9,4,.8,'Round 1: retrieve $P$','',orange);arrow(a,4.6,3.45,2.18,2.7);arrow(a,7,3.05,7,2.7,orange);a.text(2.05,3.12,'bypass / reject',fontsize=7);a.text(7.2,2.86,'gate passes',fontsize=7)
box(a,9.8,1.9,4,.8,'Round 2: screened fallback','',navy,fs=7.5);box(a,5,.72,4,.8,'Actual certificate check','',teal);arrow(a,7,1.9,7,1.52,teal);arrow(a,2.18,1.9,2.18,1.1,navy);arrow(a,2.18,1.1,5,1.1,navy);arrow(a,9,1.1,11.8,1.9,navy);a.text(10.1,1.35,'failed speculation',fontsize=7);arrow(a,11.8,1.9,11.8,.45,navy,rad=.16);arrow(a,11.8,.45,9,.45,navy);a.text(11.9,.95,'verify',fontsize=7);a.text(7,.2,'Certified set or abstention; transcript retained',ha='center',fontweight='bold',color=teal,fontsize=8);arrow(a,7,.72,7,.42,teal);a.text(7,7.85,'Nominal method: at most two requests (Theorem 2)',ha='center',fontsize=9,fontweight='bold');save(f,5)
# 6 measured power and matched evaluation
pw=pd.read_csv(R/'ts_load_profile_CMX600V.txt',sep='\t',decimal=',');pw.columns=['time','power'];pw.time=pd.to_datetime(pw.time,format='%d.%m.%Y %H:%M:%S');ev=pd.read_csv(R/'CNC_FINAL_CMX_events.csv');ev=ev[(ev['Order ID as per the production schedule']=='A10')&ev.valid].sort_values('s').iloc[:6];start=pd.to_datetime(ev.s.iloc[0],unit='s');end=pd.to_datetime(ev.e.iloc[-1],unit='s');w=pw[(pw.time>=start)&(pw.time<=end)].copy();t=(w.time-start).dt.total_seconds().to_numpy();assert np.all(np.diff(t)==1);p=w.power.to_numpy();cu=np.r_[0,np.cumsum(np.maximum(p[:-1],0)/3600)];rep=np.unique(np.r_[np.arange(0,t[-1]+1,60,dtype=int),int(t[-1])]);pd.DataFrame(dict(seconds=t,power_W=p,positive_Wh=cu,report=np.isin(t,rep))).to_csv(D/'CMX_A10_example.csv',index=False);ev.to_csv(D/'CMX_A10_events.csv',index=False)
f=plt.figure(figsize=(7,5.9),layout='constrained');gs=f.add_gridspec(3,2,height_ratios=[1.1,1.3,1.3]);a=f.add_subplot(gs[0,0]);b=f.add_subplot(gs[0,1]);c=f.add_subplot(gs[1,:]);d=f.add_subplot(gs[2,:],sharex=c)
for ax in [a,b]:ax.axis('off');ax.set_xlim(0,10);ax.set_ylim(0,4)
box(a,0,0,4.85,3.7,'Development','Original 500 Hz + five-axis\nPurdue VM20i / VMX30ui\n315 configurations',gray,fs=8);box(a,5.15,0,4.85,3.7,'Reserved','Graz: 22 distinct records\nCMX: 12 production orders\n174 configurations',navy,fs=8);a.text(5,-.27,'Supplement: Michigan signal proxy (separate)',ha='center',fontsize=6.6,color=dark);title(a,'(a) Data separation');box(b,0,2.3,10,1.2,'Identical initial reports, K and margin','22 original variants',navy,fs=8);box(b,0,.0,10,1.7,'Matched comparison','Correctness | queries / rounds\nRuntime | uncertainty',teal,fs=8);arrow(b,5,2.3,5,1.7);title(b,'(b) Experimental protocol')
c.plot(t/60,p/1000,c=navy,lw=.65);c.axhline(0,c=gray,lw=.5);c.set_ylabel('Active power (kW)');title(c,'(c) CMX600V order A10: measured signal');d.plot(t/60,cu,c=navy,label='Positive-power integral');d.scatter(rep/60,cu[rep],c=orange,s=10,label='Illustrative 60 s reports');d.legend(frameon=False);d.set(xlabel='Elapsed time (min)',ylabel='Imported energy (Wh)');title(d,'(d) Cumulative representation')
for i,row in enumerate(ev.itertuples(),1):
 s=(pd.to_datetime(row.s,unit='s')-start).total_seconds()/60;e=(pd.to_datetime(row.e,unit='s')-start).total_seconds()/60
 for ax in [c,d]:ax.axvspan(s,e,color=teal,alpha=.1)
 c.text((s+e)/2,.96,str(i),transform=c.get_xaxis_transform(),ha='center',va='top',color=teal)
save(f,6)
# data read helper; packaged exact inputs
files=['CNC_FINAL_benchmark_case_medians.csv','CNC_FINAL_benchmark_comparisons.csv','CNC_FINAL_Graz_results.csv','CNC_FINAL_CMX_results.csv','CNC_FINAL_noise_summary.csv','CNC_U_results.csv','CNC_U_summary.csv','CNC_U_reporting_summary.csv','CNC_V3_comparison_summary.csv','CNC_V3_direct_summary.csv','CNC_V3_comparison.csv','CNC_V3_batch.csv','CNC_V3_direct.csv']
for fn in files:
 if (R/fn).resolve()!=(D/fn).resolve():shutil.copy2(R/fn,D/fn)
def read(fn):return pd.read_csv(R/fn)
med=read(files[0]);comp=read(files[1]);ex=pd.concat([read(files[2]),read(files[3])]);print(ex.method.unique(),flush=True)
groups=[('Graz',500,'Graz\n1 s'),('CMX600V',5,'CMX\n5 s'),('CMX600V',60,'CMX\n60 s'),('CMX600V',300,'CMX\n300 s')]; labs=[z[2] for z in groups];keys=['source','group','step','k'];xg=np.arange(4)
# 7 certification and query distributions from case medians
fr=med[med.method=='proposed_low'].copy();assert len(fr)==174 and fr.eligible.sum()==155 and fr.cert.sum()==155;f,axs=plt.subplots(2,2,figsize=(7,4.65),layout='constrained');a,b,c,d=axs.flat
cert=[int(fr[(fr.source==s)&(fr.step==st)].cert.sum()) for s,st,_ in groups];n=[len(fr[(fr.source==s)&(fr.step==st)]) for s,st,_ in groups];a.bar(xg,cert,color=teal,label='Certified');a.bar(xg,np.array(n)-cert,bottom=cert,color=gray,label='Abstained');a.set_xticks(xg,labs);a.set_ylabel('Decision configurations');a.legend(frameon=False);title(a,'(a) Correctness by validation group')
b.barh([0,1,2],[155,19,0],color=[teal,gray,red]);b.set_yticks([0,1,2],['Correct certificate','Correct abstention','Incorrect']);b.invert_yaxis();b.set_xlabel('Configurations');title(b,'(b) All 174 reserved cases');
for i,v in enumerate([155,19,0]):b.text(v+2,i,str(v),va='center');b.set_xlim(0,176)
base=med[med.method=='screened_bulk'];pairs=fr.merge(base,on=keys,suffixes=('_p','_b'));pairs=pairs[pairs.eligible_p];pairs.to_csv(D/'paired_original_low.csv',index=False)
for ax,subset in [(c,pairs),(d,pairs)]:
 vals=[]
 for s,st,_ in groups:
  z=subset[(subset.source==s)&(subset.step==st)];vals.append((z.q_b-z.q_p).to_numpy() if ax==c else z.q_p.to_numpy())
 ax.boxplot(vals,positions=xg,showfliers=True,widths=.55,patch_artist=True,boxprops=dict(facecolor='#D9E5EB',edgecolor=navy),medianprops=dict(color=navy));ax.set_xticks(xg,labs)
c.set_ylabel('Queries saved vs screened bulk');title(c,'(c) Paired query savings (eligible)');d.set_ylabel('Additional queries');title(d,'(d) Proposed query distribution');save(f,7)
# 8 matched original comparator across groups and network profiles
net={'low':(.1,.1),'balanced':(1,1),'remote':(50,10)}
def cost(df,pr):r,v=net[pr];return df.comp_ms+r*df.rounds+8*(16*df.q+40*df.rounds)/(v*1000)
comparison=comp[comp.is_best_median].copy();rows=[]
for _,r in comparison.iterrows():
 p1=med[(med.method=='proposed_'+r.profile)&(med.source==r.source)&(med.step==r.step)&med.eligible].copy();p2=med[(med.method==r.comparator)&(med.source==r.source)&(med.step==r.step)&med.eligible].copy();p1['cost']=cost(p1,r.profile);p2['cost']=cost(p2,r.profile);z=p1.merge(p2,on=keys,suffixes=('_p','_b'));z['network_profile']=r.profile;z['comparator']=r.comparator;rows.append(z)
paired=pd.concat(rows);paired.to_csv(D/'paired_best_original.csv',index=False)
f,axs=plt.subplots(2,2,figsize=(7,5.0),layout='constrained');a,b,c,d=axs.flat
for (s,st,lab),marker in zip(groups,['o','s','^','D']):
 z=paired[(paired.source==s)&(paired.step==st)&(paired.network_profile=='low')];a.scatter(z.cost_b,z.cost_p,s=13,marker=marker,alpha=.6,label=lab.replace('\n',' '))
lim=max(a.get_xlim()[1],a.get_ylim()[1]);a.plot([0,lim],[0,lim],':',c=gray);a.set(xlabel='Best original baseline (ms)',ylabel='Proposed (ms)',xlim=(0,lim),ylim=(0,lim));a.legend(frameon=False);title(a,'(a) Paired low-bandwidth costs')
for i,(s,st,_) in enumerate(groups):
 z=comparison[(comparison.source==s)&(comparison.step==st)&(comparison.profile=='low')].iloc[0];b.errorbar(z.improvement_pct,i,xerr=[[z.improvement_pct-z.lo],[z.hi-z.improvement_pct]],fmt='o',c=navy,capsize=3)
b.axvline(0,c=gray,ls='--');b.set_yticks(xg,labs);b.invert_yaxis();b.set_xlabel('Median cost reduction (%)');title(b,'(b) Descriptive cluster bootstrap')
for pr,mark in zip(net,['o','s','^']):
 z=[comparison[(comparison.source==s)&(comparison.step==st)&(comparison.profile==pr)].iloc[0] for s,st,_ in groups];c.plot(xg,[q.proposed_ms/q.baseline_ms for q in z],marker=mark,label=pr)
c.axhline(1,c=gray,ls=':');c.set_xticks(xg,labs);c.set_ylabel('Ratio of group median costs');c.legend(frameon=False);title(c,'(c) Network dependence')
# medians of components separately (not sum medians claim)
for i,(s,st,_) in enumerate(groups):
 z=fr[(fr.source==s)&(fr.step==st)&fr.eligible];nw=cost(z,'low')-z.comp_ms;d.bar(i-.17,z.comp_ms.median(),.34,color=navy,label='Computation' if i==0 else None);d.bar(i+.17,nw.median(),.34,color=orange,label='Modeled network' if i==0 else None)
d.set_xticks(xg,labs);d.set_ylabel('Component median (ms)');d.legend(frameon=False);title(d,'(d) Proposed low-bandwidth components');save(f,8)
# 9 separate timing blocks, matched group medians only
summ=read(files[8]);direct=read(files[9]);methods=['frozen','screened_bulk','CAS-PG-endpoint','CAS-pair-endpoint','CAS-batch-row','CAS-batch-pair','free_threshold'];ml=['Frozen','Screened bulk','Seq. row','Seq. pair','Batch row','Batch pair','Free threshold'];mat=[]
for m in methods:
 vals=[]
 for s,st,_ in groups:
  z=summ[(summ.source==s)&(summ.step==st)&(summ.profile=='low')];vals.append(float(z[z.method==m].cost.iloc[0]/z[z.method=='frozen'].cost.iloc[0]))
 mat.append(vals)
f,axs=plt.subplots(1,2,figsize=(7,3.9),layout='constrained',gridspec_kw={'width_ratios':[1.25,1]});a,b=axs;mat=np.array(mat);im=a.imshow(mat,aspect='auto',cmap='RdBu_r',norm=TwoSlopeNorm(vmin=min(.5,mat.min()-.01),vcenter=1,vmax=max(2.,mat.max()+.01)));a.set_xticks(xg,labs);a.set_yticks(range(len(ml)),ml);title(a,'(a) Cost / original frozen cost');
for i in range(len(ml)):
 for j in range(4):a.text(j,i,f'{mat[i,j]:.2f}',ha='center',va='center',fontsize=7,color='white' if mat[i,j]>2 else dark)
f.colorbar(im,ax=a,shrink=.75,label='Group median ratio');
for m,col,mk in [('frozen_repeat',navy,'o'),('direct_prune',teal,'s')]:
 z=direct[(direct.method==m)&(direct.profile=='low')];b.scatter(z.q,z.r,c=col,marker=mk,label=m.replace('_',' '),s=28)
 for s,st,lab in groups:
  q=z[(z.source==s)&(z.step==st)].iloc[0];
  if m=='direct_prune':b.annotate(lab.replace('\n',' '),(q.q,q.r),xytext=(3,4),textcoords='offset points',fontsize=7)
b.set(xlabel='Additional queries (group total)',ylabel='Rounds (group total)');b.legend(frameon=False);title(b,'(b) Separate direct-refinement block');save(f,9)
# 10 measurement noise
no=read(files[4]);f,axs=plt.subplots(1,2,figsize=(7,2.9),layout='constrained');a,b=axs;xx=no.rho*100
for col,lab,cl,m in [('observed_cert','Nominal',gray,'o'),('full_info_robust','Full-information robust',orange,'s'),('robust_cert','Selective robust',teal,'D')]:a.plot(xx,100*no[col]/no.trials,marker=m,c=cl,label=lab)
a.set(xlabel='Imposed error bound (%)',ylabel='Certification coverage (%)',ylim=(0,103));a.legend(frameon=False);title(a,'(a) Coverage under increment error')
b.plot(xx,100*no.nominal_wrong_reference/no.trials,'o-',c=red,label='Wrong nominal membership');b.plot(xx,100*no.robust_wrong_reference/no.trials,'s-',c=teal,label='Wrong robust membership');b.plot(xx,no.fraction_full_info_pct,'D--',c=navy,label='Full-information coverage retained');b.set(xlabel='Imposed error bound (%)',ylabel='Fraction (%)',ylim=(-3,105));b.legend(frameon=False,fontsize=6.6);title(b,'(b) Reliability and coverage retained');save(f,10)
# 11 clock geometry and actual uncertainty summary (exclude controls)
u=read(files[5]);u=u[u.delta>0];f,axs=plt.subplots(3,2,figsize=(7,6.4),layout='constrained');a,b,c,d,e,g=axs.flat
for ax,shared in [(a,True),(b,False)]:
 for i,(l,r) in enumerate([(1,3),(4,6),(7,9)]):
  ax.plot([l,r],[1,1],c=gray,lw=4,solid_capstyle='butt');ls,rs=(l+.7,r+.7) if shared else (l+[-.4,.5,-.5][i],r+[.5,-.4,.2][i]);ax.plot([ls,rs],[0,0],c=teal if shared else orange,lw=4,solid_capstyle='butt');arrow(ax,l,0.9,ls,.15,gray,'--');arrow(ax,r,.9,rs,.15,gray,'--')
 ax.set(xlim=(0,10.5),ylim=(-.5,1.5),yticks=[0,1],yticklabels=['Shifted','Nominal'],xlabel='Time (conceptual)')
title(a,'(a) Shared clock shift');title(b,'(b) Independent boundary errors')
sh=u[(u.model=='shared')&(u.method=='coupled_existing')];ag=sh.groupby('delta').agg(n=('cert','size'),box=('full_independent_cert','sum'),env=('full_env_cert','sum'),coupled=('full_cert','sum'))
for col,lab,cl,m in [('box','Independent core/outer',gray,'o'),('env','Offset envelope',orange,'s'),('coupled','Coupled offset',navy,'D')]:c.plot(ag.index,100*ag[col]/ag.n,marker=m,c=cl,label=lab)
c.set(xlabel='Timing tolerance (s)',ylabel='Full-information coverage (%)',ylim=(0,100));c.legend(frameon=False,fontsize=6.6);title(c,'(c) Shared-offset certificate comparison')
order=['coupled_existing','critical_1x16','critical_4x16','critical_8x32','screened_robust_bulk'];labels=['Existing','1×16','4×16','8×32','Bulk'];z=u.groupby(['model','method']).agg(cert=('cert','sum'),full=('full_cert','sum'),q=('extra_queries','sum'),r=('extra_rounds','sum'))
for model,cl,off in [('shared',navy,-.18),('independent',orange,.18)]:
 zz=z.loc[model].loc[order];d.bar(np.arange(5)+off,100*zz.cert/zz.full,.36,color=cl,label=model);e.scatter(zz.q,zz.r,c=cl,marker='o' if model=='shared' else 's',label=model,s=22)
 for name,qq,rr in zip(labels,zz.q,zz.r):
  if name in ('8×32','Bulk'):e.annotate(name,(qq,rr),xytext=(3,3),textcoords='offset points',fontsize=6.5)
 d.set_xticks(range(5),labels,rotation=15);d.set_ylabel('Full-information recovery (%)');d.set_ylim(0,108);d.legend(frameon=False)
e.set(xlabel='Additional measurements (total)',ylabel='Extra rounds (total)');e.legend(frameon=False);title(d,'(d) Budget and robust recovery');title(e,'(e) Retrieval trade-off')
for model,cl,mark in [('shared',navy,'o'),('independent',orange,'s')]:
 zz=u[(u.model==model)&(u.method=='critical_8x32')].groupby('step').agg(c=('cert','sum'),full=('full_cert','sum'));g.plot(range(3),100*zz.c/zz.full,marker=mark,c=cl,label=model)
g.set_xticks(range(3),['5','60','300']);g.set(xlabel='Reporting interval (s)',ylabel='Recovery (%)',ylim=(0,108));g.legend(frameon=False);title(g,'(f) 8×32 budget by reporting interval');save(f,11)
# 12 fixed-transcript analytical cost map, not reoptimized; same low-profile traces only
pp=pairs.copy();pp['D']=pp.q_b-pp.q_p;pp['dr']=pp.rounds_p-pp.rounds_b;pp['dc']=pp.comp_ms_p-pp.comp_ms_b;bw=np.geomspace(.02,20,95);rt=np.geomspace(.02,100,95);val=np.empty((len(rt),len(bw)));win=val.copy()
for i,r in enumerate(rt):
 for j,v in enumerate(bw):
  dif=pp.dc+r*pp.dr+8*(-16*pp.D+40*pp.dr)/(v*1000);val[i,j]=np.median(dif);win[i,j]=100*np.mean(dif<0)
np.savez_compressed(D/'fixed_transcript_regime.npz',bandwidth_Mbps=bw,rtt_ms=rt,median_delta_ms=val,win_pct=win);f,axs=plt.subplots(1,2,figsize=(7,3.5),layout='constrained');a,b=axs;im=a.pcolormesh(bw,rt,win,cmap='viridis',vmin=0,vmax=100,shading='auto');f.colorbar(im,ax=a,label='Cases faster (%)');a.contour(bw,rt,val,levels=[0],colors='white',linewidths=1.3);a.set(xscale='log',yscale='log',xlabel='Bandwidth (Mbit/s)',ylabel='RTT (ms)');title(a,'(a) Fixed low-profile transcripts');
for pr,(r,v) in net.items():a.scatter(v,r,marker='x',c='white',s=25);a.annotate(pr,(v,r),xytext=(-4,4) if pr=='remote' else (3,3),ha='right' if pr=='remote' else 'left',textcoords='offset points',color='white',fontsize=6)
b.axis('off');b.set_xlim(0,10);b.set_ylim(0,8);box(b,.3,6.35,9.4,1.3,'Already certified?','Yes → no additional data',teal);box(b,.3,4.55,9.4,1.3,'Trusted source-side analytics?','Yes → consider direct decision / event values',gray);box(b,.3,2.75,9.4,1.3,'Restricted timestamp interface','Evaluate saved payload vs round and CPU cost',navy);box(b,.3,.45,4.4,1.75,'Selective retrieval','If savings cover\nround and CPU cost',teal,fs=7.7);box(b,5.3,.45,4.4,1.75,'Screened bulk','High round or\ncompute cost',gray,fs=7.7);arrow(b,5,6.35,5,5.85);arrow(b,5,4.55,5,4.05);arrow(b,5,2.75,2.5,2.2);arrow(b,5,2.75,7.5,2.2);title(b,'(b) Engineering selection sequence');save(f,12)
print('FINISHED',flush=True)
