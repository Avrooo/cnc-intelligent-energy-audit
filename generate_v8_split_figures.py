from pathlib import Path
import re, hashlib
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from docx import Document
from docx.shared import Inches
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from lxml import etree
R=Path(__file__).resolve().parent; F=R/'V8_figures'; F.mkdir(exist_ok=True)
navy='#284E70'; orange='#C27832'; teal='#378574'; gray='#919DA8'; dark='#26333D'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.labelsize':9,'axes.titlesize':10,'axes.titleweight':'bold','legend.fontsize':8,'xtick.labelsize':8,'ytick.labelsize':8,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.75,'lines.linewidth':1.15,'svg.fonttype':'none','pdf.fonttype':42,'savefig.facecolor':'white'})
x=pd.read_csv(R/'V5_figure_data/CMX_A10_example.csv'); ev=pd.read_csv(R/'V5_figure_data/CMX_A10_events.csv'); t=x.seconds.to_numpy(); p=x.power_W.to_numpy(); cu=x.positive_Wh.to_numpy(); rep=np.flatnonzero(x.report.to_numpy()); starts=(ev.s-ev.s.iloc[0]).to_numpy(); ends=(ev.e-ev.s.iloc[0]).to_numpy()
assert len(ev)==6 and np.all(np.diff(t)==1) and np.allclose(np.diff(cu),np.maximum(p[:-1],0)/3600)
assert np.allclose(cu[ends]-cu[starts],ev.positive_Wh)
# Preserve real measured values and all reporting positions, redraw panels only.
f,(a,b)=plt.subplots(2,1,figsize=(7,3.85),sharex=True,layout='constrained')
for ax in (a,b):
 for i,(s,e) in enumerate(zip(starts,ends),1):
  ax.axvspan(s/60,e/60,color=teal,alpha=.10,zorder=0)
  if ax is a: ax.text((s+e)/120,.96,str(i),transform=ax.get_xaxis_transform(),ha='center',va='top',color=teal,fontweight='bold',fontsize=9)
 ax.set_xlim(0,t[-1]/60)
a.plot(t/60,p/1000,c=navy,lw=.75);a.axhline(0,c=gray,lw=.6);a.set_ylabel('Active power (kW)');a.set_title('(a) Measured CNC power and MES production intervals',loc='left');a.tick_params(labelbottom=False);a.margins(y=.15)
b.plot(t/60,cu,c=navy,lw=1.1,label='Full sampled integral (reference)');b.scatter(t[rep]/60,cu[rep],c=orange,s=19,zorder=4,label='Initial reports (60 s + final boundary)');b.set(xlabel='Elapsed time (min)',ylabel='Imported energy (Wh)');b.set_title('(b) Cumulative energy and initial observations',loc='left');b.legend(frameon=False,loc='upper left')
# save two figures consistently at 600 dpi and vector masters
for ext in ('png','pdf','svg'):
 f.savefig(F/f'Fig01.{ext}',dpi=600,bbox_inches='tight',pad_inches=.07)
plt.close(f)
# Retain evaluation diagram content, as two panels only.
def box(ax,x,y,w,h,head,body,col,fs=9):
 ax.add_patch(Rectangle((x,y),w,h,facecolor='white',edgecolor=col,lw=1.1))
 ax.text(x+w/2,y+h*.72,head,ha='center',va='center',color=col,fontsize=fs,fontweight='bold')
 ax.text(x+w/2,y+h*.30,body,ha='center',va='center',color=dark,fontsize=fs-.7,linespacing=1.2)
f,(a,b)=plt.subplots(1,2,figsize=(7,2.18),layout='constrained')
for ax in (a,b):ax.set_xlim(0,10);ax.set_ylim(-.48,4.2);ax.axis('off')
a.set_title('(a) Data separation',loc='left');b.set_title('(b) Experimental protocol',loc='left')
box(a,0,.15,4.8,3.7,'Development','Original 500 Hz + five-axis\nPurdue VM20i / VMX30ui\n315 configurations',gray,8.7)
box(a,5.2,.15,4.8,3.7,'Reserved','Graz: 22 distinct records\nCMX: 12 production orders\n174 configurations',navy,8.7)
a.text(5,-.23,'Supplement: Michigan signal proxy (separate)',ha='center',va='center',fontsize=7.5,color=dark)
box(b,0,2.45,10,1.4,'Identical initial reports, K and margin','22 original variants',navy,9)
box(b,0,.15,10,1.7,'Matched comparison','Correctness | queries / rounds\nRuntime | uncertainty',teal,9)
b.annotate('',xy=(5,1.85),xytext=(5,2.45),arrowprops={'arrowstyle':'-|>','color':navy,'lw':1.1})
for ext in ('png','pdf','svg'):
 f.savefig(F/f'Fig07.{ext}',dpi=600,bbox_inches='tight',pad_inches=.07)
plt.close(f)

