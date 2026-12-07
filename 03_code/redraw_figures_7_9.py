"""Replot frozen manuscript results. Usage: python plot_7_to_9.py [--out DIRECTORY].

Fig 7: template geometry (42 off-diagonal values, 7 self-correlations masked).
Fig 8: pooled nominal model estimates/95% CIs and 8 within-batch comparisons.
Fig 9: auxiliary concentration calibration and deviations from chance for 3 controls.
Quantitative panels, same physical frame as the English Word manuscript. No exclusions,
fitting for display, simulated observations, selective jitter, or recomputed uncertainty.
"""
from pathlib import Path
import argparse, hashlib, json, os
import numpy as np
import pandas as pd

here=Path(__file__).resolve().parent
os.environ.setdefault('MPLCONFIGDIR',str(here/'mpl-cache'))
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

ap=argparse.ArgumentParser(__doc__);ap.add_argument('--out',type=Path,default=here.parent/'figures');out=ap.parse_args().out
out.mkdir(exist_ok=True,parents=True)
previous_source = here.parents[1] / 'figure_refresh_2026-11-12/fig7_9'
data=previous_source/'data'; provenance=json.loads((previous_source/'provenance.json').read_text(encoding='utf-8'))
for key,meta in provenance['inputs'].items():assert hashlib.sha256((data/(key+'.csv')).read_bytes()).hexdigest()==meta['sha256']
blue='#246987';orange='#C36A37';green='#398478';purple='#80649A';gray='#657580';ink='#263740';light='#DCE3E6'
plt.rcParams.update({'font.family':'Times New Roman','font.weight':'bold','axes.labelweight':'bold','axes.titleweight':'bold',
 'font.size':8,'axes.labelsize':8,'axes.titlesize':8,'xtick.labelsize':7,'ytick.labelsize':7,'legend.fontsize':7,
 'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#819099','axes.linewidth':0.65,'axes.labelcolor':ink,'text.color':ink,
 'xtick.color':ink,'ytick.color':ink,'xtick.major.width':.65,'ytick.major.width':.65,'xtick.major.size':2.4,'ytick.major.size':2.4,
 'axes.axisbelow':True,'svg.fonttype':'none','pdf.fonttype':42,'savefig.facecolor':'white','figure.facecolor':'white'})
audit={}
def save(fig,n,w,h):
    fig.set_size_inches(w/2.54,h/2.54);fig.canvas.draw()
    rend=fig.canvas.get_renderer();fbox=fig.bbox;bad=[]
    for t in fig.findobj(plt.Text):
        if t.get_visible() and t.get_text().strip():
            b=t.get_window_extent(rend)
            if not(np.isfinite(b.extents).all() and b.x0>=fbox.x0-1 and b.y0>=fbox.y0-1 and b.x1<=fbox.x1+1 and b.y1<=fbox.y1+1):bad.append(t.get_text())
    assert not bad,(n,bad)
    fig.savefig(out/f'Fig{n}.png',dpi=600,facecolor='white')
    fig.savefig(out/f'Fig{n}.pdf',dpi=600,facecolor='white')
    fig.savefig(out/f'Fig{n}.svg',dpi=600,facecolor='white')
    audit[str(n)]={'width_cm':w,'height_cm':h,'png_dpi':600,'text_within_canvas':True}
    plt.close(fig)

def panel(fig, x, letter):
    fig.text(x, .935, f'({letter})', ha='left', va='center', fontsize=9,
             family='Times New Roman', weight='bold', color='#202020')
def horiz_scale(ax):
    ax.grid(axis='x',linewidth=.55,color=light)
    ax.spines['left'].set_visible(False);ax.tick_params(axis='y',length=0,pad=4)

# Same signed correlation scale and target-row coordinates as the original.
matrix=pd.read_csv(data/'matrix.csv',index_col=0)
values=matrix.values; assert values.shape==(7,7) and np.isfinite(values).all()
fig=plt.figure(figsize=(3.425197,2.425197));a=fig.add_axes([.115,.185,.552,.775]);a.set_facecolor('#E6EBEE')
cm=LinearSegmentedColormap.from_list('cool_warm_ink',[blue,'#F8FAFA',orange],N=257);cm.set_bad('#E6EBEE')
im=a.imshow(np.ma.array(values,mask=np.eye(7,dtype=bool)),cmap=cm,vmin=-.25,vmax=.25,interpolation='nearest')
labels=['T','C1','C2','C3','C4','E1','E2']
a.set(xticks=list(range(7)),yticks=list(range(7)),xticklabels=labels,yticklabels=labels,xlabel='Template',ylabel='Template')
a.tick_params(length=0,pad=2);a.xaxis.labelpad=3;a.yaxis.labelpad=3
for spine in a.spines.values():spine.set_visible(False)
for j in range(7):a.text(j,j,'–',size=7,ha='center',va='center',color=gray)
for j in [3,6]:a.text(j,0,f'{values[0,j]:.3f}'.replace('-','−'),size=6.15,ha='center',va='center',color=ink)
for edge in [.5,4.5]:
    a.axhline(edge,color='white',lw=1);a.axvline(edge,color='white',lw=1)
fig.text(.702,.94,'Inverse-covariance-\nweighted correlation',fontsize=7.0,ha='left',va='top',linespacing=1.12)
cb=fig.colorbar(im,cax=fig.add_axes([.715,.754,.25,.041]),orientation='horizontal',ticks=[-.25,0,.25]);cb.set_ticklabels(['−0.25','0','0.25']);cb.outline.set_visible(False);cb.ax.tick_params(length=1.8,pad=2,labelsize=6.4)
for y,k,desc in [(.625,'T','Target'),(.458,'C1–C4','Calibration decoys'),(.291,'E1–E2','Evaluation decoys')]:
    fig.text(.702,y,k,ha='left',va='top',size=7.2,weight='bold');fig.text(.702,y-.069,desc,ha='left',va='top',size=7.0)
save(fig,7,8.70,6.16)

model_ids=['parameter_matched_full_cnn','high_resolution_full_cnn','parameter_matched_window_cnn','decoy_orthogonal_detector','physics_residual_cnn']
model_labels=['Compressed full','High-resolution full','Target window','Nuisance-orthogonal\ndetector','Residual CNN']
colors=[orange,gray,gray,green,blue];symbols=['o','o','o','s','D']
m=pd.read_csv(data/'metrics.csv',index_col=0).loc[model_ids];ci=pd.read_csv(data/'intervals.csv',index_col=0).loc[model_ids];pairs=pd.read_csv(data/'paired.csv',index_col=0).sort_index()
assert list(pairs.index)==list(range(1,9)) and bool((pairs.physics_residual_cnn>pairs.parameter_matched_full_cnn).all())
assert ((ci.low <= m.nominal_020)&(m.nominal_020<=ci.high)).all()
fig=plt.figure(figsize=(6.901575,2.759843));panel(fig,.018,'a');panel(fig,.51,'b')
a=fig.add_axes([.182,.19,.30,.60]);b=fig.add_axes([.615,.19,.366,.60])
fig.text(.182,.835,'95% batch-bootstrap intervals',size=7,color=gray,ha='left',va='center')
for j,(v,lo,hi) in enumerate(zip(m.nominal_020,ci.low,ci.high)):
    a.errorbar(v,j,xerr=[[v-lo],[hi-v]],fmt=symbols[j],ms=4.4,capsize=2.3,elinewidth=1.05,capthick=.8,color=colors[j],zorder=3)
a.set(yticks=range(5),yticklabels=model_labels,ylim=(4.57,-.57),xlabel='Balanced accuracy (%)')
for pos,v in enumerate(pairs.itertuples()):
    b.plot([v.parameter_matched_full_cnn,v.physics_residual_cnn],[pos,pos],lw=1.15,c='#A0ACB3',zorder=2)
b.scatter(pairs.parameter_matched_full_cnn,range(8),marker='o',s=18,facecolor='white',edgecolor=orange,linewidths=1.15,zorder=3)
b.scatter(pairs.physics_residual_cnn,range(8),marker='D',s=16,color=blue,linewidths=.5,zorder=4)
b.set(yticks=range(8),yticklabels=[f'Batch {i}' for i in range(1,9)],ylim=(7.48,-.48),xlabel='Batch balanced accuracy (%)')
for ax in [a,b]:
    ax.set(xlim=(50,100),xticks=range(50,101,10));horiz_scale(ax);ax.xaxis.labelpad=4
lg=[Line2D([],[],marker='o',lw=0,mfc='white',mec=orange,mew=1.1,ms=4.1,label='Compressed full'),Line2D([],[],marker='D',lw=0,color=blue,ms=3.7,label='Residual CNN')]
fig.legend(handles=lg,loc='center left',bbox_to_anchor=(.611,.835),ncol=2,frameon=False,handlelength=.8,columnspacing=1.2,handletextpad=.45,borderaxespad=0)
save(fig,8,17.53,7.01)

conc=pd.read_csv(data/'concentration.csv');assert len(conc)==conc.egg_key.nunique()==288
x=conc.reference_standardized_concentration.to_numpy();y=conc.predicted_standardized_concentration.to_numpy();r=np.corrcoef(x,y)[0,1]
assert np.isfinite(x).all() and np.isfinite(y).all() and min(x.min(),y.min())>=-2.65 and max(x.max(),y.max())<=2.65
control=pd.read_csv(data/'controls.csv',index_col=0).loc[model_ids,['calibration_decoy_mean','heldout_decoy_mean','real_unmodified']];dev=control.to_numpy()-50
assert dev.shape==(5,3) and np.isfinite(dev).all() and np.abs(dev).max()<20
fig=plt.figure(figsize=(6.901575,3.547244));panel(fig,.018,'a');panel(fig,.51,'b')
a=fig.add_axes([.106,.186,.349,.674]);b=fig.add_axes([.663,.186,.309,.674]);a.set_aspect('equal',adjustable='box')
a.plot([-2.65,2.65],[-2.65,2.65],ls='--',color='#86949C',lw=.85,zorder=0)
a.scatter(x,y,s=10,color=blue,alpha=.67,linewidths=0,zorder=2)
a.set(xlim=(-2.65,2.65),ylim=(-2.65,2.65),xticks=range(-2,3),yticks=range(-2,3),xlabel='Reference standardized concentration',ylabel='Predicted standardized concentration')
a.text(.035,.965,f'r = {r:.3f}\nCalibration R² = {r*r:.3f}',transform=a.transAxes,va='top',fontsize=7.1,linespacing=1.35)
a.legend(handles=[Line2D([],[],ls='--',color='#86949C',lw=.85,label='Identity')],loc='lower right',frameon=False,borderpad=.3,handlelength=1.5,handletextpad=.4)
b.axvspan(-5,5,color='#E9EEF0',zorder=-2);b.axvline(0,color='#667984',lw=.78,zorder=0)
markers=['o','s','^']
for j in range(5):
    for k,mark in enumerate(markers):
        b.scatter(dev[j,k],j+(k-1)*.19,s=19 if k!=2 else 22,marker=mark,edgecolor=colors[j],facecolor='white' if k==1 else colors[j],linewidths=.85,zorder=3)
b.set(yticks=range(5),yticklabels=model_labels,ylim=(4.65,-.65),xlim=(-20,20),xticks=range(-20,21,10),xlabel='Deviation from chance\n(percentage points)')
b.spines['left'].set_visible(False);b.tick_params(axis='y',length=0,pad=4)
h=[Line2D([],[],marker=mark,ls='none',ms=4.1,mfc='white' if k==1 else gray,mec=gray,label=s) for k,(mark,s) in enumerate(zip(markers,['Cal.','Eval.','Unmod.']))]
fig.legend(handles=h,loc='center left',bbox_to_anchor=(.665,.879),ncol=3,frameon=False,handlelength=.8,handletextpad=.4,columnspacing=.75,borderaxespad=0)
save(fig,9,17.53,9.01)
(here/'render_audit.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
print('Exported all 3 figure triplets. Canvas checks passed.')
