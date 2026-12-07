"""Redraw Figures 4–6 at the existing manuscript sizes; reuses frozen CSVs only.

Contract: Fig.4 contrasts biochemical separation and direct Raman comparators;
Fig.5 shows the very same egg-level PC coordinates grouped in two ways;
Fig.6 tests contrast response and the descriptive relationship across batches.
Only graphical encodings change. No model fitting other than the explanatory
straight line originally fitted in Fig.6b, no exclusions, no inferred CIs.
Style reference: ChenLiu-1996/figures4papers, design-theory.md; original code here.
"""
from pathlib import Path
from hashlib import sha256
from collections import Counter
import io, json, os
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / 'figure_refresh_2026-11-12/data/fig4_6'
OUT, QA = HERE.parent / 'figures', HERE / 'qa_4_6'
for path in (OUT, QA): path.mkdir(parents=True, exist_ok=True)
os.environ.setdefault('MPLCONFIGDIR', str(QA/'mpl_config'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter

BLUE, ORANGE, GREEN, PURPLE, GRAY = '#246987','#C36A37','#398478','#80649A','#657580'
INK, SPINE, GRID = '#263644','#7E8E98','#E2E8EB'
plt.rcParams.update({
    'font.family':'Times New Roman','font.weight':'bold',
    'font.size':8,'axes.titlesize':8.5,'axes.labelsize':8,'axes.titleweight':'bold','axes.labelweight':'bold',
    'xtick.labelsize':7,'ytick.labelsize':7,'legend.fontsize':7,'legend.frameon':False,
    'text.color':INK,'axes.labelcolor':INK,'axes.edgecolor':SPINE,'xtick.color':INK,'ytick.color':INK,
    'axes.linewidth':.66,'axes.spines.top':False,'axes.spines.right':False,
    'pdf.fonttype':42,'svg.fonttype':'none','figure.facecolor':'white','axes.facecolor':'white',
    'savefig.facecolor':'white','savefig.bbox':None,'axes.unicode_minus':True})

def fig_cm(w,h):return plt.figure(figsize=(w/2.54,h/2.54))
def axes(fig,box,grid=None):
    ax=fig.add_axes(box)
    ax.tick_params(length=3, width=.65, pad=3)
    ax.set_axisbelow(True)
    if grid:ax.grid(axis=grid,color=GRID,linewidth=.45,zorder=0)
    return ax
def panel(fig, x, letter):
    fig.text(x, .935, f'({letter})', ha='left', va='center', fontsize=9,
             family='Times New Roman', weight='bold', color='#202020')
def save(fig,idx):
    fig.savefig(OUT/f'Fig{idx}.svg',dpi=600,facecolor='white')
    fig.savefig(OUT/f'Fig{idx}.pdf',dpi=600,facecolor='white')
    fig.savefig(OUT/f'Fig{idx}.png',dpi=600,facecolor='white')
    from PIL import Image
    with Image.open(OUT/f'Fig{idx}.png') as img:
        img.thumbnail(tuple(round(x*160/600) for x in img.size),Image.Resampling.LANCZOS)
        img.save(QA/f'fig{idx}_preview.png')
    plt.close(fig)
def check_numeric(series):
    assert np.isfinite(np.asarray(series,dtype=float)).all()

audit={'source_hashes':{f.name:sha256(f.read_bytes()).hexdigest() for f in sorted(DATA.glob('*.csv'))},
       'input_folder':'revision_v6_2026-09-18/figures/data; byte-for-byte copies',
       'excluded_rows':0,'no_model_training':True,
       'original_embedded_sha256':{
       '4':'3714bc292adc5b7e39753e7f3468f723ce16e6ade433528e6dc8d0d126a15c9f',
       '5':'e29f0f857ef9fc7f271d733ec76fde81dd315f755579028604e8909536494b9d',
       '6':'1f9e0c431d34a6e752b28fa158baf55c8780e774e06e429ce4899d91ec607f34'}}

eggs=pd.read_csv(DATA/'Fig_3_concentrations.csv')
models=pd.read_csv(DATA/'Fig_3_direct_models.csv')
stats=np.loadtxt(DATA/'box_stats.csv',delimiter=',')
assert list(eggs.sex.value_counts().sort_index())==[144,144] and len(eggs)==288
assert list(models.model)==['single_linear','mean_linear','repeat_noise_linear','repeat_noise_rbf','batch_nuisance_linear']
assert (models.n_eggs==288).all()
check_numeric(eggs); check_numeric(models.drop(columns='model'))
f=fig_cm(17.526,7.5057)
a=axes(f,[.092,.190,.315,.66],'y')
b=axes(f,[.647,.190,.325,.66],'x')
panel(f,.018,'a')
panel(f,.51,'b')
rng=np.random.default_rng(42)   # presentation jitter along categorical x only
for code,col in enumerate((BLUE,ORANGE)):
    y=eggs.concentration[eggs.sex==code].to_numpy()
    q1,median,q3,low,high=stats[code];iqr=q3-q1
    assert np.allclose(stats[code,:3],np.quantile(y,[.25,.5,.75]),atol=1e-12)
    assert np.allclose([low,high],[min(y[y>=q1-1.5*iqr]),max(y[y<=q3+1.5*iqr])],atol=1e-12)
    # Adjacent observations and summaries: neither median nor whiskers are obscured.
    x=code+1
    xpts=x+rng.uniform(-.23,.008,len(y))
    a.scatter(xpts,y,s=7,c=col,alpha=.51,edgecolors='none',zorder=2)
    sx=x+.12; half=.085
    a.vlines(sx,low,high,color=col,lw=.95,zorder=3)
    a.hlines([low,high],sx-half*.62,sx+half*.62,color=col,lw=.95,zorder=3)
    a.add_patch(Rectangle((sx-half,q1),2*half,q3-q1,facecolor='white',edgecolor=col,lw=1.1,zorder=4))
    a.hlines(median,sx-half,sx+half,color=col,lw=1.5,zorder=5)
a.set(xlim=(.54,2.46),ylim=(2,15),ylabel='Estradiol (pg/mL)')
a.set_xticks([1,2],['Female','Male']);a.set_yticks([4,7,10,13])
a.tick_params(axis='x',length=0)
vals=models.balanced_accuracy.to_numpy()*100
assert [f'{v+1e-9:.1f}' for v in vals]==['56.3','51.0','49.0','48.3','53.5']
labs=['Single scan','Mean fusion','Noise-weighted linear','Noise-weighted RBF','Batch nuisance']
b.axvline(50,ls=(0,(3,2.4)),lw=.85,color=GRAY,zorder=2)
b.scatter(vals,np.arange(5),color=BLUE,s=25,zorder=3,edgecolors='white',linewidths=.5)
for i,v in enumerate(vals):
    b.annotate(f'{v+1e-9:.1f}',(v,i),xytext=(5.4 if v>=50 else -5.4,0),textcoords='offset points',
               ha='left' if v>=50 else 'right',va='center',fontsize=7.3)
b.set(xlim=(40,61),ylim=(4.56,-.55),xlabel='Balanced accuracy (%)')
b.set_yticks(range(5),labs); b.set_xticks([40,45,50,55,60]); b.tick_params(axis='y',length=0)
assert a.get_ylim()[0]<=eggs.concentration.min()<=eggs.concentration.max()<=a.get_ylim()[1]
save(f,4)
audit['Fig4']={'groups':{'Female':144,'Male':144},'all_points':len(eggs),
    'box_summary':'Median, Q1/Q3, most extreme observations inside 1.5 IQR; 10 coordinates checked against concentrations',
    'box_values':stats.tolist(),'direct_model_point_estimates_percent':vals.tolist(),
    'intervals':'As in embedded Fig.4b, no model error bars; 50% chance reference.',
    'display_jitter':'Deterministic seed 42; horizontal within-group position only.'}

scores=pd.read_csv(DATA/'Fig_4_scores.csv');ev=np.loadtxt(DATA/'pca_ev.csv',delimiter=',')
assert len(scores)==288 and np.array_equal(scores[['sex','batch']].to_numpy(),eggs[['sex','batch']].to_numpy())
check_numeric(scores);assert np.isclose(ev.round(1),[21.5,16.8]).all()
f=fig_cm(16.637,7.317866666666666)
a=axes(f,[.089,.17,.375,.62]);b=axes(f,[.579,.17,.375,.62])
panel(f,.018,'a');panel(f,.51,'b')
for s,col,marker,lab in [(0,BLUE,'o','Female'),(1,ORANGE,'^','Male')]:
    sl=scores[scores.sex==s]
    a.scatter(sl.PC1,sl.PC2,s=10.5,c=col,marker=marker,alpha=.72,edgecolor='none',label=lab,zorder=2)
a.legend(loc='lower left',bbox_to_anchor=(-.026,1.015),ncol=2,handlelength=1,handletextpad=.32,columnspacing=1.35,borderaxespad=0)
styles=[(BLUE,'o'),(ORANGE,'s'),(GREEN,'^'),(PURPLE,'D'),('#AA5662','v'),('#97752B','p'),(GRAY,'X'),('#367D84','<')]
for k,(col,m) in enumerate(styles,1):
    sub=scores[scores.batch==k]
    b.scatter(sub.PC1,sub.PC2,s=13,marker=m,facecolors='none',edgecolors=col,linewidths=.72,alpha=.96,label=str(k))
b.legend(loc='lower left',bbox_to_anchor=(-.015,1.015),ncol=8,handlelength=.9,handletextpad=.17,columnspacing=.65,borderaxespad=0)
for ax in [a,b]:
    for variable, setter in [('PC1',ax.set_xlim),('PC2',ax.set_ylim)]:
        lo,hi=scores[variable].min(),scores[variable].max()
        pad=(hi-lo)*.07
        setter(lo-pad,hi+pad)
    ax.set_xticks([-6,-3,0,3,6]);ax.set_yticks([-12,-8,-4,0,4])
    ax.set(xlabel=f'PC1 ({ev[0]:.1f}%)',ylabel=f'PC2 ({ev[1]:.1f}%)')
assert np.allclose(a.get_xlim(),b.get_xlim()) and np.allclose(a.get_ylim(),b.get_ylim())
save(f,5)
audit['Fig5']={'egg_coordinates_per_panel':len(scores),'batch_counts':{str(k):int(v) for k,v in Counter(scores.batch).items()},
 'pca_explained_variance_pct':ev.tolist(),'matched_axes':True,'same_PC_coordinates_in_both_panels':True,'pca_refit':False}

curves=pd.read_csv(DATA/'Fig_5_curves.csv');dp=pd.read_csv(DATA/'Fig_5_detectability.csv')
check_numeric(curves);check_numeric(dp)
assert np.allclose(curves.q,[.10,.15,.20,.25]) and np.all(np.diff(curves.q)>0)
assert len(dp)==32 and not dp.duplicated(['held_batch','contrast_q']).any()
assert set(dp.held_batch)==set(range(1,9)) and np.allclose(np.sort(dp.contrast_q.unique()),curves.q)
f=fig_cm(17.526,6.858)
a=axes(f,[.094,.182,.364,.67],'y');b=axes(f,[.595,.182,.364,.67],'y')
panel(f,.018,'a');panel(f,.51,'b')
# Nested unfilled marker sizes and distinct strokes reveal coincident data without offsets.
lines=[('matched','Matched',GRAY,'s','--',4),('covariance','Covariance',ORANGE,'^',':',6.1),
       ('shape','Shape',PURPLE,'o','-.',4.8),('nuisance','Nuisance',GREEN,'D','-',3.2)]
for k,lab,col,m,ls,ms in lines:
    a.plot(curves.q,curves[k],label=lab,marker=m,ms=ms,markerfacecolor='none',markeredgewidth=.8,
           color=col,lw=1.05,ls=ls)
a.set(xlim=(.09,.26),xlabel='Contrast q',ylabel='Balanced accuracy (%)')
a.set_xticks([.10,.15,.20,.25]);a.xaxis.set_major_formatter(FormatStrFormatter('%.2f'))
groups=[(.10,BLUE,'o'),(.15,GREEN,'s'),(.20,ORANGE,'^'),(.25,PURPLE,'D')]
for q,c,m in groups:
    sl=dp[np.isclose(dp.contrast_q,q)];assert len(sl)==8
    b.scatter(sl.theoretical_dprime_per_standardized_concentration,sl.empirical_balanced_accuracy*100,
              s=18,c=c,marker=m,linewidths=.4,edgecolors='white',label=f'q = {q:.2f}',zorder=3)
x=dp.theoretical_dprime_per_standardized_concentration.to_numpy();y=dp.empirical_balanced_accuracy.to_numpy()*100
coef=np.polyfit(x,y,1);xx=np.array([x.min(),x.max()]);r=np.corrcoef(x,y)[0,1]
assert np.isclose(round(r,3),.772)
b.plot(xx,np.polyval(coef,xx),ls=(0,(3,2)),c=GRAY,lw=.85,zorder=2)
b.set(xlim=(1.7,5),xlabel='Detectability reference D₀',ylabel='Batch balanced accuracy (%)')
b.set_xticks([2,3,4,5])
b.text(.025,.945,f'r = {r:.3f}',transform=b.transAxes,va='top',fontsize=7.3)
for ax in (a,b):
    ax.set_ylim(65,100);ax.set_yticks([70,80,90,100])
    ax.legend(loc='lower right',bbox_to_anchor=(.995,.04),ncols=2,handlelength=1.4,handletextpad=.37,
              columnspacing=.75,labelspacing=.52,borderaxespad=.1)
save(f,6)
audit['Fig6']={'n_curves':4,'n_contrasts':4,'n_values':16,'scatter_points':32,'batches':8,
    'r_full_precision':r,'descriptive_slope_and_intercept':coef.tolist(),
    'legends':'lower-right in both panels','data_point_displacement':False,'intervals':'none in original'}
audit['outputs']={p.name:sha256(p.read_bytes()).hexdigest() for p in sorted(OUT.glob('Fig*.*')) if p.stem in {'Fig4','Fig5','Fig6'}}
(QA/'data_audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf-8')
print('Fig.4–6 rendered; input values, groups, reference quartiles, PC ordination and Pearson r checked.')
