from __future__ import annotations
import os, json, hashlib, time
from pathlib import Path
os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
os.environ.setdefault('OMP_NUM_THREADS','2')
import numpy as np
import pandas as pd

W=Path(__file__).resolve().parent
OLD=W.parent/'real_data_baseline_2026-09-16'
ROOT=W.parent.parent
D=W/'processed'; D.mkdir(exist_ok=True)
P=json.loads((W/'protocol.json').read_text(encoding='utf8'))
SEED=P['random_seed']; MC=P['monte_carlo_iterations']
T=pd.read_csv(OLD/'processed/master_egg_table_safe.csv')
Z=np.load(OLD/'processed/spectral_fusion_feature_matrices.npz')
X=Z['mean_fusion']; axis=Z['axis']; y=T.sex.to_numpy(int); c=T.concentration.to_numpy(float); b=T.batch.to_numpy(int)
N,d=X.shape

def ma(x,n):
    return np.convolve(np.pad(x,n//2,mode='reflect'),np.ones(n)/n,mode='valid')

def read_residuals():
    cache=D/'measured_repeats.npz'
    if cache.exists():
        z=np.load(cache); return z['residuals'],z['egg_index']
    rr=[]; ee=[]; maxdiff=0.
    for i,row in T.iterrows():
        scans=[]
        for name in row.spectrum_files.split(';'):
            a=np.loadtxt(ROOT/'实验数据_整理'/'拉曼实验数据'/Path(name.replace('\\','/')),delimiter=',')
            keep=(a[:,0]>=400)&(a[:,0]<=1800)
            raw=np.interp(axis,a[keep,0],a[keep,1]); smooth=ma(raw,11)
            corr=smooth-ma(smooth,401); corr-=corr.mean(); corr/=np.sqrt(np.mean(corr**2))
            scans.append(corr)
        scans=np.asarray(scans); maxdiff=max(maxdiff,float(np.max(np.abs(scans.mean(0)-X[i]))))
        if len(scans)>1:
            # Each egg contributes equally when sampling. Correct finite-r residual attenuation.
            residual=(scans-scans.mean(0))/np.sqrt(1-1/len(scans))
            rr.extend(residual); ee.extend([i]*len(scans))
    assert maxdiff<1e-9, maxdiff
    rr=np.asarray(rr); ee=np.asarray(ee)
    np.savez_compressed(cache,residuals=rr,egg_index=ee,max_cache_difference=maxdiff)
    return rr,ee
R,RE=read_residuals()

def peaks(shift=0.,width=1.,weights=None,eta=1.):
    centers=np.array([720.,1005.,1165.,1450.,1605.])+shift
    widths=np.array([12.,10.,14.,16.,12.])*width
    amps=np.array([.7,1.,.6,.9,.8])*(np.ones(5) if weights is None else weights)
    u=(axis[:,None]-centers)/widths
    mat=(eta/(1+u*u)+(1-eta)*np.exp(-np.log(2)*u*u))*amps
    mat-=mat.mean(0)
    return mat
H=peaks(); h=H.sum(1); H/=np.sqrt(np.mean(h*h)); h=H.sum(1)
def template(shift=0.,width=1.,weights=None,eta=1.):
    v=peaks(shift,width,weights,eta).sum(1)
    return v/np.sqrt(np.mean(v*v))
hs=(template(2)-template(-2))/4
hw=(template(width=1.05)-template(width=.95))/.1
Q=np.column_stack([H,hs,hw])

def ba(yy,pred):
    if not np.any(yy==0) or not np.any(yy==1): return np.nan
    return .5*(np.mean(pred[yy==0]==0)+np.mean(pred[yy==1]==1))
def auc(yy,score):
    pos=score[yy==1]; neg=score[yy==0]
    return float(np.mean((pos[:,None]>neg)+.5*(pos[:,None]==neg)))
def threshold(yy,score):
    # Higher concentration/response predicts female (0), direction fixed before evaluation.
    u=np.unique(score); tt=np.r_[u[0]-1e-8,(u[:-1]+u[1:])/2,u[-1]+1e-8]
    pr=score[:,None]<tt
    val=.5*(pr[yy==1].mean(0)+(~pr[yy==0]).mean(0))
    ids=np.flatnonzero(np.isclose(val,val.max()))
    return float(tt[ids[len(ids)//2]])

def fit_context(idx):
    idx=np.asarray(idx); mu=X[idx].mean(0); A=X[idx]-mu
    _,s,V=np.linalg.svd(A,full_matrices=False)
    eig=s*s/max(len(idx)-1,1)
    select=np.isin(RE,idx); pool=R[select]; owners=RE[select]
    unique=np.unique(owners)
    weights=np.array([1/np.sum(owners==o) for o in owners]); weights/=weights.sum()
    var=(pool**2*weights[:,None]).sum(0)
    sigma=float(np.sqrt(var.mean()))
    med=float(np.median(c[idx])); scale=max(float(1.4826*np.median(np.abs(c[idx]-med))),1e-9)
    return dict(idx=idx,mu=mu,V=V,eig=eig,pool=pool,weights=weights,sigma=sigma,med=med,scale=scale,
                ridgebase=max(float(np.median(np.var(A,axis=0,ddof=1)+var/3)),1e-7))

def inverse(ctx,mat,ridge):
    lam=ridge*ctx['ridgebase']; V=ctx['V']; ev=ctx['eig']
    return mat/lam-V.T@((ev/(lam*(lam+ev)))[:,None]*(V@mat))

def columns(ctx):
    out=[('matched',None,h/(h@h))]
    V=ctx['V'][:25]; ev=ctx['eig'][:25]; lam=ctx['ridgebase']
    v=h/lam-V.T@((ev/(lam*(lam+ev)))*(V@h)); out.append(('legacy_pca',None,v/(h@v)))
    for ridge in P['covariance_ridge_grid']:
        invq=inverse(ctx,Q,ridge); invh=invq[:,:5].sum(1)
        out.append(('regularized_covariance',ridge,invh/(h@invh)))
        constraints=np.column_stack([h,hs,hw]); invg=np.column_stack([invh,invq[:,5:]])
        co=np.linalg.solve(constraints.T@invg+1e-9*np.eye(3),np.array([1.,0.,0.]))
        v=invg@co; out.append(('shape_constrained',ridge,v/(h@v)))
        # Joint GLS amplitude estimates with individual peak amplitudes free to vary.
        invH=invq[:,:5]; gram=H.T@invH
        g=np.linalg.solve(gram+1e-5*np.trace(gram)/5*np.eye(5),np.ones(5)/5)
        v=invH@g; out.append(('multipeak_gls',ridge,v/(h@v)))
    return out

def make_scene(ctx,idx,scenario,reps,rng):
    idx=np.asarray(idx); zz=np.clip((c[idx]-ctx['med'])/ctx['scale'],-2.5,2.5)
    k=len(idx); q=.20
    if scenario.startswith('nominal_'): q=int(scenario[-3:])/100
    if scenario in ['real_unmodified','zero_signal_stress']: q=0.
    trueh=np.broadcast_to(h,(reps,k,d)).copy()
    if scenario=='shift_minus10': trueh[:]=template(-10)
    if scenario=='shift_plus10': trueh[:]=template(10)
    if scenario=='width_075': trueh[:]=template(width=.75)
    if scenario=='width_125': trueh[:]=template(width=1.25)
    if scenario=='wrong_fingerprint': trueh[:]=template(160)
    if scenario in ['relative_peak_cv020','mixed_mismatch']:
        for m in range(reps):
            for j in range(k):
                weights=np.exp(rng.normal(-.5*.2**2,.2,5))
                shift=rng.uniform(-10,10) if scenario=='mixed_mismatch' else 0
                width=rng.uniform(.8,1.2) if scenario=='mixed_mismatch' else 1
                eta=rng.uniform(.3,1.) if scenario=='mixed_mismatch' else 1
                trueh[m,j]=template(shift,width,weights,eta)
    amp=np.broadcast_to(zz,(reps,k)).copy()
    if scenario=='shuffled_concentration':
        # Shuffle only within held batch, preserving its concentration distribution.
        for m in range(reps):
            for bb in np.unique(b[idx]):
                jj=np.flatnonzero(b[idx]==bb); amp[m,jj]=rng.permutation(amp[m,jj])
    if scenario=='real_unmodified': noise=np.zeros((reps,k,d))
    else:
        pick=rng.choice(len(ctx['pool']),size=(reps,k),p=ctx['weights'])
        # Additional perturbation stress, not a claim about actual 3-scan noise reduction.
        noise=ctx['pool'][pick]/np.sqrt(3)
    xx=X[idx][None,:,:]+q*ctx['sigma']*amp[:,:,None]*trueh+noise
    return xx

ALL=P['models']; SC=P['scenarios']; idxall=np.arange(N)
# Store complete paired predictions. Positive signed score predicts male.
scores=np.zeros((len(ALL),len(SC),MC,N)); accepted=np.zeros((len(ALL),MC,N),dtype=bool)
selection=[]; audits=[]; weightsave=[]
t0=time.time()
for outer,held in enumerate(np.unique(b)):
    tr=np.where(b!=held)[0]; te=np.where(b==held)[0]
    groups=np.array_split(np.unique(b[tr]),3)
    inner_scores={}; inner_y=[]; inner_egg=[]
    for fi,group in enumerate(groups):
        val=tr[np.isin(b[tr],group)]; fit=tr[~np.isin(b[tr],group)]
        assert not set(fit)&set(val) and not set(fit)&set(te)
        ctx=fit_context(fit); cols=columns(ctx); weights=np.column_stack([x[2] for x in cols])
        for sj,sc in enumerate(['nominal_020','mixed_mismatch']):
            xx=make_scene(ctx,val,sc,6,np.random.default_rng(SEED+outer*1000+fi*100+sj))
            out=(xx-ctx['mu'])@weights/ctx['sigma']/.2
            for kk,(name,ridge,_) in enumerate(cols): inner_scores.setdefault((name,ridge),[]).append(out[:,:,kk].ravel())
            inner_y.extend(np.tile(y[val],6)); inner_egg.extend(np.tile(val,6))
    iy=np.asarray(inner_y); ie=np.asarray(inner_egg); selected={}
    for name in ALL:
        trials=[]
        for key,parts in inner_scores.items():
            if key[0]!=name: continue
            pred=np.concatenate(parts); cut=threshold(iy,pred); val=ba(iy,pred<cut)
            trials.append((val,key,cut,pred))
        best=max(trials,key=lambda it:it[0]); _,key,cut,pred=best
        reject=float(np.quantile(np.abs(pred-cut),.20))
        selected[name]=(key[1],cut,reject)
        selection.append(dict(held_batch=int(held),model=name,ridge=key[1],threshold=cut,
                              confidence_cutoff=reject,inner_ba=best[0]))
    ctx=fit_context(tr); cols=columns(ctx)
    weight=np.column_stack([next(w for n,r,w in cols if n==name and r==selected[name][0]) for name in ALL])
    weightsave.append(weight)
    audits.append(dict(held_batch=int(held),n_train=len(tr),n_test=len(te),noise_eggs=len(np.unique(RE[np.isin(RE,tr)])),
                      train_noise_sigma=ctx['sigma'],concentration_center=ctx['med'],concentration_scale=ctx['scale']))
    for sj,sc in enumerate(SC):
        q=int(sc[-3:])/100 if sc.startswith('nominal_') else .20
        xx=make_scene(ctx,te,sc,MC,np.random.default_rng(SEED+50000+outer*100+sj))
        pred=(xx-ctx['mu'])@weight/ctx['sigma']/q
        for mi,name in enumerate(ALL):
            cut=selected[name][1]
            scores[mi,sj][:,te]=cut-pred[:,:,mi]
            if sc=='nominal_020': accepted[mi][:,te]=np.abs(pred[:,:,mi]-cut)>=selected[name][2]
    print(f'Batch {held}: train {len(tr)} test {len(te)}, elapsed {time.time()-t0:.1f}s',flush=True)

np.savez_compressed(D/'paired_oof_predictions.npz',scores=scores,accepted=accepted,y=y,batch=b,egg_key=T.egg_key.to_numpy(str),models=np.asarray(ALL),scenarios=np.asarray(SC))
np.savez_compressed(D/'learned_filter_weights.npz',weights=np.stack(weightsave),axis=axis,models=np.asarray(ALL))
pd.DataFrame(selection).to_csv(D/'nested_selection.csv',index=False)
pd.DataFrame(audits).to_csv(D/'fold_audit.csv',index=False)

rows=[]; foldrows=[]; perfs={}
for mi,name in enumerate(ALL):
    for sj,sc in enumerate(SC):
        ss=scores[mi,sj]; ba_mc=np.array([ba(y,v>=0) for v in ss]); auc_mc=np.array([auc(y,v) for v in ss])
        for held in np.unique(b):
            mask=b==held; vals=[ba(y[mask],v[mask]>=0) for v in ss]
            foldrows.append(dict(model=name,scenario=sc,held_batch=int(held),balanced_accuracy=float(np.mean(vals))))
        rows.append(dict(model=name,scenario=sc,balanced_accuracy=float(ba_mc.mean()),auc=float(auc_mc.mean()),mc_sd=float(ba_mc.std()),n_eggs=N,mc_replicates=MC))
        perfs[name,sc]=ba_mc
summary=pd.DataFrame(rows); summary.to_csv(D/'scenario_metrics.csv',index=False)
folds=pd.DataFrame(foldrows); folds.to_csv(D/'batch_metrics.csv',index=False)

# Bootstrap experimental batches; MC perturbations are averaged within each egg first.
rng=np.random.default_rng(SEED+600000); boot=[]
primary=SC.index('nominal_020'); refs=(scores[0,primary]>=0)==y[None,:]
cor=((scores[:,primary]>=0)==y[None,None,:]).mean(1)
for it in range(2000):
    bb=rng.choice(np.unique(b),8,replace=True); ids=np.concatenate([np.where(b==v)[0] for v in bb])
    yy=y[ids]
    vals=.5*(cor[:,ids][:,yy==0].mean(1)+cor[:,ids][:,yy==1].mean(1))
    boot.append(vals)
boot=np.asarray(boot); ci=[]
for mi,name in enumerate(ALL):
    delta=boot[:,mi]-boot[:,0]
    ci.append(dict(model=name,ba_low=float(np.quantile(boot[:,mi],.025)),ba_high=float(np.quantile(boot[:,mi],.975)),
                   improvement_vs_matched_low=float(np.quantile(delta,.025)),improvement_vs_matched_high=float(np.quantile(delta,.975))))
pd.DataFrame(ci).to_csv(D/'batch_bootstrap_intervals.csv',index=False)
coverage=[]
for mi,name in enumerate(ALL):
    vals=[]; cov=[]
    for m in range(MC):
        mask=accepted[mi,m]; vals.append(ba(y[mask],scores[mi,primary,m,mask]>=0)); cov.append(mask.mean())
    coverage.append(dict(model=name,target_inner_coverage=.8,actual_test_coverage=float(np.mean(cov)),selective_ba=float(np.mean(vals))))
pd.DataFrame(coverage).to_csv(D/'calibrated_selective_prediction.csv',index=False)

protocol_hash=hashlib.sha256((W/'protocol.json').read_bytes()).hexdigest()
manifest={'protocol_sha256':protocol_hash,'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
          'n_eggs':N,'scenarios':SC,'models':ALL,'python':os.sys.version,'numpy':np.__version__,
          'limits':['Generic illustrative fingerprint, not chemically verified.','Held-out concentration used ONLY in simulator, not in detector.','Nominal mismatch scenarios assume target response coefficient.','Mean measured backgrounds contain residual measurement noise; injected noise is an additional stress.','Repeated adaptation to this dataset means exploratory evidence, not independent external validation.']}
(D/'run_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf8')
print(summary[summary.scenario.isin(['nominal_020','mixed_mismatch','real_unmodified','shuffled_concentration'])].to_string(index=False))
print(pd.DataFrame(coverage).to_string(index=False))
print('COMPLETED',time.time()-t0,flush=True)
