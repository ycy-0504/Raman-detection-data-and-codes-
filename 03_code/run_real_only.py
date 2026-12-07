from pathlib import Path
import os,json,hashlib
os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
import numpy as np
import pandas as pd
W=Path(__file__).resolve().parent; D=W/'processed'; OLD=W.parent/'real_data_baseline_2026-09-16'/'processed'
P=json.loads((W/'real_only_protocol.json').read_text())
T=pd.read_csv(OLD/'master_egg_table_safe.csv'); Z=np.load(OLD/'spectral_fusion_feature_matrices.npz')
X=Z['mean_fusion']; S=Z['single_scan']; y=T.sex.to_numpy(int); b=T.batch.to_numpy(int)
R=np.load(D/'measured_repeats.npz'); rr=R['residuals']; re=R['egg_index']
families=P['families']; records=[]; pred=np.zeros((len(families),len(y))); audit=[]

def ba(yy,pp): return .5*(np.mean(pp[yy==0]==0)+np.mean(pp[yy==1]==1))
def auc(yy,ss):
    pos=ss[yy==1,None]; neg=ss[None,yy==0]
    return float(np.mean((pos>neg)+.5*(pos==neg)))
def cutoff(yy,s):
    u=np.unique(s); tt=np.r_[u[0]-1e-8,(u[1:]+u[:-1])/2,u[-1]+1e-8]
    pp=s[:,None]>=tt; val=.5*(pp[yy==1].mean(0)+(~pp[yy==0]).mean(0))
    good=np.flatnonzero(np.isclose(val,val.max())); return float(tt[good[len(good)//2]])

def design(tr,te,fam):
    raw=S if fam=='single_linear' else X
    mu=raw[tr].mean(0); fit=raw[tr]-mu; val=raw[te]-mu
    if fam.startswith('repeat_noise'):
        select=np.isin(re,tr); owners=re[select]; pool=rr[select]
        ww=np.array([1/np.sum(owners==o) for o in owners]); ww/=ww.sum()
        var=(pool**2*ww[:,None]).sum(0); scale=np.sqrt(np.maximum(var,np.quantile(var,.2)))
        fit=fit/scale; val=val/scale
    if fam=='batch_nuisance_linear':
        means=np.array([fit[b[tr]==bb].mean(0) for bb in np.unique(b[tr])])
        _,sv,V=np.linalg.svd(means,full_matrices=False); ev=sv**2/len(means)
        gain=1-1/np.sqrt(1+P['batch_nuisance_penalty']*ev/max(np.median(np.var(fit,axis=0)),1e-9))
        fit=fit-(fit@V.T*gain)@V; val=val-(val@V.T*gain)@V
    return fit,val

def predict_all(tr,te,fam):
    fit,val=design(tr,te,fam); K=fit@fit.T/fit.shape[1]; Kv=val@fit.T/fit.shape[1]
    widths=P['rbf_width_grid'] if fam.endswith('_rbf') else [None]
    outputs={}; ym=y[tr].mean(); target=y[tr]-ym
    for width in widths:
        if width is None: kk=K; vv=Kv
        else:
            dist=np.maximum(np.diag(K)[:,None]+np.diag(K)[None,:]-2*K,0)
            base=np.median(dist[np.triu_indices_from(dist,1)]); den=max(base*width,1e-9)
            kk=np.exp(-dist/den)
            vd=np.maximum(np.sum(val**2,axis=1)[:,None]/fit.shape[1]+np.diag(K)[None,:]-2*Kv,0)
            vv=np.exp(-vd/den)
        ev,U=np.linalg.eigh(kk); norm=max(float(np.trace(kk)/len(tr)),1e-9)
        for a in P['ridge_grid']:
            coeff=U@((U.T@target)/(np.maximum(ev,0)+a*norm))
            outputs[a,width]=vv@coeff+ym
    return outputs

for held in np.unique(b):
    tr=np.where(b!=held)[0]; te=np.where(b==held)[0]
    for mi,fam in enumerate(families):
        inner={}; iy=[]
        for group in np.array_split(np.unique(b[tr]),3):
            fit=tr[~np.isin(b[tr],group)]; val=tr[np.isin(b[tr],group)]
            assert set(fit).isdisjoint(te) and set(fit).isdisjoint(val)
            for key,ss in predict_all(fit,val,fam).items(): inner.setdefault(key,[]).extend(ss)
            iy.extend(y[val])
        iy=np.asarray(iy); trials=[]
        for key,ss in inner.items():
            ss=np.asarray(ss); cut=cutoff(iy,ss); trials.append((ba(iy,ss>=cut),key,cut))
        value,key,cut=max(trials,key=lambda x:x[0])
        pred[mi,te]=predict_all(tr,te,fam)[key]-cut
        audit.append(dict(held_batch=int(held),model=fam,ridge=key[0],rbf_width=key[1],threshold=cut,inner_ba=value))
    print('real-only fold',held,flush=True)
rng=np.random.default_rng(P['random_seed']); cor=(pred>=0)==y[None,:]; boots=[]
for i in range(2000):
    groups=rng.choice(np.unique(b),8,replace=True); ids=np.concatenate([np.where(b==bb)[0] for bb in groups])
    boots.append(.5*(cor[:,ids][:,y[ids]==0].mean(1)+cor[:,ids][:,y[ids]==1].mean(1)))
boots=np.asarray(boots)
for mi,fam in enumerate(families):
    records.append(dict(model=fam,balanced_accuracy=ba(y,pred[mi]>=0),auc=auc(y,pred[mi]),
                        ba_low=np.quantile(boots[:,mi],.025),ba_high=np.quantile(boots[:,mi],.975),n_eggs=len(y)))
pd.DataFrame(records).to_csv(D/'real_only_metrics.csv',index=False)
pd.DataFrame(audit).to_csv(D/'real_only_nested_selection.csv',index=False)
np.savez_compressed(D/'real_only_oof_predictions.npz',score=pred,y=y,batch=b,models=np.asarray(families),egg_key=T.egg_key.to_numpy(str))
(D/'real_only_manifest.json').write_text(json.dumps({'protocol_sha256':hashlib.sha256((W/'real_only_protocol.json').read_bytes()).hexdigest(),'code_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'concentration_used':False,'synthetic_signal_used':False},indent=2))
print(pd.DataFrame(records).to_string(index=False))
