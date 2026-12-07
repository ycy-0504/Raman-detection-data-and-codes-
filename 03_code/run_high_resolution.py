"""One pre-specified higher-resolution baseline; preserve all archived v5 results."""
from pathlib import Path
import os,json,time,hashlib
os.environ['OPENBLAS_NUM_THREADS']='2'
os.environ['OMP_NUM_THREADS']='2'
import numpy as np
import pandas as pd
W=Path(__file__).parent
source=W.parent/'run_physics_residual_cnn_v5_numpy.py'
ns={'__file__':str(source),'__name__':'archived_baseline_functions'}
exec(compile(source.read_text(encoding='utf-8').split('print("gradient_check"')[0],str(source),'exec'),ns)
axis=ns['axis']; N=ns['N']; y=ns['y']; b=ns['b']; batches=ns['batches']; SC=ns['SC']; MC=ns['MC']; SEED=ns['SEED']
model='parameter_matched_full_cnn'
L=291
edges=np.linspace(axis.min(),axis.max(),6)
targets=[np.linspace(edges[j],edges[j+1],L) for j in range(5)]
def encode(ctx,xx,model):
    scale=max(float(np.sqrt(np.mean(ctx['scale_axis']**2))),1e-6)
    normalized=(xx-ctx['mu'])/scale
    channels=[ns['interp_rows'](normalized,t) for t in targets]
    return np.clip(np.stack(channels,axis=-2),-8,8).reshape(-1,5,L).astype(np.float32)
def physical_inputs(xenc,score,model):return np.zeros((len(xenc),0),np.float32)
ns['encode']=encode;ns['physical_inputs']=physical_inputs
out=W/'high_resolution';out.mkdir(exist_ok=True)
manifest={'model':'high_resolution_full_cnn','points_per_channel':L,'total_input_points':5*L,'parameters':ns['parameter_count'](ns['init_params'](np.random.default_rng(1),model)),'design':'Only full-range interpolation resolution changes from 31 to 291 points per segment. No tuning after evaluation. Same source functions, folds, augmentation, seeds, optimizer and five-seed logit ensemble.','training':ns['P']['training'],'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest()}
(out/'protocol.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
arch=np.load(W.parent/'processed/cnn_v5_oof_predictions.npz')
scores=np.zeros((len(SC),MC,N),np.float32)
t0=time.time();audits=[]
for outer,held in enumerate(batches):
    fold_path=out/f'fold_{held}.npz'
    train_idx=np.where(b!=held)[0];test_idx=np.where(b==held)[0]
    if fold_path.exists():
        z=np.load(fold_path);scores[:,:,test_idx]=z['scores'];continue
    ctx=ns['fit_context'](train_idx)
    SEL=ns['SEL'];ridge=float(SEL[(SEL.held_batch==held)&(SEL.model=='shape_constrained')].ridge.iloc[0])
    decoys,_,_,_=ns['select_decoys'](ctx,ridge)
    weight=ns['specificity_filter'](ctx,ridge,decoys[:4])
    cut=ns['fit_detector_cut'](ctx,train_idx,weight,SEED+outer*1000+71,decoys)
    train=ns['training_set'](ctx,train_idx,weight,cut,SEED+outer*1000,model,decoys)
    fitted=[];saved={}
    for seed_index in range(5):
        params=ns['train_once'](*train,SEED+outer*1000+seed_index,model)
        fitted.append(params)
        for key,value in params.items():saved[f'seed_{seed_index}_{key}']=value
        print(f'fold {held} seed {seed_index+1}/5 elapsed {time.time()-t0:.1f}s',flush=True)
    for si,scenario in enumerate(SC):
        xx,_=ns['make_scene'](ctx,test_idx,scenario,MC,np.random.default_rng(ns['BASE']['random_seed']+50000+outer*100+si),decoys)
        filter_score=ns['detector_score'](ctx,xx,weight,cut).reshape(MC,len(test_idx))
        assert np.allclose(filter_score,arch['filter_scores'][si][:,test_idx],atol=1e-5),scenario
        enc=encode(ctx,xx,model)
        outputs=[]
        for params in fitted:
            # Chunk only evaluation to bound memory; identical network arithmetic.
            output=[]
            for start in range(0,len(enc),256):
                part=enc[start:start+256]
                output.append(ns['forward'](params,part,np.zeros((len(part),0),np.float32))[0])
            outputs.append(np.concatenate(output))
        scores[si][:,test_idx]=np.mean(outputs,axis=0).reshape(MC,len(test_idx))
    np.savez_compressed(fold_path,scores=scores[:,:,test_idx],test_indices=test_idx,**saved)
    audits.append({'held_batch':int(held),'training_eggs':len(train_idx),'test_eggs':len(test_idx),'training_rows':len(train[0])})
np.savez_compressed(out/'oof_predictions.npz',scores=scores,scenarios=np.asarray(SC),y=y,batch=b)
metrics=[]
for si,scenario in enumerate(SC):
    values=np.array([ns['ba'](y,v>=0) for v in scores[si]])
    metrics.append({'model':'high_resolution_full_cnn','scenario':scenario,'balanced_accuracy':values.mean(),'mc_sd':values.std(),'auc':np.mean([ns['auc'](y,v) for v in scores[si]])})
for name,indices in [('calibration_decoy_mean',[SC.index(f'decoy_calibration_{j}') for j in range(1,5)]),('heldout_decoy_mean',[SC.index(f'decoy_heldout_{j}') for j in range(1,3)])]:
    values=np.array([[ns['ba'](y,v>=0) for v in scores[si]] for si in indices]).mean(0)
    metrics.append({'model':'high_resolution_full_cnn','scenario':name,'balanced_accuracy':values.mean(),'mc_sd':values.std()})
pd.DataFrame(metrics).to_csv(out/'metrics.csv',index=False)
hy=arch['scores'][list(arch['models']).index('physics_residual_cnn'),SC.index('nominal_020')]
correct=np.array([((scores[SC.index('nominal_020')]>=0)==y).mean(0),((hy>=0)==y).mean(0)])
rng=np.random.default_rng(SEED+90000);bs=[]
for _ in range(5000):
    ids=np.concatenate([np.where(b==bb)[0] for bb in rng.choice(batches,len(batches),replace=True)])
    yy=y[ids]
    bs.append(.5*(correct[:,ids][:,yy==0].mean(1)+correct[:,ids][:,yy==1].mean(1)))
bs=np.asarray(bs);delta=bs[:,1]-bs[:,0]
pd.DataFrame([{'model':'high_resolution_full_cnn','ba_low':np.quantile(bs[:,0],.025),'ba_high':np.quantile(bs[:,0],.975),'hybrid_minus_model_low':np.quantile(delta,.025),'hybrid_minus_model_high':np.quantile(delta,.975)}]).to_csv(out/'bootstrap.csv',index=False)
pd.DataFrame([{'held_batch':int(bb),'balanced_accuracy':np.mean([ns['ba'](y[b==bb],v[b==bb]>=0) for v in scores[SC.index('nominal_020')]])} for bb in batches]).to_csv(out/'batch_metrics.csv',index=False)
manifest['seconds']=time.time()-t0;manifest['all_scenario_filter_scores_match_archive']=True
(out/'completion.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
print(pd.DataFrame(metrics).to_string(index=False),flush=True)
print('COMPLETE',time.time()-t0,flush=True)
