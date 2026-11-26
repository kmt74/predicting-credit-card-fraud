"""Independent tabular runner: inner experiments -> FIT OOF -> held-out -> full refit."""
import argparse,gc,importlib.metadata,json,os,shutil,subprocess,sys,time,traceback
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit,logit
from sklearn.metrics import roc_auc_score,average_precision_score,log_loss
from .common import Paused,check,dump,load,sha,signature,save_npz,read_npz
from .data import read_data,splits,view,find_root,ROLE_FILES


def metric(y,p):
    return dict(auc=float(roc_auc_score(y,p)),ap=float(average_precision_score(y,p)),
        logloss=float(log_loss(y,np.clip(p,1e-7,1-1e-7),labels=[0,1])))


def worker(family,cfg):
    frame,y,ids,sample,groups,roles,contract=read_data(cfg);out=Path(cfg['out']);root=out/family;root.mkdir(exist_ok=True)
    foundation=family in ['tabicl','tabh2o']
    if foundation:
        from .foundation import LocalFoundation,infer,candidates
        backend=LocalFoundation(family,cfg);views={}
        def fit(train,apply,p,epochs,seed,folder,valid=False):
            name=p['view']
            if name not in views:views[name]=view(frame,name=='precision')
            return infer(backend,views[name],y,train,apply,p,seed,cfg,folder)
    else:
        from .neural import train,candidates as neural_candidates
        prepared=view(frame,True)
        def fit(a,b,p,epochs,seed,folder,valid=False):
            return train(family,prepared,y,a,b,p,epochs,seed,cfg,folder,y[b] if valid else None)
    fit_ix=roles['fit'];inner_a,inner_b=splits(fit_ix,y,groups,5 if not cfg['smoke'] else 2,cfg['seed']+17)[0]
    inner_train,inner_valid=fit_ix[inner_a],fit_ix[inner_b];chosen_path=root/'chosen.json'
    if chosen_path.exists():chosen=load(chosen_path)
    else:
        records=[];options=candidates(cfg) if foundation else neural_candidates(family,cfg)
        for j,p in enumerate(options):
            check(cfg);folder=root/'search'/f'trial_{j}'
            try:
                score,record=fit(inner_train,inner_valid,p,cfg['epochs'],cfg['seed'],folder,True)
                row=dict(params=p,epochs=record.get('best_epoch'),metrics=metric(y[inner_valid],score),trial=j,status='COMPLETE')
                records.append(row);print(family,'SEARCH',row,flush=True)
            except Paused:raise
            except Exception as e:
                records.append(dict(params=p,trial=j,status='FAILED',error=repr(e)));print('TRIAL FAILED',family,repr(e),flush=True)
            dump(root/'search/results.json',records)
        successful=[r for r in records if r['status']=='COMPLETE']
        if not successful:raise RuntimeError(f'All {family} trials failed; read {root}/search/results.json')
        chosen=max(successful,key=lambda r:r['metrics']['auc']);chosen['selection_scope']='Inner FIT only; SELECT/AUDIT labels excluded'
        dump(chosen_path,chosen)
        # Search histories and predictions are enough for replay; discard redundant search weights.
        if not foundation:
            for p in (root/'search').glob('trial_*/*.pt'):p.unlink()
    params=chosen['params'];epochs=chosen.get('epochs') or 1
    oof=np.full(len(fit_ix),np.nan);fold_predictions=[];apply=np.r_[roles['select'],roles['audit'],roles['test']]
    fold_map=np.full(len(y),-1,int);lineage=[]
    for k,(a,b) in enumerate(splits(fit_ix,y,groups,cfg['folds'],cfg['seed']+51)):
        check(cfg);external=np.r_[fit_ix[b],apply];parts=[]
        for seed in cfg['seeds']:
            score,record=fit(fit_ix[a],external,params,epochs,seed,root/'crossfit'/f'fold_{k}'/f'seed_{seed}')
            parts.append(score)
        pred=np.mean(parts,axis=0);oof[b]=pred[:len(b)];fold_predictions.append(pred[len(b):]);fold_map[fit_ix[b]]=k
        lineage.append(dict(fold=k,train_hash=signature(fit_ix[a].tolist()),valid_hash=signature(fit_ix[b].tolist()),
            train_groups=signature(groups[fit_ix[a]].tolist()),valid_groups=signature(groups[fit_ix[b]].tolist())))
    assert np.isfinite(oof).all();parts=[]
    for seed in cfg['seeds']:
        score,record=fit(fit_ix,apply,params,epochs,seed,root/'fit_refit'/f'seed_{seed}');parts.append(score)
    held=np.mean(parts,axis=0);nS=len(roles['select']);nA=len(roles['audit']);test_parts=[]
    for seed in cfg['seeds']:
        score,record=fit(roles['full'],roles['test'],params,epochs,seed,root/'full_refit'/f'seed_{seed}');test_parts.append(score)
    final=np.mean(test_parts,axis=0);fold=np.mean(fold_predictions,axis=0)
    save_npz(root/'bank.npz',fit_ids=ids[fit_ix],oof=oof,select_ids=ids[roles['select']],select=held[:nS],
        audit_ids=ids[roles['audit']],audit=held[nS:nS+nA],test_ids=sample.id.to_numpy(),test=final,
        test_fit=held[nS+nA:],test_fold=fold[nS+nA:])
    dump(root/'lineage.json',dict(folds=lineage,role_hash=contract['role_hash'],
        oof_caveat='FIT OOF conditional on params/epochs selected with inner FIT. Not nested HPO. Do not treat as unbiased pipeline CV.',
        heldout='SELECT/AUDIT excluded from tuning, encoding, context and fitting until final full refit',
        full_refit='All training rows for scratch models; all training rows form the eligible context pool for foundation models',
        foundation_finetune=False,gradient_training_from_scratch=not foundation))
    pd.DataFrame(dict(id=ids,fold=fold_map)).to_csv(root/'fold_map.csv',index=False)
    dump(root/'status.json',dict(status='COMPLETE',family=family,bank_sha256=sha(root/'bank.npz'),smoke=cfg['smoke']))


def combine(score,recipe):
    z=score[:,recipe['indices']]
    if recipe['kind']=='probability':return z.mean(1)
    if recipe['kind']=='logit':return expit(logit(np.clip(z,1e-7,1-1e-7)).mean(1))
    return z[:,0]


def aggregate(cfg):
    out=Path(cfg['out']);frame,y,ids,sample,groups,roles,contract=read_data(cfg)
    names=cfg['families'];banks=[read_npz(out/n/'bank.npz') for n in names]
    for b in banks:
        assert np.array_equal(b['select_ids'],ids[roles['select']]) and np.array_equal(b['audit_ids'],ids[roles['audit']])
        assert np.array_equal(b['test_ids'],sample.id.to_numpy())
    S=np.column_stack([b['select'] for b in banks]);A=np.column_stack([b['audit'] for b in banks]);T=np.column_stack([b['test'] for b in banks])
    recipes=[dict(kind='single',indices=[j]) for j in range(len(names))]
    for kind in ['probability','logit']:
        recipes.append(dict(kind=kind,indices=list(range(len(names)))))
        for a in range(len(names)):
            for b in range(a+1,len(names)):recipes.append(dict(kind=kind,indices=[a,b]))
    candidates=[dict(recipe=r,metrics=metric(y[roles['select']],combine(S,r))) for r in recipes]
    chosen=max(candidates,key=lambda r:r['metrics']['auc']);dump(out/'frozen_tabular_blend.json',dict(**chosen,
        names=names,scope='Chosen on SELECT; freeze precedes reading AUDIT metrics; historical AUDIT is reused development',
        role_hash=contract['role_hash'],smoke=cfg['smoke']))
    # Only report AUDIT after persisting the selection. Never switch recipe using these metrics.
    report=dict(select_candidates=candidates,audit=metric(y[roles['audit']],combine(A,chosen['recipe'])),
        standalone={n:dict(select=metric(y[roles['select']],S[:,j]),audit=metric(y[roles['audit']],A[:,j])) for j,n in enumerate(names)},
        public_auc=None,correlation_select=np.corrcoef(S.T).tolist() if len(names)>1 else [[1.]])
    dump(out/'evaluation.json',report)
    for role in ['fit','select','audit']:
        ix=roles[role];d=pd.DataFrame(dict(id=ids[ix],is_fraud=y[ix]))
        for n,b in zip(names,banks):
            values=b['oof'] if role=='fit' else b[role]
            expected=b['fit_ids'] if role=='fit' else b[role+'_ids'];assert np.array_equal(d.id,expected)
            d[n]=values
        d.to_csv(out/('oof_fit_tabular.csv' if role=='fit' else role+'_predictions_tabular.csv'),index=False,float_format='%.17g')
    testbank=pd.DataFrame(dict(id=sample.id))
    for j,(n,b) in enumerate(zip(names,banks)):
        testbank[n]=b['test']
        for suffix,key in [('', 'test'),('_fit_reference','test_fit'),('_fold_reference','test_fold')]:
            d=sample.copy();d[TARGET]=b[key];d.to_csv(out/f'submission_{n}{suffix}.csv',index=False,float_format='%.17g')
    testbank.to_csv(out/'test_predictions_tabular.csv',index=False,float_format='%.17g')
    d=sample.copy();d[TARGET]=combine(T,chosen['recipe']);d.to_csv(out/'submission_tabular.csv',index=False,float_format='%.17g')
    exports=[]
    for p in out.glob('submission*.csv'):
        d=pd.read_csv(p,float_precision='round_trip');assert np.array_equal(d.id,sample.id) and d[TARGET].between(0,1).all()
        exports.append(dict(file=p.name,sha256=sha(p),rows=len(d)))
    dump(out/'BLEND_CONTRACT.json',dict(role_hash=contract['role_hash'],role_source=contract['role_source'],
        join_key='id',heldout_files=['select_predictions_tabular.csv','audit_predictions_tabular.csv'],
        tuning_rule='Tune tree/tabular weights on common SELECT only; freeze, then inspect AUDIT',
        invalid='Never blend OOF vectors by row position or mismatch fold/role provenance; prediction-only submission CSV cannot train a stack',
        inference_shift='Held-out scores use FIT-only models; *_fit_reference matches that training regime; main CSV uses full-data refit/context pool',
        source_no_llm=True,foundation_weights_are_tabular=True))
    dump(out/'submission_manifest.json',dict(files=exports,smoke=cfg['smoke'],public_auc=None))


TARGET='is_fraud'


def run(cfg):
    import torch
    out=Path(cfg['out']);out.mkdir(parents=True,exist_ok=True)
    if cfg.get('resume_from') and not (out/'RUN_CONTRACT.json').exists():
        old=Path(cfg['resume_from']).resolve();assert old!=out.resolve() and (old/'RUN_CONTRACT.json').exists()
        shutil.copytree(old,out,dirs_exist_ok=True)
    frame,y,ids,sample,groups,roles,data_contract=read_data(cfg)
    row=pd.DataFrame(dict(id=ids,role=''))
    for name in ['fit','select','audit']:row.loc[roles[name],'role']=name
    row.to_csv(out/'role_map.csv',index=False)
    packages=['numpy','pandas','scikit-learn','scipy','torch','joblib','tabm','rtdl-num-embeddings']
    if 'tabicl' in cfg['families']:packages+=['tabicl']
    if 'tabh2o' in cfg['families']:packages+=['h2ofm']
    excluded={'out','competition_root','baseline_root','tabicl_checkpoint','tabh2o_dir','session_hours','resume_from'}
    weights={}
    if 'tabicl' in cfg['families']:weights['tabicl']=sha(cfg['tabicl_checkpoint'])
    if 'tabh2o' in cfg['families']:weights['tabh2o']={n:sha(Path(cfg['tabh2o_dir'])/n) for n in ['config.json','model.safetensors']}
    record=dict(config={k:v for k,v in cfg.items() if k not in excluded},data=data_contract,weights=weights,
        source={p.name:sha(p) for p in Path(__file__).parent.glob('*.py')},
        versions={n:importlib.metadata.version(n) for n in packages},python=list(sys.version_info[:2]))
    contract=out/'RUN_CONTRACT.json'
    if contract.exists():assert load(contract)==record,'Changed input/config/source/packages/weights. Use same release to resume or a new OUT.'
    else:dump(contract,record)
    dump(out/'worker_config.json',cfg);check(cfg);del frame;gc.collect()
    visible=torch.cuda.device_count();slots=min(2,visible) if visible else 1
    dump(out/'hardware.json',dict(cuda=torch.cuda.is_available(),gpus=[torch.cuda.get_device_name(i) for i in range(visible)],
        slots=slots,policy='Independent family processes; no DDP or merged 32GB VRAM',local_inference_only=True))
    pending=list(cfg['families']);active=[];results={};last_print=0.;logs=out/'logs';logs.mkdir(exist_ok=True)
    while pending or active:
        while pending and len(active)<slots:
            name=pending.pop(0);used={r['slot'] for r in active};slot=next(s for s in range(slots) if s not in used)
            env=dict(os.environ);env['OMP_NUM_THREADS']=str(cfg['threads']);env['MKL_NUM_THREADS']=str(cfg['threads'])
            if visible:env['CUDA_VISIBLE_DEVICES']=str(slot)
            stream=(logs/(name+'.log')).open('a',encoding='utf-8')
            proc=subprocess.Popen([sys.executable,'-u','-m','s6e11_tabular.run','--config',str(out/'worker_config.json'),'--worker',name],
                env=env,stdout=stream,stderr=subprocess.STDOUT)
            active.append(dict(name=name,slot=slot,process=proc,stream=stream));print('START',name,'slot',slot,flush=True)
        for task in active[:]:
            code=task['process'].poll()
            if code is None:continue
            task['stream'].close();active.remove(task);results[task['name']]=code
            print('FINISHED',task['name'],'exit',code,flush=True)
            if code:
                print('\n'.join((logs/(task['name']+'.log')).read_text(encoding='utf-8').splitlines()[-18:]),flush=True)
        if time.time()-last_print>45:
            print('ACTIVE',[r['name'] for r in active],'free GiB',round(shutil.disk_usage(out).free/2**30,2),flush=True);last_print=time.time()
        if active:time.sleep(2)
    if all(v==0 for v in results.values()):aggregate(cfg);status='COMPLETE';code=0
    elif all(v in [0,75] for v in results.values()):status='PAUSED';code=75
    else:status='ERROR';code=1
    dump(out/'status.json',dict(status=status,families=results,smoke=cfg['smoke'],public_auc=None))
    return code


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--config',required=True);parser.add_argument('--worker');args=parser.parse_args()
    cfg=load(args.config);Path(cfg['out']).mkdir(parents=True,exist_ok=True)
    if 'TABULAR_DEADLINE' not in os.environ:os.environ['TABULAR_DEADLINE']=str(time.time()+max(0,cfg['session_hours']*3600-120))
    try:
        if args.worker:worker(args.worker,cfg);return 0
        return run(cfg)
    except Paused as e:
        dump(Path(cfg['out'])/(args.worker or '')/'status.json',dict(status='PAUSED',reason=str(e),smoke=cfg['smoke']));print(e,flush=True);return 75
    except Exception:
        error=traceback.format_exc();print(error,flush=True)
        dump(Path(cfg['out'])/(args.worker or '')/'status.json',dict(status='ERROR',error=error,smoke=cfg['smoke']));return 1


if __name__=='__main__':raise SystemExit(main())
