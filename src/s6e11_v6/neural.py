import copy
import json
import os
from pathlib import Path

import numpy as np
import optuna
import torch
from sklearn.metrics import roc_auc_score
from torch.nn import functional as F

from .core import Paused,atomic_npz,check_budget,dump,logodds
from .models import make_model


def save_weights(path,state):
    torch.save(state,str(path)+'.tmp');os.replace(str(path)+'.tmp',path)


@torch.no_grad()
def predict(model,x,chars,offset,device,batch):
    model.eval();pieces=[]
    for start in range(0,len(x),batch):
        xx=torch.as_tensor(x[start:start+batch],device=device)
        cc=torch.as_tensor(chars[start:start+batch],dtype=torch.long,device=device)
        zz=torch.as_tensor(offset[start:start+batch],device=device)
        with torch.autocast(device_type=device.type,dtype=torch.float16,enabled=device.type=='cuda'):
            p=model(xx,cc,zz)
        p=p.float().sigmoid()
        if p.ndim==2:p=p.mean(1)
        pieces.append(p.cpu().numpy())
    return np.concatenate(pieces)


def train(x,y,chars,offset,params,arch,cfg,path,seed,epochs,valid=None,policy='ema'):
    path=Path(path);path.mkdir(parents=True,exist_ok=True)
    device=torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    torch.set_num_threads(1);torch.manual_seed(seed)
    if device.type=='cuda':torch.cuda.manual_seed_all(seed)
    model=make_model(x.shape[1],params,arch,cfg).to(device)
    ema=copy.deepcopy(model).eval()
    optimizer=torch.optim.AdamW(model.parameters(),lr=params['lr'],weight_decay=params['weight_decay'])
    scaler=torch.amp.GradScaler('cuda',enabled=device.type=='cuda')
    state=dict(epoch=0,batch=0,best_epoch=0,best_auc=-1.,best_policy=policy,stale=0,history=[],done=False)
    last=path/'last.pt'
    if last.exists():
        saved=torch.load(last,map_location=device,weights_only=False)
        assert saved['params']==params and saved['epochs']==epochs and saved['seed']==seed
        assert saved['shape']==list(x.shape) and saved['arch']==arch
        model.load_state_dict(saved['model']);ema.load_state_dict(saved['ema'])
        optimizer.load_state_dict(saved['optimizer']);scaler.load_state_dict(saved['scaler'])
        state=saved['state'];torch.set_rng_state(saved['rng'].cpu())
        if device.type=='cuda':torch.cuda.set_rng_state(saved['cuda_rng'].cpu())
    elif valid is not None:
        # Epoch zero is an explicit baseline. Never claim deterioration as an improvement.
        baseline=roc_auc_score(valid[1],valid[3]);state['best_auc']=float(baseline)
        save_weights(path/'best.pt',model.state_dict())

    def checkpoint():
        save_weights(last,dict(model=model.state_dict(),ema=ema.state_dict(),optimizer=optimizer.state_dict(),
                     scaler=scaler.state_dict(),state=copy.deepcopy(state),params=params,epochs=epochs,
                     seed=seed,shape=list(x.shape),arch=arch,rng=torch.get_rng_state(),
                     cuda_rng=torch.cuda.get_rng_state() if device.type=='cuda' else None))

    try:
        while state['epoch']<epochs and not state['done']:
            epoch=state['epoch'];order=np.random.default_rng(seed+epoch*1009).permutation(len(y))
            model.train();batch=cfg['batch'];steps=(len(y)+batch-1)//batch
            for k in range(state['batch'],steps):
                check_budget();ix=order[k*batch:(k+1)*batch]
                xx=torch.as_tensor(x[ix],device=device);cc=torch.as_tensor(chars[ix],dtype=torch.long,device=device)
                yy=torch.as_tensor(y[ix],dtype=torch.float32,device=device);zz=torch.as_tensor(offset[ix],device=device)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type,dtype=torch.float16,enabled=device.type=='cuda'):
                    score=model(xx,cc,zz)
                    target=yy if score.ndim==1 else yy[:,None].expand_as(score)
                    loss=F.binary_cross_entropy_with_logits(score.float(),target)
                scaler.scale(loss).backward();scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(),2.)
                scaler.step(optimizer);scaler.update()
                with torch.no_grad():
                    for dest,src in zip(ema.parameters(),model.parameters()):dest.lerp_(src,.01)
                state['batch']=k+1
                if state['batch']%cfg['checkpoint_steps']==0:checkpoint()
            state['epoch']+=1;state['batch']=0
            if valid is not None:
                vx,vy,vc,vz=valid
                candidates={name:float(roc_auc_score(vy,predict(net,vx,vc,vz,device,cfg['predict_batch'])))
                            for name,net in [('raw',model),('ema',ema)]}
                name=max(candidates,key=candidates.get);auc=candidates[name]
                state['history'].append(dict(epoch=state['epoch'],raw_auc=candidates['raw'],ema_auc=candidates['ema']))
                # Record the best from epoch 1; minimum epochs only controls stopping.
                if auc>state['best_auc']+1e-6:
                    state.update(best_auc=auc,best_epoch=state['epoch'],best_policy=name,stale=0)
                    save_weights(path/'best.pt',(ema if name=='ema' else model).state_dict())
                else:state['stale']+=1
                if state['epoch']>=cfg['nn_min_epochs'] and state['stale']>=cfg['nn_patience']:state['done']=True
                print(arch,path.name,'epoch',state['epoch'],'AUC',round(auc,8),'best',state['best_epoch'],flush=True)
            checkpoint()
        state['done']=True;checkpoint()
    except Paused:
        checkpoint();raise
    if valid is not None:model.load_state_dict(torch.load(path/'best.pt',map_location=device,weights_only=True))
    elif policy=='ema':model.load_state_dict(ema.state_dict())
    dump(path/'metrics.json',state)
    return model,state


def run(out,arch,cfg):
    out=Path(out);root=out/arch;root.mkdir(exist_ok=True)
    chars=np.load(out/'chars.npy',mmap_mode='r')
    study=None
    if not (root/'chosen.json').exists():
        storage=optuna.storages.RDBStorage('sqlite:///'+str((root/'study.db').resolve()).replace('\\','/'))
        study=optuna.create_study(study_name=arch,direction='maximize',storage=storage,
            sampler=optuna.samplers.TPESampler(seed=cfg['seed']),load_if_exists=True)
    if study is not None and not study.trials:
        start=dict(width=64 if cfg['smoke'] else 256,dropout=.2,lr=.0003,weight_decay=.001)
        if arch=='tabm':start['blocks']=2 if cfg['smoke'] else 3
        else:start['channels']=8 if cfg['smoke'] else 24
        study.enqueue_trial(start)
    if not (root/'chosen.json').exists():
        a=np.load(out/'design/inner_train.npz');b=np.load(out/'design/inner_valid.npz')
        x,y,z,ids=a['x'],a['y'],a['offset'],a['ids'];vx,vy,vz,vi=b['x'],b['y'],b['offset'],b['ids']
        pending=root/'pending.json'
        while len([t for t in study.trials if t.state==optuna.trial.TrialState.COMPLETE])<cfg['nn_trials']:
            check_budget()
            if pending.exists():d=json.loads(pending.read_text());number,params=d['number'],d['params']
            else:
                trial=study.ask();number=trial.number
                params=dict(width=trial.suggest_categorical('width',[64,128] if cfg['smoke'] else [128,256,512]),
                    dropout=trial.suggest_float('dropout',.05,.4),lr=trial.suggest_float('lr',1e-4,.002,log=True),
                    weight_decay=trial.suggest_float('weight_decay',1e-5,.02,log=True))
                if arch=='tabm':params['blocks']=trial.suggest_int('blocks',2,2 if cfg['smoke'] else 4)
                else:params['channels']=trial.suggest_categorical('channels',[8] if cfg['smoke'] else [16,24,32])
                dump(pending,dict(number=number,params=params))
            if study.trials[number].state==optuna.trial.TrialState.COMPLETE:pending.unlink();continue
            model,state=train(x,y,chars[ids],z,params,arch,cfg,root/f'trial_{number:03d}',cfg['seed'],
                              cfg['nn_epochs'],valid=(vx,vy,chars[vi],vz))
            del model
            study.tell(number,state['best_auc']);pending.unlink()
            for name in ['last.pt','best.pt']:(root/f'trial_{number:03d}'/name).unlink(missing_ok=True)
        best=study.best_trial;state=json.loads((root/f'trial_{best.number:03d}/metrics.json').read_text())
        dump(root/'chosen.json',dict(params=best.params,epochs=state['best_epoch'],policy=state['best_policy'],
              inner_auc=best.value,baseline_auc=float(roc_auc_score(vy,vz)),
              status='ACTIVE' if state['best_epoch']>0 else 'NO_INNER_GAIN'))
        storage.remove_session();storage.engine.dispose()
    chosen=json.loads((root/'chosen.json').read_text())
    if chosen['status']!='ACTIVE':
        dump(root/'status.json',dict(status='SKIPPED',reason='No INNER improvement over GLM from epoch zero'));return
    for stage,roles in [('fit',['select','audit']),('full',['test'])]:
        target=root/f'{stage}_predictions.npz'
        if target.exists():continue
        a=np.load(out/f'design/{stage}_train.npz');apps=[np.load(out/f'design/{stage}_{r}.npz') for r in roles]
        x,y,z,ix=a['x'],a['y'],a['offset'],a['ids']
        vx=np.concatenate([d['x'] for d in apps]);vz=np.concatenate([d['offset'] for d in apps]);vi=np.concatenate([d['ids'] for d in apps])
        pred=[]
        for bag in cfg['bags']:
            check_budget();path=root/f'{stage}_b{bag}.npz'
            if not path.exists():
                model,_=train(x,y,chars[ix],z,chosen['params'],arch,cfg,root/f'{stage}_b{bag}',
                              bag,chosen['epochs'],policy=chosen['policy'])
                score=predict(model,vx,chars[vi],vz,next(model.parameters()).device,cfg['predict_batch'])
                if stage=='full':save_weights(root/f'model_b{bag}.pt',model.state_dict())
                atomic_npz(path,p=score);del model
                (root/f'{stage}_b{bag}'/'last.pt').unlink(missing_ok=True)
            pred.append(np.load(path)['p'])
        atomic_npz(target,score=logodds(np.mean(pred,axis=0)),ids=vi)
    dump(root/'status.json',dict(status='COMPLETE',no_llm=True))
