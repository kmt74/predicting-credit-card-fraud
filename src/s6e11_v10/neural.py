"""Official TabM with training-only PLE on new crossfit encodings, from random init."""
import hashlib,math,os,warnings
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from sklearn.metrics import roc_auc_score
from .core import Paused,check,dump,signature
from .trace import event


def model_for(a,p):
    from tabm import TabM
    from rtdl_num_embeddings import PiecewiseLinearEmbeddings
    bins=[]
    for col in a.T:
        # Uniqueness must be checked AFTER float32 conversion. Very narrow bins
        # also amplify held-out values far outside the training distribution.
        values=np.unique(np.quantile(col,np.linspace(0,1,17)).astype('float32'))
        gap=max(1e-4,1e-5*float(values[-1]-values[0]));kept=[values[0]]
        for v in values[1:]:
            if float(v-kept[-1])>=gap:kept.append(v)
        if len(kept)<2:
            center=float(values[0]);width=max(1.,abs(center)*np.finfo(np.float32).eps*8)
            values=np.array([center-width,center+width],dtype='float32')
        else:
            kept[-1]=values[-1];values=np.array(kept,dtype='float32')
        bins.append(torch.tensor(values))
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore',message=r'The .*feature has just two bin edges.*',category=UserWarning)
        emb=PiecewiseLinearEmbeddings(bins,p['embedding'],activation=True,version='B')
    model=TabM.make(n_num_features=a.shape[1],num_embeddings=emb,d_out=1,k=p['members'],
        n_blocks=p['blocks'],d_block=p['width'],dropout=p['dropout'])
    model._v10_bins=bins
    model.register_buffer('_v10_lower',torch.tensor([float(v[0]) for v in bins]))
    model.register_buffer('_v10_upper',torch.tensor([float(v[-1]) for v in bins]))
    return model


def forward(model,x):
    # T4 fp16 autocast can overflow on PLE extrapolation even with finite weights.
    # Bound each feature using training-only bin edges; never replace bad scores.
    with torch.autocast(device_type=x.device.type,enabled=False):
        x=torch.maximum(torch.minimum(x.float(),model._v10_upper),model._v10_lower)
        return model(x).squeeze(-1).float()


def save(path,value):
    tmp=Path(str(path)+'.tmp');torch.save(value,tmp);os.replace(tmp,path)


@torch.no_grad()
def predict(model,x,device,batch):
    model.eval();parts=[]
    for start in range(0,len(x),batch):
        a=torch.as_tensor(x[start:start+batch],device=device)
        if not torch.isfinite(a).all():raise FloatingPointError('TabM inference input is nonfinite')
        pred=forward(model,a)
        if not torch.isfinite(pred).all():raise FloatingPointError('TabM inference logits are nonfinite in bounded float32 forward')
        p=pred.double().sigmoid().mean(1).cpu().numpy();p=np.clip(p,1e-15,1-1e-15)
        parts.append(np.log(p)-np.log1p(-p))
    return np.concatenate(parts)


def train(a,y,b,yv,p,seed,epochs,cfg,folder,device):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True);device=torch.device(device)
    torch.set_num_threads(cfg['threads']);torch.manual_seed(seed)
    if device.type=='cuda':torch.cuda.manual_seed_all(seed)
    for name,data in [('training',a),('apply',b)]:
        if data.ndim!=2 or not np.isfinite(data).all():raise FloatingPointError('TabM '+name+' design must be a finite 2D array')
    model=model_for(a,p).to(device)
    low=model._v10_lower.cpu().numpy();high=model._v10_upper.cpu().numpy()
    def outside(x):return sum(int(((x[k:k+4096]<low)|(x[k:k+4096]>high)).sum()) for k in range(0,len(x),4096))
    numerics=dict(revision='fp32-bounded-ple-v1',precision='float32',AMP=False,training_bin_clipping=True,
        training_shape=list(a.shape),apply_shape=list(b.shape),training_max_abs=float(np.max(abs(a))),apply_max_abs=float(np.max(abs(b))),
        training_values_outside_bins=outside(a),apply_values_outside_bins=outside(b),two_edge_features=sum(len(v)==2 for v in model._v10_bins))
    dump(folder/'neural_numerics.json',numerics);event('NEURAL_NUMERICS',**numerics)
    with torch.no_grad():model.output.bias.fill_(float(np.log(y.mean()/(1-y.mean()))))
    opt=torch.optim.AdamW(model.parameters(),lr=p['nn_lr'],weight_decay=p['weight_decay'])
    last=folder/'neural_last.pt';best=folder/'neural_best.pt'
    state=dict(epoch=0,batch=0,best_epoch=0,best_auc=-1.,stale=0,history=[])
    sig=signature(dict(numerics='fp32-bounded-ple-v1',shape=a.shape,params=p,seed=seed,epochs=epochs,valid=yv is not None,
        training=hashlib.sha256(memoryview(np.ascontiguousarray(a)).cast('B')).hexdigest(),
        labels=hashlib.sha256(y.tobytes()).hexdigest()))
    if last.exists():
        d=torch.load(last,map_location=device,weights_only=False);assert d['signature']==sig
        model.load_state_dict(d['model']);opt.load_state_dict(d['optimizer']);state=d['state']
        torch.set_rng_state(d['rng'].cpu())
        if device.type=='cuda':torch.cuda.set_rng_state(d['cuda_rng'].cpu(),device=device)
    def checkpoint():
        save(last,dict(signature=sig,model=model.state_dict(),optimizer=opt.state_dict(),state=state,
            rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(device=device) if device.type=='cuda' else None))
    try:
        while state['epoch']<epochs and not (yv is not None and state['stale']>=cfg['neural_patience']):
            check(cfg);epoch=state['epoch'];order=np.random.default_rng(seed+epoch*1009).permutation(len(y));model.train()
            lr=p['nn_lr']*(.1+.9*(1+math.cos(math.pi*epoch/max(1,cfg['epochs'])))/2)
            for group in opt.param_groups:group['lr']=lr
            steps=(len(y)+cfg['batch']-1)//cfg['batch'];loss_sum=0.
            for k in range(state['batch'],steps):
                if k%50==0:check(cfg)
                ix=order[k*cfg['batch']:(k+1)*cfg['batch']]
                x=torch.as_tensor(a[ix],device=device);target=torch.as_tensor(y[ix],dtype=torch.float32,device=device)
                opt.zero_grad(set_to_none=True)
                logits=forward(model,x);loss=F.binary_cross_entropy_with_logits(logits,target[:,None].expand_as(logits))
                if not torch.isfinite(loss):raise FloatingPointError('TabM nonfinite loss')
                loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                opt.step();state['batch']=k+1;loss_sum+=float(loss.detach())
                if (k+1)%200==0:checkpoint()
            state['epoch']+=1;state['batch']=0;record=dict(epoch=state['epoch'],loss=loss_sum/max(1,steps))
            if yv is not None:
                score=predict(model,b,device,cfg['batch']*2);value=float(roc_auc_score(yv,score));record['auc']=value
                if value>state['best_auc']+1e-6:
                    state.update(best_auc=value,best_epoch=state['epoch'],stale=0);save(best,model.state_dict())
                else:state['stale']+=1
            state['history'].append(record);checkpoint();dump(folder/'neural_history.json',state['history']);event('NEURAL_EPOCH',folder=str(folder),**record)
    except Paused:checkpoint();raise
    if yv is not None:model.load_state_dict(torch.load(best,map_location=device,weights_only=True));count=state['best_epoch']
    else:save(best,model.state_dict());count=epochs
    score=predict(model,b,device,cfg['batch']*2)
    artifact=dict(architecture='official TabM PLE',numerics=numerics,params=p,state={k:v.detach().cpu() for k,v in model.state_dict().items()},
        bins=[q.detach().cpu() for q in model._v10_bins])
    last.unlink(missing_ok=True)
    return artifact,score,int(count)
