"""Official TabM + numerical embeddings; compact FT-style column transformer."""
import gc,math,os
from pathlib import Path
import joblib
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.metrics import roc_auc_score
from .common import Paused,check,save_torch,save_npz,read_npz,dump,load,signature,sha
from .data import Encoder


class FeatureTransformer(nn.Module):
    """FT-inspired baseline, not an exact reproduction of the RTDL implementation."""
    def __init__(self,n_num,cards,p):
        super().__init__();d=p['width'];self.weight=nn.Parameter(torch.randn(n_num,d)*.02)
        self.bias=nn.Parameter(torch.zeros(n_num,d));self.cats=nn.ModuleList([nn.Embedding(c,d) for c in cards])
        self.cls=nn.Parameter(torch.randn(1,1,d)*.02)
        layer=nn.TransformerEncoderLayer(d_model=d,nhead=4,dim_feedforward=d*2,dropout=p['dropout'],
            activation='gelu',batch_first=True,norm_first=True)
        self.encoder=nn.TransformerEncoder(layer,p['blocks'],enable_nested_tensor=False)
        self.head=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,1))

    def forward(self,x,c):
        z=x[:,:,None]*self.weight+self.bias
        if len(self.cats):z=torch.cat([z,torch.stack([e(c[:,j]) for j,e in enumerate(self.cats)],1)],1)
        z=torch.cat([self.cls.expand(len(x),-1,-1),z],1)
        return self.head(self.encoder(z)[:,0]).reshape(-1,1)


def make(family,x,cards,p,prior):
    if family=='ft_transformer':
        model=FeatureTransformer(x.shape[1],cards,p)
        with torch.no_grad():model.head[-1].bias.fill_(float(np.log(prior/(1-prior))))
        return model
    from tabm import TabM
    import rtdl_num_embeddings as r
    if family=='tabm_ple':
        bins=[]
        for col in x.T:
            edges=np.unique(np.quantile(col,np.linspace(0,1,p['bins']+1))).astype('float32')
            if len(edges)<2:edges=np.array([float(col[0])-1.,float(col[0])+1.],dtype='float32')
            bins.append(torch.tensor(edges))
        emb=r.PiecewiseLinearEmbeddings(bins,p['embedding'],activation=True,version='B')
    elif family=='tabm_periodic':
        emb=r.PeriodicEmbeddings(x.shape[1],p['embedding'],n_frequencies=p['frequencies'],
            frequency_init_scale=p['frequency_scale'],activation=True,lite=False)
    else:raise ValueError(family)
    model=TabM.make(n_num_features=x.shape[1],cat_cardinalities=cards,num_embeddings=emb,d_out=1,
        n_blocks=p['blocks'],d_block=p['width'],dropout=p['dropout'],k=p['members'])
    with torch.no_grad():model.output.bias.fill_(float(np.log(prior/(1-prior))))
    return model


def candidates(family,cfg):
    base=dict(width=32 if cfg['smoke'] else 256,blocks=1 if cfg['smoke'] else 2,
        dropout=.1,lr=8e-4,weight_decay=.01,embedding=4 if cfg['smoke'] else 16,
        bins=4 if cfg['smoke'] else 32,members=2 if cfg['smoke'] else 16,
        frequencies=4 if cfg['smoke'] else 32,frequency_scale=.1,pos_weight=1.)
    if family=='ft_transformer':base.update(width=16 if cfg['smoke'] else 96,lr=2e-4)
    second=dict(base,width=base['width']*2,lr=base['lr']*.5,dropout=.2)
    third=dict(base,lr=base['lr']*1.5,weight_decay=.001,pos_weight=2.)
    return [base,second,third][:cfg['trials']]


@torch.no_grad()
def predict(model,x,c,device,batch,pos_weight=1.):
    model.eval();pieces=[]
    for start in range(0,len(x),batch):
        a=torch.as_tensor(x[start:start+batch],device=device);b=torch.as_tensor(c[start:start+batch],device=device)
        with torch.autocast(device_type=device.type,dtype=torch.float16,enabled=device.type=='cuda'):
            logits=model(a,b).float().squeeze(-1)
        if logits.ndim==1:logits=logits[:,None]
        pieces.append(torch.sigmoid(logits-math.log(pos_weight)).mean(1).cpu().numpy())
    return np.concatenate(pieces)


def train(family,frame,y,train_ix,apply_ix,p,epochs,seed,cfg,folder,valid_y=None):
    """Train arrays live in RAM only. Last checkpoint is overwritten, not accumulated."""
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True);done=folder/'done.json';predpath=folder/'prediction.npz'
    sig=signature(dict(family=family,train=train_ix.tolist(),apply=apply_ix.tolist(),params=p,epochs=epochs,seed=seed,
        validation=valid_y is not None))
    if done.exists():
        record=load(done);assert record['signature']==sig and record['prediction_sha256']==sha(predpath)
        return read_npz(predpath)['score'],record
    check(cfg);torch.set_num_threads(cfg['threads']);torch.manual_seed(seed)
    device=torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    if device.type=='cuda':torch.cuda.manual_seed_all(seed)
    ep=folder/'encoder.joblib'
    if ep.exists():encoder=joblib.load(ep)
    else:
        encoder=Encoder().fit(frame.iloc[train_ix],seed);joblib.dump(encoder,ep,compress=3)
    x,c=encoder.transform(frame.iloc[train_ix]);v,vc=encoder.transform(frame.iloc[apply_ix]);yy=y[train_ix]
    prior=float(np.clip(np.mean(yy),1e-5,1-1e-5));model=make(family,x,encoder.cardinalities,p,prior).to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=p['lr'],weight_decay=p['weight_decay'])
    scaler=torch.amp.GradScaler('cuda',enabled=device.type=='cuda');last=folder/'last.pt';best=folder/'best.pt'
    state=dict(epoch=0,step=0,best_epoch=0,best_auc=-1.,stale=0,history=[])
    if last.exists():
        saved=torch.load(last,map_location=device,weights_only=False);assert saved['signature']==sig
        model.load_state_dict(saved['model']);optimizer.load_state_dict(saved['optimizer']);scaler.load_state_dict(saved['scaler']);state=saved['state']
        torch.set_rng_state(saved['rng'].cpu())
        if device.type=='cuda':torch.cuda.set_rng_state(saved['cuda_rng'].cpu())
    def checkpoint():
        save_torch(last,dict(signature=sig,model=model.state_dict(),optimizer=optimizer.state_dict(),scaler=scaler.state_dict(),state=state,
            rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state() if device.type=='cuda' else None),cfg)
    try:
        while state['epoch']<epochs and not (valid_y is not None and state['stale']>=cfg['patience']):
            check(cfg);epoch=state['epoch'];order=np.random.default_rng(seed+epoch*1009).permutation(len(yy));model.train()
            steps=(len(yy)+cfg['batch']-1)//cfg['batch'];running=0.
            # Refit replays the selected prefix of the same search schedule.
            rate=p['lr']*(.1+.9*(1+math.cos(math.pi*epoch/max(1,cfg['epochs'])))/2)
            for group in optimizer.param_groups:group['lr']=rate
            for step in range(state['step'],steps):
                if step%50==0:check(cfg)
                ix=order[step*cfg['batch']:(step+1)*cfg['batch']]
                xx=torch.as_tensor(x[ix],device=device);cc=torch.as_tensor(c[ix],device=device)
                target=torch.as_tensor(yy[ix],dtype=torch.float32,device=device)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type,dtype=torch.float16,enabled=device.type=='cuda'):
                    logits=model(xx,cc).squeeze(-1)
                    if logits.ndim==1:logits=logits[:,None]
                    loss=F.binary_cross_entropy_with_logits(logits.float(),target[:,None].expand_as(logits),
                        pos_weight=torch.tensor(p['pos_weight'],device=device))
                if not torch.isfinite(loss):raise FloatingPointError('Nonfinite loss')
                scaler.scale(loss).backward();scaler.unscale_(optimizer);nn.utils.clip_grad_norm_(model.parameters(),1.)
                scaler.step(optimizer);scaler.update();state['step']=step+1;running+=float(loss.detach())
                if (step+1)%200==0:checkpoint()
            state['epoch']+=1;state['step']=0;row=dict(epoch=state['epoch'],loss=running/max(1,steps))
            if valid_y is not None:
                score=predict(model,v,vc,device,cfg['predict_batch'],p['pos_weight']);auc=float(roc_auc_score(valid_y,score));row['auc']=auc
                if auc>state['best_auc']+1e-6:
                    state.update(best_auc=auc,best_epoch=state['epoch'],stale=0);save_torch(best,model.state_dict(),cfg)
                else:state['stale']+=1
            state['history'].append(row);checkpoint();dump(folder/'history.json',state['history'])
            print(f'{family} {folder.name} epoch {state["epoch"]}/{epochs} {row}',flush=True)
    except Paused:
        checkpoint();raise
    if valid_y is not None:model.load_state_dict(torch.load(best,map_location=device,weights_only=True))
    else:save_torch(best,model.state_dict(),cfg)
    score=predict(model,v,vc,device,cfg['predict_batch'],p['pos_weight']);save_npz(predpath,ids=apply_ix,score=score)
    record=dict(signature=sig,prediction_sha256=sha(predpath),best_epoch=state['best_epoch'] if valid_y is not None else epochs,
        best_auc=state['best_auc'] if valid_y is not None else None,training_rows=len(train_ix),apply_rows=len(apply_ix),
        backend=str(device),model_sha256=sha(best),params=p,seed=seed)
    dump(done,record)
    # Completed fit needs only best weights/encoder/predictions, not optimizer state.
    last.unlink(missing_ok=True)
    del model,optimizer,x,c,v,vc;gc.collect()
    if device.type=='cuda':torch.cuda.empty_cache()
    return score,record
