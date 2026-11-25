import torch
from torch import nn


class ResidualTabM(nn.Module):
    def __init__(self, dimensions, params, cfg):
        super().__init__()
        from tabm import TabM
        self.net = TabM.make(n_num_features=dimensions,d_out=1,k=cfg['tabm_k'],
                             d_block=params['width'],n_blocks=params['blocks'],dropout=params['dropout'])
        # Begin exactly at the converged GLM, retaining official TabM internals.
        for weight in self.net.output.parameters():
            nn.init.zeros_(weight)

    def forward(self,x,chars,offset):
        delta = self.net(x).squeeze(-1)
        return offset[:,None] + 4*torch.tanh(delta/4)


class NumericCNN(nn.Module):
    """Supervised numeric-character CNN; no language model or tokenizer."""
    def __init__(self,dimensions,params,cfg):
        super().__init__()
        self.embedding = nn.Embedding(14,16,padding_idx=0)
        self.convs = nn.ModuleList([nn.Conv1d(16,params['channels'],k) for k in [2,3,4]])
        self.body = nn.Sequential(nn.Linear(dimensions+6*3*params['channels'],params['width']),
                                  nn.ReLU(),nn.Dropout(params['dropout']),
                                  nn.Linear(params['width'],params['width']),nn.ReLU(),
                                  nn.Dropout(params['dropout']),nn.Linear(params['width'],1))
        nn.init.zeros_(self.body[-1].weight);nn.init.zeros_(self.body[-1].bias)

    def forward(self,x,chars,offset):
        b,fields,length = chars.shape
        embedded = self.embedding(chars.reshape(b*fields,length)).transpose(1,2)
        v = torch.cat([torch.relu(conv(embedded)).amax(dim=2) for conv in self.convs],dim=1)
        delta = self.body(torch.cat([x,v.reshape(b,-1)],dim=1)).squeeze(1)
        return offset + 4*torch.tanh(delta/4)


def make_model(dimensions,params,architecture,cfg):
    cls = ResidualTabM if architecture=='tabm' else NumericCNN
    return cls(dimensions,params,cfg)
