"""Full-day reference adaptations and a genuine temporal extension of STGNN."""
from __future__ import annotations

import torch
from torch import nn

from src.models.stgnn.grid_aware import GridAware


class DailyLSTM(nn.Module):
    def __init__(self,data,input_dim,future_dim):
        super().__init__()
        self.n_regions=len(data["states"])
        self.encoder=nn.LSTM(input_dim+self.n_regions,64,batch_first=True)
        self.head=nn.Linear(64+24*future_dim,24)

    def forward(self,x,nodes,future,anchor):
        identity=nn.functional.one_hot(nodes,self.n_regions).to(x.dtype)
        history=torch.cat([x,identity[:,None].expand(-1,24,-1)],-1)
        encoded,_=self.encoder(history)
        return self.head(torch.cat([encoded[:,-1],future.flatten(1)],-1))


class DailyGridAware(nn.Module):
    """Same fixed graph/GRU backbone; full 24h head and optional known calendars."""
    def __init__(self,data,input_dim,future_dim):
        super().__init__()
        spec=dict(data,features=list(range(input_dim)),horizons=list(range(1,25)))
        self.backbone=GridAware(spec,backbone="gru")
        self.backbone.out=nn.Identity()
        self.head=nn.Linear(128+24*future_dim,24)

    def forward(self,x,nodes,future,anchor):
        context=self.backbone.encode_samples(x,nodes)
        return self.head(torch.cat([context,future.flatten(1)],-1))


class MultiScaleTemporalSTGNN(nn.Module):
    """Extend the paper's frozen graph priors with parallel temporal resolutions.

    Dilations 1/2/4 over the same 24 input hours have receptive fields 5/9/17.
    Learned softmax gates combine their features before GRU processing. A residual
    daily anchor is derived exclusively from those same 24 observed hours.
    The single-scale control retains parameter count and uses dilation 1 in all
    three branches, isolating scale from simply adding more channels/parameters.
    """
    def __init__(self,data,input_dim,future_dim,single_scale=False):
        super().__init__()
        spec=dict(data,features=list(range(input_dim)),horizons=list(range(1,25)))
        reference=GridAware(spec,backbone="gru")
        self.register_buffer("embedding",reference.embedding.detach().clone())
        width=64
        self.project=nn.Linear(input_dim+32,width)
        dilations=[1,1,1] if single_scale else [1,2,4]
        self.branches=nn.ModuleList([nn.Sequential(
            nn.Conv1d(width,width,3,padding=d,dilation=d),nn.GELU(),
            nn.Conv1d(width,width,3,padding=d,dilation=d),nn.GELU()) for d in dilations])
        self.gate=nn.Linear(width,3)
        self.temporal=nn.GRU(width,128,batch_first=True)
        self.head=nn.Sequential(nn.Linear(128+24*future_dim+24,64),nn.GELU(),nn.Linear(64,24))

    def forward(self,x,nodes,future,anchor):
        graph=self.embedding[nodes,None].expand(-1,24,-1)
        projected=self.project(torch.cat([x,graph],-1))
        branches=torch.stack([b(projected.transpose(1,2)).transpose(1,2) for b in self.branches],dim=2)
        weights=self.gate(projected).softmax(-1)
        mixed=(branches*weights[:,:,:,None]).sum(2)
        encoded,_=self.temporal(mixed)
        correction=self.head(torch.cat([encoded[:,-1],future.flatten(1),anchor],-1))
        return anchor+correction


def create_model(name,data,input_dim,future_dim):
    classes={"lstm":DailyLSTM,"base_stgnn":DailyGridAware,"multiscale_stgnn":MultiScaleTemporalSTGNN}
    if name=="single_scale_stgnn":
        return MultiScaleTemporalSTGNN(data,input_dim,future_dim,single_scale=True)
    return classes[name](data,input_dim,future_dim)
