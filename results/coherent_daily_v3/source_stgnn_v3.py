"""Protocol v3 models: trained graph encoder (stage 1), frozen trained embeddings (stage 2).

PAPER FACT — read before assuming a stage-1 pretraining step exists:
Orji et al. 2025, Section 3 Block 1: "The GAT encoder is treated as a fixed,
non-trainable module: its parameters are initialized once using Glorot (Xavier)
uniform initialization and remain frozen throughout training and inference."
Section 4.6 repeats the "initialize-and-freeze" strategy. The public code
(model_definition.py) matches: precompute_embeddings() ends with
`self.emb = self.proj(m).detach()`, so no gradient ever reaches the GAT weights.
There is NO stage-1 pretraining objective in the paper or the public code.
The paper's only trained-encoder variant is the Table 4 "Trained End-to-End"
ablation: encoder + temporal model trained jointly on the forecasting MSE loss
(1h MAE 30.93 vs frozen 31.79; 24h MAE 65.53 vs frozen 64.44; 5643 s vs 1662 s).

V3 CHOICE (ours, labelled as such): stage 1 trains the encoder end-to-end with
the base temporal model on the forecasting MSE loss — exactly the paper's
end-to-end ablation procedure — one run per dataset at level D, seed 42.
Stage 2 freezes that trained encoder, caches its embeddings, and retrains the
temporal models from scratch on them, with the v2 protocol otherwise identical.
The ONLY difference between v2 and v3 stage-2 fits is the embedding tensor
(random-frozen vs trained-frozen), so the comparison isolates the encoder.
"""
from __future__ import annotations

import torch
from torch import nn

from src.models.stgnn.grid_aware import GridAware


class GraphEncoder(nn.Module):
    """The paper's multiscale GAT encoder, kept as trainable parameters.

    Mirrors src/models/stgnn/grid_aware.py GridAware encoder construction
    exactly: 1-hop GATv2Conv(64, heads 2), 2-hop branch (GATv2Conv -> GATv2Conv),
    LayerNorm(128) + Linear(128, 32) projection. The repo version computes the
    embedding once under torch.no_grad() and registers it as a buffer; this
    version keeps the modules live so gradients flow (paper Table 4 end-to-end).
    No dropout, mirroring the repo encoder (the public code applies Dropout(0.2)
    inside precompute_embeddings; the repo does not).
    """
    def __init__(self, data):
        super().__init__()
        from torch_geometric.nn import GATv2Conv
        x = torch.tensor(data["node_x"], dtype=torch.float32)
        edge = torch.tensor(data["edge_index"], dtype=torch.long)
        attr = torch.tensor(data["edge_features"], dtype=torch.float32)
        self.register_buffer("node_x", x)
        self.register_buffer("edge_index", edge)
        self.register_buffer("edge_features", attr)
        kwargs = dict(heads=2, concat=False, edge_dim=attr.shape[1])
        self.first = GATv2Conv(x.shape[1], 64, **kwargs)
        self.second = GATv2Conv(x.shape[1], 64, **kwargs)
        self.third = GATv2Conv(64, 64, **kwargs)
        self.projection = nn.Sequential(nn.LayerNorm(128), nn.Linear(128, 32))
        nn.init.xavier_uniform_(self.projection[1].weight)
        nn.init.zeros_(self.projection[1].bias)

    def forward(self):
        x, edge, attr = self.node_x, self.edge_index, self.edge_features
        return self.projection(torch.cat([self.first(x, edge, attr),
                                          self.third(self.second(x, edge, attr), edge, attr)], -1))


class TrainableDailyGridAware(nn.Module):
    """Base STGNN with a LIVE encoder: the stage-1 vehicle (paper end-to-end ablation).

    Same temporal head as DailyGridAware (GRU 128 + Linear(128 + 24*future_dim, 24)).
    The embedding is recomputed from the live encoder on every forward pass so
    gradients flow into the GAT weights. Eager training only (no CUDA capture):
    torch_geometric ops inside a captured step are not assumed capturable.
    """
    def __init__(self, data, input_dim, future_dim):
        super().__init__()
        self.encoder = GraphEncoder(data)
        self.temporal = nn.GRU(input_dim + 32, 128, batch_first=True)
        self.head = nn.Linear(128 + 24 * future_dim, 24)

    def forward(self, x, nodes, future, anchor):
        emb = self.encoder()[nodes, None].expand(-1, 24, -1)
        encoded, _ = self.temporal(torch.cat([x, emb], -1))
        return self.head(torch.cat([encoded[:, -1], future.flatten(1)], -1))


class DailyGridAwareV3(nn.Module):
    """Base STGNN; stage 2 uses the stage-1 trained embedding when supplied."""
    def __init__(self, data, input_dim, future_dim, embedding=None):
        super().__init__()
        spec = dict(data, features=list(range(input_dim)), horizons=list(range(1, 25)))
        self.backbone = GridAware(spec, backbone="gru")
        if embedding is not None:
            self.backbone.embedding = embedding.detach().clone().to(torch.float32)
        self.backbone.out = nn.Identity()
        self.head = nn.Linear(128 + 24 * future_dim, 24)

    def forward(self, x, nodes, future, anchor):
        context = self.backbone.encode_samples(x, nodes)
        return self.head(torch.cat([context, future.flatten(1)], -1))


class MultiScaleTemporalSTGNNV3(nn.Module):
    """Multiscale STGNN; stage 2 uses the stage-1 trained embedding when supplied.

    Identical to src/models/multiscale_stgnn.py MultiScaleTemporalSTGNN except
    the embedding source: a supplied trained tensor replaces the random-frozen
    GridAware buffer. Dilations 1/2/4 (single-scale control: 1/1/1).
    """
    def __init__(self, data, input_dim, future_dim, single_scale=False, embedding=None):
        super().__init__()
        spec = dict(data, features=list(range(input_dim)), horizons=list(range(1, 25)))
        reference = GridAware(spec, backbone="gru")
        emb = (reference.embedding.detach().clone() if embedding is None
               else embedding.detach().clone().to(torch.float32))
        self.register_buffer("embedding", emb)
        width = 64
        self.project = nn.Linear(input_dim + 32, width)
        dilations = [1, 1, 1] if single_scale else [1, 2, 4]
        self.branches = nn.ModuleList([nn.Sequential(
            nn.Conv1d(width, width, 3, padding=d, dilation=d), nn.GELU(),
            nn.Conv1d(width, width, 3, padding=d, dilation=d), nn.GELU()) for d in dilations])
        self.gate = nn.Linear(width, 3)
        self.temporal = nn.GRU(width, 128, batch_first=True)
        self.head = nn.Sequential(nn.Linear(128 + 24 * future_dim + 24, 64), nn.GELU(), nn.Linear(64, 24))

    def forward(self, x, nodes, future, anchor):
        graph = self.embedding[nodes, None].expand(-1, 24, -1)
        projected = self.project(torch.cat([x, graph], -1))
        branches = torch.stack([b(projected.transpose(1, 2)).transpose(1, 2) for b in self.branches], dim=2)
        weights = self.gate(projected).softmax(-1)
        mixed = (branches * weights[:, :, :, None]).sum(2)
        encoded, _ = self.temporal(mixed)
        correction = self.head(torch.cat([encoded[:, -1], future.flatten(1), anchor], -1))
        return anchor + correction


def create_model_v3(name, data, input_dim, future_dim, embedding=None):
    """Stage-2 model factory. embedding=None reproduces the v2 random-frozen setup."""
    if name == "base_stgnn":
        return DailyGridAwareV3(data, input_dim, future_dim, embedding=embedding)
    if name == "multiscale_stgnn":
        return MultiScaleTemporalSTGNNV3(data, input_dim, future_dim, embedding=embedding)
    if name == "single_scale_stgnn":
        return MultiScaleTemporalSTGNNV3(data, input_dim, future_dim, single_scale=True, embedding=embedding)
    raise ValueError(name)


def trained_embedding_from_state(encoder_state, data, device="cpu"):
    """Recompute the frozen embedding tensor from a trained encoder state dict."""
    encoder = GraphEncoder(data).to(device)
    encoder.load_state_dict(encoder_state)
    encoder.eval()
    with torch.no_grad():
        return encoder().detach().cpu()
