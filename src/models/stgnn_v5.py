"""Protocol v5: parameterized STGNN — broadened architecture sweep on the v4 winner.

v5 builds on the v4 winner mae_loss (v2 multiscale architecture, MAE loss).
New switches vs v4:
- temporal: "gru" (v2/v4) | "lstm" | "tcn" — the temporal block inside the
  STGNN; the graph part and the daily 24h-in/24h-out contract are unchanged.
  This is a temporal-encoder swap inside STGNN, not a new model family.
- fusion: "early" (embedding concatenated into the input features — the v2/v4
  setup) | "late" (embedding only at the head) | "gated" (embedding gated by a
  learned per-node sigmoid gate, then concatenated at the input).
- eve_interact / embedding_source: data-side switches (see the v5 builder and
  runner); the model only needs to know the input dim it is given.

Known nulls carried in: geographic graph adds ~nothing; multiscale ties
single-scale; trained encoder (v3) validation gains did not transfer to test;
every v4 architecture axis was worse than the v2 repro — only the loss axis
mattered. v5 therefore keeps MAE loss as the base for every variant and spends
its budget on temporal/fusion axes plus the two flagged combinations
(mae_loss+gru2, mae_loss+trained encoder) and the evening ideas.
"""
from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F

from src.models.stgnn.grid_aware import GridAware

# Hour blocks for the per-block head: night, morning, midday, evening, late.
BLOCKS = [(0, 6), (6, 12), (12, 15), (15, 20), (20, 24)]

DEFAULT_CONFIG = {
    "name": "v2_repro",
    "dilations": [1, 2, 4],
    "kernel": 3,
    "width": 64,
    "gru_hidden": 128,
    "gru_layers": 1,
    "temporal": "gru",         # "gru" | "lstm" | "tcn"
    "fusion": "early",        # "early" | "late" | "gated"
    "attention": False,
    "anchor_mode": "daily",       # "daily" | "blend"
    "weekly_lag": False,          # append weekly-lag demand + mask columns to x
    "roll_stats": False,          # append rolling mean/std columns to x
    "eve_interact": False,        # append evening-interaction column to x
    "head": "shared",             # "shared" | "blocks"
    "dropout": 0.0,
    "graph": "frozen",            # "frozen" | "none"
    "embedding_source": "frozen", # "frozen" | "v3_trained"
    "lr": 2.11e-4,
    "weight_decay": 3.62e-5,
    "loss": "mse",                # "mse" | "smoothl1" | "mae" | "mae_eve"
}


class _TCNBlock(nn.Module):
    """One dilated residual conv block over the 24-hour sequence."""

    def __init__(self, channels, dilation, kernel=3):
        super().__init__()
        self.conv = nn.Conv1d(channels, channels, kernel,
                              padding=dilation * (kernel - 1) // 2, dilation=dilation)
        self.act = nn.GELU()

    def forward(self, x):
        return self.act(self.conv(x)) + x


class _TCN(nn.Module):
    """Temporal convolutional network over time; returns (batch, 24, hidden)."""

    def __init__(self, width, hidden, dilations=(1, 2, 4), kernel=3):
        super().__init__()
        self.in_proj = nn.Conv1d(width, hidden, 1)
        self.blocks = nn.ModuleList([_TCNBlock(hidden, d, kernel) for d in dilations])

    def forward(self, x):
        h = self.in_proj(x.transpose(1, 2))
        for block in self.blocks:
            h = block(h)
        return h.transpose(1, 2)


class ConfigurableSTGNN(nn.Module):
    """Single parameterized STGNN; config selects the variant."""

    def __init__(self, data, input_dim, future_dim, config, embedding=None):
        super().__init__()
        self.config = dict(config)
        spec = dict(data, features=list(range(input_dim)), horizons=list(range(1, 25)))
        reference = GridAware(spec, backbone="gru")
        emb = (reference.embedding.detach().clone() if embedding is None
               else embedding.detach().clone().to(torch.float32))
        if self.config.get("graph") == "none":
            emb = torch.zeros_like(emb)
        self.register_buffer("embedding", emb)
        width = self.config["width"]
        self.fusion = self.config.get("fusion", "early")
        if self.fusion == "late":
            self.project = nn.Linear(input_dim, width)
        else:
            self.project = nn.Linear(input_dim + 32, width)
        if self.fusion == "gated":
            self.fuse_gate = nn.Linear(32, 32)
        dilations = self.config["dilations"]
        kernel = self.config["kernel"]
        self.branches = nn.ModuleList([nn.Sequential(
            nn.Conv1d(width, width, kernel, padding=d * (kernel - 1) // 2, dilation=d), nn.GELU(),
            nn.Conv1d(width, width, kernel, padding=d * (kernel - 1) // 2, dilation=d), nn.GELU())
            for d in dilations])
        self.gate = nn.Linear(width, len(dilations))
        self.dropout = float(self.config.get("dropout", 0.0))
        self.temporal_kind = self.config.get("temporal", "gru")
        if self.temporal_kind == "gru":
            self.temporal = nn.GRU(width, self.config["gru_hidden"], num_layers=self.config["gru_layers"],
                                   batch_first=True,
                                   dropout=self.dropout if self.config["gru_layers"] > 1 else 0.0)
        elif self.temporal_kind == "lstm":
            self.temporal = nn.LSTM(width, self.config["gru_hidden"], num_layers=self.config["gru_layers"],
                                    batch_first=True,
                                    dropout=self.dropout if self.config["gru_layers"] > 1 else 0.0)
        elif self.temporal_kind == "tcn":
            self.temporal = _TCN(width, self.config["gru_hidden"], dilations=(1, 2, 4), kernel=3)
        else:
            raise ValueError(f"unknown temporal block: {self.temporal_kind}")
        self.attention = bool(self.config.get("attention", False))
        if self.attention:
            self.attn = nn.Linear(self.config["gru_hidden"], 1)
        self.anchor_mode = self.config.get("anchor_mode", "daily")
        if self.anchor_mode == "blend":
            # Learned daily/weekly anchor weight; init 0.5 (logit 0).
            self.anchor_logit = nn.Parameter(torch.zeros(()))
        head_in = self.config["gru_hidden"] + 24 * future_dim + 24
        if self.fusion == "late":
            head_in += 32
        self.head_kind = self.config.get("head", "shared")
        if self.head_kind == "blocks":
            self.block_heads = nn.ModuleList([
                nn.Sequential(nn.Linear(head_in, 32), nn.GELU(), nn.Linear(32, end - start))
                for start, end in BLOCKS])
        else:
            self.head = nn.Sequential(nn.Linear(head_in, 64), nn.GELU(), nn.Linear(64, 24))

    def forward(self, x, nodes, future, anchor, anchor_weekly=None):
        emb = self.embedding[nodes]
        if self.fusion == "late":
            projected = self.project(x)
        elif self.fusion == "gated":
            gate = torch.sigmoid(self.fuse_gate(emb))
            graph = (emb * gate)[:, None].expand(-1, 24, -1)
            projected = self.project(torch.cat([x, graph], -1))
        else:  # early: embedding concatenated into the input features (v2/v4)
            graph = emb[:, None].expand(-1, 24, -1)
            projected = self.project(torch.cat([x, graph], -1))
        if self.dropout > 0:
            projected = F.dropout(projected, p=self.dropout, training=self.training)
        branches = torch.stack([b(projected.transpose(1, 2)).transpose(1, 2)
                                for b in self.branches], dim=2)
        weights = self.gate(projected).softmax(-1)
        mixed = (branches * weights[:, :, :, None]).sum(2)
        if self.temporal_kind == "tcn":
            encoded = self.temporal(mixed)
        else:
            encoded, _ = self.temporal(mixed)
        if self.attention:
            scores = self.attn(encoded).squeeze(-1)
            context = (encoded * scores.softmax(-1)[:, :, None]).sum(1)
        else:
            context = encoded[:, -1]
        if self.anchor_mode == "blend" and anchor_weekly is not None:
            w = torch.sigmoid(self.anchor_logit)
            anchor_eff = w * anchor + (1 - w) * anchor_weekly
        else:
            anchor_eff = anchor
        if self.fusion == "late":
            head_in = torch.cat([context, future.flatten(1), anchor_eff, emb], -1)
        else:
            head_in = torch.cat([context, future.flatten(1), anchor_eff], -1)
        if self.head_kind == "blocks":
            correction = torch.cat([h(head_in) for h in self.block_heads], dim=-1)
        else:
            correction = self.head(head_in)
        return anchor_eff + correction


def create_model_v5(config, data, input_dim, future_dim, embedding=None):
    """Build a v5 model from a config dict. config['model']=='base_stgnn' gives
    the DailyGridAware base (v2 architecture) on the same inputs."""
    if config.get("model") == "base_stgnn":
        from src.models.multiscale_stgnn import DailyGridAware
        return DailyGridAware(data, input_dim, future_dim)
    merged = dict(DEFAULT_CONFIG)
    merged.update(config)
    return ConfigurableSTGNN(data, input_dim, future_dim, merged, embedding=embedding)
