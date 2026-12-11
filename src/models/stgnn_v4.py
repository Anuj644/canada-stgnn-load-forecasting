"""Protocol v4: one parameterized STGNN with switches, for a bounded brute-force sweep.

v4 is a MODIFICATION of the v2 MultiScaleTemporalSTGNN (frozen graph embedding,
dilated temporal branches, gated fusion, GRU, daily-naive anchor + correction
head), not a new model family. Every sweep axis is a switch on this one class:

- temporal: dilation sets, kernel size, GRU depth/width, temporal attention
- anchor: daily (v2) vs learned blend of daily + weekly (same-hour 7 days ago)
- inputs: weekly-lag demand columns, rolling history mean/std columns
- spatial: frozen encoder (v2) vs zeroed embedding (no-graph control)
- head: shared 24h head (v2) vs per-hour-block heads (night/morning/midday/
  evening/late), targeting the v1 finding that error grows through the day
  (~130 MW overnight vs ~350 MW at 15:00-19:00) and the v3 finding that
  morning hours 5-14 got worse.
- training: lr / weight decay / loss (MSE/SmoothL1/MAE) / dropout, via config.

Known nulls carried in (do NOT re-test as headline ideas): geographic graph
adds ~nothing; multiscale ties single-scale; trained encoder (v3) validation
gains did not transfer to test. The sweep therefore spends its budget on
temporal/anchor/input/head axes, with the graph only as a cheap control.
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
    "attention": False,
    "anchor_mode": "daily",       # "daily" | "blend"
    "weekly_lag": False,          # append weekly-lag demand + mask columns to x
    "roll_stats": False,          # append rolling mean/std columns to x
    "head": "shared",             # "shared" | "blocks"
    "dropout": 0.0,
    "graph": "frozen",            # "frozen" | "none"
    "lr": 2.11e-4,
    "weight_decay": 3.62e-5,
    "loss": "mse",                # "mse" | "smoothl1" | "mae"
}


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
        self.project = nn.Linear(input_dim + 32, width)
        dilations = self.config["dilations"]
        kernel = self.config["kernel"]
        self.branches = nn.ModuleList([nn.Sequential(
            nn.Conv1d(width, width, kernel, padding=d * (kernel - 1) // 2, dilation=d), nn.GELU(),
            nn.Conv1d(width, width, kernel, padding=d * (kernel - 1) // 2, dilation=d), nn.GELU())
            for d in dilations])
        self.gate = nn.Linear(width, len(dilations))
        self.dropout = float(self.config.get("dropout", 0.0))
        self.temporal = nn.GRU(width, self.config["gru_hidden"], num_layers=self.config["gru_layers"],
                               batch_first=True,
                               dropout=self.dropout if self.config["gru_layers"] > 1 else 0.0)
        self.attention = bool(self.config.get("attention", False))
        if self.attention:
            self.attn = nn.Linear(self.config["gru_hidden"], 1)
        self.anchor_mode = self.config.get("anchor_mode", "daily")
        if self.anchor_mode == "blend":
            # Learned daily/weekly anchor weight; init 0.5 (logit 0).
            self.anchor_logit = nn.Parameter(torch.zeros(()))
        head_in = self.config["gru_hidden"] + 24 * future_dim + 24
        self.head_kind = self.config.get("head", "shared")
        if self.head_kind == "blocks":
            self.block_heads = nn.ModuleList([
                nn.Sequential(nn.Linear(head_in, 32), nn.GELU(), nn.Linear(32, end - start))
                for start, end in BLOCKS])
        else:
            self.head = nn.Sequential(nn.Linear(head_in, 64), nn.GELU(), nn.Linear(64, 24))

    def forward(self, x, nodes, future, anchor, anchor_weekly=None):
        graph = self.embedding[nodes, None].expand(-1, 24, -1)
        projected = self.project(torch.cat([x, graph], -1))
        if self.dropout > 0:
            projected = F.dropout(projected, p=self.dropout, training=self.training)
        branches = torch.stack([b(projected.transpose(1, 2)).transpose(1, 2)
                                for b in self.branches], dim=2)
        weights = self.gate(projected).softmax(-1)
        mixed = (branches * weights[:, :, :, None]).sum(2)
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
        head_in = torch.cat([context, future.flatten(1), anchor_eff], -1)
        if self.head_kind == "blocks":
            correction = torch.cat([h(head_in) for h in self.block_heads], dim=-1)
        else:
            correction = self.head(head_in)
        return anchor_eff + correction


def create_model_v4(config, data, input_dim, future_dim, embedding=None):
    """Build a v4 model from a config dict. config['model']=='base_stgnn' gives
    the DailyGridAware base (v2 architecture) on the same inputs."""
    if config.get("model") == "base_stgnn":
        from src.models.multiscale_stgnn import DailyGridAware
        return DailyGridAware(data, input_dim, future_dim)
    merged = dict(DEFAULT_CONFIG)
    merged.update(config)
    return ConfigurableSTGNN(data, input_dim, future_dim, merged, embedding=embedding)
