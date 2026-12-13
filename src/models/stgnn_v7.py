"""Protocol v7: ARCHITECTURE-ONLY round — the graph must do real computation.

v7 fixes everything except architecture (user direction, Dec 3, ~14:36 EST):
same inputs for every model (level D + v5 evening-interaction column 27; level B
+ column 27 in Stage B), same loss (MAE), same training protocol (batch 32,
epochs 100, early stop 10, Adam, checkpoint by validation raw-MW MAE), same
splits and seeds (42/123/456). Any win over the architecture control
(`arch_control`: the base DailyGridAware architecture trained identically) is
purely architectural.

The v5 finding that motivates this round: the graph barely matters today. The
frozen GAT embedding is computed ONCE from node features and edge features and
then concatenated to every input hour — a static per-region fingerprint. No
region ever sees another region's state at forecast time, because every sample
is one region-day and batches mix unrelated region-days. v7 attacks that in two
ways:

1. STATIC variants (sample-wise, same layout as v5): the graph embedding
   conditions the network instead of being concatenated — FiLM modulation,
   GRU initial hidden state — plus a learned end-to-end node embedding
   (control: is the frozen GAT embedding doing anything a learned region ID
   cannot?) and temporal attention over GRU outputs (v5 switch, never screened).

2. DYNAMIC variants (day-grouped batches): samples are grouped by forecast day
   so all regions of the same day are processed together, and a message-passing
   layer lets regions' temporal states interact at forecast time — GCN, GAT, or
   edge-conditioned GINE over a real adjacency. Adjacency choices:
     - geo: the existing geographic graph (distance <= 2000 km).
     - intertie: REAL transmission interconnections. Canada: transfer
       capabilities from Natural Resources Canada, "Powering Canada Strong"
       (May 2026), Figure 5 — BC-AB 900, ON-QC 1970, QC-NB 907, NB-PE 235,
       NB-NS 172, NS-NL 475 MW (symmetric means of the directional values).
       NL-QC 5428 MW is EXCLUDED on purpose: it is Labrador (Churchill Falls)
       generation export, not the island grid whose demand HFED measures; the
       island connects via NS-NL (Maritime Link). ON-NB is NOT included: no
       direct tie exists (flows go via QC) — this corrects the in-repo
       DOCUMENTED_INTERCONNECTIONS list, which also mislabels NB-NS as the
       Maritime Link and omits NS-NL. Brazil: the paper's own transmission
       graph (binary edges from data["edge_index"]).
     - resid: edges from TRAIN-residual correlations of the v5 winner
       (mae_eve_interact): daily-mean residual per region on train, Pearson r,
       edge where |r| >= 0.3, weight |r|. Built from TRAIN only — never val/test.
     - learned: adaptive adjacency from learned node embeddings (AGCRN-style),
       trained end to end.
     - identity: no cross-region edges — the control that separates "message
       passing helps" from "the extra MP parameters help".

Ablation rule (predeclared): the winning graph approach must be justified by
the same model with the graph replaced by identity/no-graph being worse by a
measured margin — otherwise the graph does not earn its place. The final
solution ships with an ablation table; any component without a measured
contribution is dropped.
"""
from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F

from src.models.stgnn.grid_aware import GridAware

BLOCKS = [(0, 6), (6, 12), (12, 15), (15, 20), (20, 24)]

DEFAULT_CONFIG = {
    "name": "v5_arch",
    "dilations": [1, 2, 4],
    "kernel": 3,
    "width": 64,
    "gru_hidden": 128,
    "gru_layers": 1,
    "temporal": "gru",
    "fusion": "early",        # "early" | "late" | "gated" | "film" | "h0"
    "attention": False,
    "anchor_mode": "daily",
    "weekly_lag": False,
    "roll_stats": False,
    "eve_interact": True,     # FIXED for v7: the v5 feature set for every model
    "head": "shared",
    "dropout": 0.0,
    "graph": "frozen",        # "frozen" | "none"
    "embedding_source": "frozen",  # "frozen" | "v3_trained" | "learned"
    "lr": 2.11e-4,
    "weight_decay": 3.62e-5,
    "loss": "mae",            # FIXED for v7: MAE for every model
    # --- dynamic (day-grouped) message passing; static models ignore these ---
    "graph_mode": "static",   # "static" | "dynamic"
    "mp_layer": "gcn",        # "gcn" | "gat" | "gine"
    "mp_adj": "geo",          # "geo" | "intertie" | "resid" | "learned" | "identity"
    "mp_layers": 1,
    # --- dev-branch improvement round (all default OFF; published v7
    # behaviour is unchanged unless a flag is explicitly enabled) ---
    "availability_safe": False,  # per-recipient issue-time cutoffs in dynamic MP
    "quality_channel": False,    # append graded quality column 28 (v8 cache)
    "history_hours": 24,         # input window length (168 = window ablation)
}


class _TCNBlock(nn.Module):
    def __init__(self, channels, dilation, kernel=3):
        super().__init__()
        self.conv = nn.Conv1d(channels, channels, kernel,
                              padding=dilation * (kernel - 1) // 2, dilation=dilation)
        self.act = nn.GELU()

    def forward(self, x):
        return self.act(self.conv(x)) + x


class _TCN(nn.Module):
    def __init__(self, width, hidden, dilations=(1, 2, 4), kernel=3):
        super().__init__()
        self.in_proj = nn.Conv1d(width, hidden, 1)
        self.blocks = nn.ModuleList([_TCNBlock(hidden, d, kernel) for d in dilations])

    def forward(self, x):
        h = self.in_proj(x.transpose(1, 2))
        for block in self.blocks:
            h = block(h)
        return h.transpose(1, 2)


def _frozen_embedding(data, input_dim, embedding=None):
    """The paper's frozen GAT embedding (32-dim per region), as in v5."""
    spec = dict(data, features=list(range(input_dim)), horizons=list(range(1, 25)))
    reference = GridAware(spec, backbone="gru")
    return (reference.embedding.detach().clone() if embedding is None
            else embedding.detach().clone().to(torch.float32))


class ConfigurableSTGNNv7(nn.Module):
    """Static (sample-wise) v7 model: v5 architecture + fusion/embedding axes."""

    def __init__(self, data, input_dim, future_dim, config, embedding=None):
        super().__init__()
        self.config = dict(config)
        self.n_regions = len(data["states"])
        if self.config.get("embedding_source") == "learned":
            # Trainable region-ID embedding: the control for "is the frozen GAT
            # embedding doing anything a learned per-region vector cannot?"
            # This is NOT a graph — no edge structure is used.
            self.embedding = nn.Parameter(torch.randn(self.n_regions, 32) * 0.1)
        else:
            emb = _frozen_embedding(data, input_dim, embedding)
            if self.config.get("graph") == "none":
                emb = torch.zeros_like(emb)
            self.register_buffer("embedding", emb)
        width = self.config["width"]
        self.fusion = self.config.get("fusion", "early")
        if self.fusion in ("late", "film"):
            self.project = nn.Linear(input_dim, width)
        elif self.fusion == "h0":
            self.project = nn.Linear(input_dim, width)
            self.h0_proj = nn.Linear(32, self.config["gru_hidden"])
        else:
            self.project = nn.Linear(input_dim + 32, width)
        if self.fusion == "gated":
            self.fuse_gate = nn.Linear(32, 32)
        if self.fusion == "film":
            # FiLM: graph embedding produces scale/shift for the projected
            # features. Zero-initialised so training starts as identity.
            self.film_gamma = nn.Linear(32, width)
            self.film_beta = nn.Linear(32, width)
            nn.init.zeros_(self.film_gamma.weight)
            nn.init.zeros_(self.film_gamma.bias)
            nn.init.zeros_(self.film_beta.weight)
            nn.init.zeros_(self.film_beta.bias)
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
        h0 = None
        if self.fusion == "late":
            projected = self.project(x)
        elif self.fusion == "gated":
            gate = torch.sigmoid(self.fuse_gate(emb))
            graph = (emb * gate)[:, None].expand(-1, x.shape[1], -1)
            projected = self.project(torch.cat([x, graph], -1))
        elif self.fusion == "film":
            gamma = self.film_gamma(emb)[:, None, :]
            beta = self.film_beta(emb)[:, None, :]
            projected = self.project(x) * (1.0 + gamma) + beta
        elif self.fusion == "h0":
            # Graph embedding as the GRU's initial hidden state; the input
            # sequence itself carries no graph information.
            projected = self.project(x)
            h0 = torch.tanh(self.h0_proj(emb)).unsqueeze(0)
        else:  # early: embedding concatenated into the input features (v2/v4/v5)
            graph = emb[:, None].expand(-1, x.shape[1], -1)
            projected = self.project(torch.cat([x, graph], -1))
        if self.dropout > 0:
            projected = F.dropout(projected, p=self.dropout, training=self.training)
        branches = torch.stack([b(projected.transpose(1, 2)).transpose(1, 2)
                                for b in self.branches], dim=2)
        weights = self.gate(projected).softmax(-1)
        mixed = (branches * weights[:, :, :, None]).sum(2)
        if self.temporal_kind == "tcn":
            encoded = self.temporal(mixed)
        elif h0 is not None:
            encoded, _ = self.temporal(mixed, h0)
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


# ---------------------------------------------------------------------------
# Dynamic message passing (day-grouped batches)
# ---------------------------------------------------------------------------

def _sym_norm_adjacency(raw, present):
    """Symmetric normalisation D^-1/2 (A + I) D^-1/2 with a presence mask.

    raw: (N, N) non-negative symmetric, zero diagonal. present: (B, N) float.
    Returns (B, N, N). Absent nodes get an all-zero row/column.
    """
    a = raw[None] * present[:, :, None] * present[:, None, :]
    a = a + torch.diag_embed(present)
    deg = a.sum(-1).clamp(min=1e-8)
    inv = 1.0 / torch.sqrt(deg)
    return inv[:, :, None] * a * inv[:, None, :]


class _MessagePassing(nn.Module):
    """One message-passing layer over regions, vectorised over timesteps.

    Inputs are (B, T, N, H) hidden states. `adj` is the raw (N, N) adjacency
    (or None for the learned variant, which keeps its own node embeddings).
    The layer is time-shared: the same weights apply at every timestep.
    """

    def __init__(self, hidden, kind, n_regions, edge_dim=0):
        super().__init__()
        self.kind = kind
        self.lin = nn.Linear(hidden, hidden)
        if kind == "gat":
            self.attn_u = nn.Linear(hidden, 1, bias=False)
            self.attn_v = nn.Linear(hidden, 1, bias=False)
        elif kind == "gine":
            self.edge_proj = nn.Linear(edge_dim, hidden)
            self.eps = nn.Parameter(torch.zeros(()))
            self.mlp = nn.Sequential(nn.Linear(hidden, hidden), nn.GELU(),
                                     nn.Linear(hidden, hidden))
        self.norm = nn.LayerNorm(hidden)

    def forward(self, h, adj_norm=None, adj_raw=None, present=None, edge=None):
        # h: (B, T, N, H). Returns (B, T, N, H) with a residual + LayerNorm.
        if self.kind == "gcn":
            msg = torch.einsum("bij,btjh->btih", adj_norm, self.lin(h))
        elif self.kind == "gat":
            wh = self.lin(h)
            a_i = self.attn_u(wh)          # (B, T, N, 1)
            a_j = self.attn_v(wh)          # (B, T, N, 1)
            scores = F.leaky_relu(a_i + a_j.transpose(-1, -2), 0.2)  # (B, T, N, N)
            allowed = (adj_raw[None] > 0) | torch.eye(
                adj_raw.shape[0], device=h.device, dtype=torch.bool)[None]
            allowed = allowed[:, None] & (present[:, None, :, None] > 0) & (present[:, None, None, :] > 0)
            scores = scores.masked_fill(~allowed, -1e9)
            alpha = scores.softmax(-1)
            msg = torch.einsum("btij,btjh->btih", alpha, wh)
        elif self.kind == "gine":
            # Messages m_ij = ReLU(W h_j + edge_proj(e_ij)); summed over
            # neighbours (and self, with a zero edge vector).
            # (B, T, N, N, H) is small for our cohorts (N <= 27).
            wh = self.lin(h)                                    # (B, T, N, H)
            e = self.edge_proj(edge)                            # (N, N, H)
            m = F.relu(wh[:, :, None, :, :] + e[None, None])     # (B, T, N, N, H)
            allowed = (adj_raw[None] > 0) | torch.eye(
                adj_raw.shape[0], device=h.device, dtype=torch.bool)[None]
            allowed = allowed[:, None] & (present[:, None, :, None] > 0) & (present[:, None, None, :] > 0)
            m = m * allowed[:, :, :, :, None].to(m.dtype)
            agg = m.sum(3)                                      # (B, T, N, H)
            msg = self.mlp((1.0 + self.eps) * h + agg)
        else:
            raise ValueError(f"unknown mp_layer: {self.kind}")
        out = self.norm(h + msg)
        # Absent nodes stay exactly zero so they can never leak into neighbours
        # through a later layer's normalisation or the head.
        return out * present[:, None, :, None].to(out.dtype)


class DynamicSTGNN(nn.Module):
    """v5 temporal encoding + message passing over regions at forecast time.

    Forward takes day-grouped tensors: x (B, N, 24, F), future (B, N, 24, Ff),
    anchor (B, N, 24), present (B, N). The N axis is regions in the dataset's
    fixed order (data["states"]); present masks regions with no sample that day.
    The static frozen embedding is still concatenated at the input (early
    fusion) exactly as in v5 — the message passing is an ADDITION, so the
    no-graph/identity ablations isolate what the messages themselves add.
    """

    def __init__(self, data, input_dim, future_dim, config, embedding=None,
                 adjacency=None, edge=None):
        super().__init__()
        self.config = dict(config)
        self.n_regions = len(data["states"])
        emb = _frozen_embedding(data, input_dim, embedding)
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
        hidden = self.config["gru_hidden"]
        self.temporal = nn.GRU(width, hidden, num_layers=self.config["gru_layers"],
                               batch_first=True)
        self.attention = bool(self.config.get("attention", False))
        if self.attention:
            self.attn = nn.Linear(hidden, 1)
        self.mp_adj_kind = self.config.get("mp_adj", "geo")
        if self.mp_adj_kind == "learned":
            # Adaptive adjacency (AGCRN-style): A = softmax(ReLU(E E^T)) over
            # learned node embeddings E (N, 16). Trained end to end.
            self.node_emb = nn.Parameter(torch.randn(self.n_regions, 16) * 0.5)
            self.register_buffer("adj_raw", torch.zeros(self.n_regions, self.n_regions))
        else:
            if adjacency is None and self.mp_adj_kind in ("geo", "intertie", "resid"):
                raise ValueError(f"mp_adj={self.mp_adj_kind} needs an adjacency matrix")
            self.register_buffer("adj_raw", torch.zeros(self.n_regions, self.n_regions)
                                 if adjacency is None else adjacency.to(torch.float32))
        edge_dim = 0 if edge is None else edge.shape[-1]
        self.register_buffer("edge", torch.zeros(self.n_regions, self.n_regions, 0)
                             if edge is None else edge.to(torch.float32))
        self.mp_layers = nn.ModuleList([
            _MessagePassing(hidden, self.config.get("mp_layer", "gcn"),
                            self.n_regions, edge_dim=edge_dim)
            for _ in range(int(self.config.get("mp_layers", 1)))])
        head_in = hidden + 24 * future_dim + 24
        self.head = nn.Sequential(nn.Linear(head_in, 64), nn.GELU(), nn.Linear(64, 24))

    def _adjacency(self, present):
        """Return (A_norm, A_raw) for this batch, honouring the presence mask."""
        if self.mp_adj_kind == "learned":
            sim = F.relu(self.node_emb @ self.node_emb.t())
            raw = sim / sim.sum(-1, keepdim=True).clamp(min=1e-8)
            # Row-stochastic already; mask absent columns and renormalise.
            a = raw[None] * present[:, None, :]
            a = a / a.sum(-1, keepdim=True).clamp(min=1e-8)
            return a, raw
        if self.mp_adj_kind == "identity":
            raw = torch.zeros_like(self.adj_raw)
            return _sym_norm_adjacency(raw, present), raw
        return _sym_norm_adjacency(self.adj_raw, present), self.adj_raw

    def _temporal_states(self, x):
        """Per-region temporal encoding: x (B, N, T, F) -> h (B, T, N, H)."""
        b, n, t, _ = x.shape
        emb = self.embedding[None, :, :].expand(b, -1, -1)          # (B, N, 32)
        graph = emb[:, :, None, :].expand(-1, -1, t, -1)
        projected = self.project(torch.cat([x, graph], -1))          # (B, N, T, W)
        flat = projected.reshape(b * n, t, -1)
        branches = torch.stack([br(flat.transpose(1, 2)).transpose(1, 2)
                                for br in self.branches], dim=2)
        weights = self.gate(flat).softmax(-1)
        mixed = (branches * weights[:, :, :, None]).sum(2)
        encoded, _ = self.temporal(mixed)                           # (B*N, T, H)
        return encoded.reshape(b, n, t, -1).permute(0, 2, 1, 3)     # (B, T, N, H)

    def _finish(self, h, future, anchor, present):
        """Message passing + head: h (B, T, N, H) -> forecast (B, N, 24)."""
        b, n = anchor.shape[0], anchor.shape[1]
        adj_norm, adj_raw = self._adjacency(present)
        for layer in self.mp_layers:
            # Message passing is time-shared and vectorised over timesteps.
            h = layer(h, adj_norm=adj_norm, adj_raw=adj_raw,
                      present=present, edge=self.edge)              # (B, T, N, H)
        h = h.permute(0, 2, 1, 3)                                   # (B, N, T, H)
        if self.attention:
            scores = self.attn(h).squeeze(-1)                       # (B, N, T)
            context = (h * scores.softmax(-1)[:, :, :, None]).sum(2)
        else:
            context = h[:, :, -1, :]                                # (B, N, H)
        head_in = torch.cat([context, future.reshape(b, n, -1), anchor], -1)
        correction = self.head(head_in)
        return anchor + correction

    def forward(self, x, future, anchor, present, cutoffs=None,
                present_by_recipient=None):
        """Day-grouped forecast.

        Default (cutoffs=None) is the published v7 path, unchanged.
        Availability-safe path (improvement 1): ``cutoffs`` is a (B, N, N)
        long tensor where cutoffs[b, i, j] = number of source j's history
        steps whose interval completed by recipient i's issue time (see
        src/data/availability.py). For each recipient, source inputs beyond
        the cutoff are zeroed BEFORE temporal encoding -- masking states
        after encoding would not suffice, because the multi-scale
        convolutions are non-causal and would already have mixed future
        steps into earlier states. ``present_by_recipient`` (B, N, N) gives
        issue-time presence per recipient; defaults to ``present`` for all.
        Cost is N encodings per batch instead of one.
        """
        if cutoffs is None:
            return self._finish(self._temporal_states(x), future, anchor, present)
        b, n, t, _ = x.shape
        steps = torch.arange(t, device=x.device)[None, None, :]
        outputs = []
        for i in range(n):
            usable = steps < cutoffs[:, i, :, None]                 # (B, N, T)
            x_i = x * usable[:, :, :, None].to(x.dtype)
            present_i = (present if present_by_recipient is None
                         else present_by_recipient[:, i, :].to(present.dtype))
            out_i = self._finish(self._temporal_states(x_i), future, anchor,
                                 present_i)
            outputs.append(out_i[:, i, :])
        return torch.stack(outputs, dim=1)


def build_adjacency(data, kind, graphs=None):
    """Raw (unnormalised, symmetric, zero-diagonal) adjacency for a dataset.

    kind: "geo" | "intertie" | "resid". "learned"/"identity" need no matrix.
    graphs: the graphs.json dict (needed for "intertie" and "resid").
    """
    n = len(data["states"])
    if kind == "geo":
        import numpy as np
        adj = np.zeros((n, n), dtype=np.float32)
        ei = np.asarray(data["edge_index"])
        for a, b in ei.T:
            adj[int(a), int(b)] = 1.0
        np.fill_diagonal(adj, 0.0)
        return torch.as_tensor(adj)
    if kind == "intertie":
        import numpy as np
        mat = np.asarray(graphs[data["dataset"]]["intertie"]["matrix"], dtype=np.float32)
        assert mat.shape == (n, n)
        return torch.as_tensor(mat)
    if kind == "resid":
        import numpy as np
        mat = np.asarray(graphs[data["dataset"]]["resid"]["matrix"], dtype=np.float32)
        assert mat.shape == (n, n)
        return torch.as_tensor(mat)
    raise ValueError(f"no stored adjacency for kind={kind}")


def build_edge_tensor(data):
    """Dense (N, N, F_e) edge features; zeros where no edge exists."""
    import numpy as np
    n = len(data["states"])
    feat = np.asarray(data["edge_features"], dtype=np.float32)
    edge = np.zeros((n, n, feat.shape[1]), dtype=np.float32)
    ei = np.asarray(data["edge_index"])
    for k, (a, b) in enumerate(ei.T):
        edge[int(a), int(b)] = feat[k]
    return torch.as_tensor(edge)


def create_model_v7(config, data, input_dim, future_dim, embedding=None,
                    adjacency=None, edge=None):
    """Build a v7 model. config['model']=='base_stgnn' gives the DailyGridAware
    base (v2 architecture) on the same inputs; config['graph_mode']=='dynamic'
    gives the day-grouped message-passing model; otherwise the static v7 model."""
    if config.get("model") == "base_stgnn":
        from src.models.multiscale_stgnn import DailyGridAware
        return DailyGridAware(data, input_dim, future_dim)
    merged = dict(DEFAULT_CONFIG)
    merged.update(config)
    if merged.get("graph_mode") == "dynamic":
        return DynamicSTGNN(data, input_dim, future_dim, merged,
                            embedding=embedding, adjacency=adjacency, edge=edge)
    return ConfigurableSTGNNv7(data, input_dim, future_dim, merged, embedding=embedding)
