"""v7 smoke test (run on the laptop BEFORE the plan is frozen).

Loads the v5 Canada cache, builds the v7 graphs, constructs every Stage-A
config's model, and runs one forward + backward step on a small batch
(static: 8 samples; dynamic: 1 day-group). Verifies output shapes, finite
values, and gradients. Also exercises make_day_index / gather_day_batch and
a Brazil dynamic forward (N=27). Exits non-zero on any failure. No training,
no plan.json, no test predictions.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.coherent_benchmark_v5 import prepare
from scripts.run_coherent_benchmark_v7 import (
    SCREEN_CONFIGS, load_embeddings, load_graphs, build_model, tensor_inputs,
    make_day_index, gather_day_batch, loss_value)
from scripts.build_graphs_v7 import build as build_graphs

OUT = ROOT / "results/coherent_daily_v7"
torch.set_num_threads(4)
device = "cuda" if torch.cuda.is_available() else "cpu"
print(json.dumps({"device": device, "cuda": torch.cuda.is_available()}), flush=True)

load_embeddings()
data = prepare(ROOT, "canada", ROOT / "data/processed/coherent_daily_v5/canada")
print(json.dumps({"dataset": "canada", "states": list(data["states"]),
                  "dynamic_shape": list(data["dynamic"].shape)}), flush=True)
build_graphs(OUT / "graphs")
load_graphs(OUT)

for config in SCREEN_CONFIGS:
    name = config["name"]
    tensors, names = tensor_inputs(data, "D", config, device)
    x, future, y, anchor, anchor_w, nodes = tensors
    model = build_model(config, data, x.shape[-1], future.shape[-1], device)
    model.train()
    if config.get("graph_mode") == "dynamic":
        ids = np.asarray(data["splits"]["train"][:64])
        day_pos, _ = make_day_index(data, ids)
        assert day_pos.shape[1] == len(data["states"])
        local = (x[torch.as_tensor(ids, device=device)],
                 future[torch.as_tensor(ids, device=device)],
                 y[torch.as_tensor(ids, device=device)],
                 anchor[torch.as_tensor(ids, device=device)])
        xb, fb, yb, ab, present = gather_day_batch(local, day_pos, np.arange(min(2, len(day_pos))))
        pred = model(xb, fb, ab, present)
        assert pred.shape == ab.shape, (name, pred.shape, ab.shape)
        assert torch.isfinite(pred).all()
        loss = loss_value(pred, yb, present)
        loss.backward()
        grads = [p.grad for p in model.parameters() if p.requires_grad]
        assert grads and all(g is not None and torch.isfinite(g).all() for g in grads), name
        print(json.dumps({"config": name, "mode": "dynamic", "batch": list(xb.shape),
                          "pred_shape": list(pred.shape), "loss": float(loss)}), flush=True)
    else:
        idx = torch.arange(8, device=device)
        if config.get("model") == "base_stgnn":
            pred = model(x[idx], nodes[idx], future[idx], anchor[idx])
        else:
            pred = model(x[idx], nodes[idx], future[idx], anchor[idx], anchor_w[idx])
        assert pred.shape == (8, 24), (name, pred.shape)
        assert torch.isfinite(pred).all()
        loss = loss_value(pred, y[idx], torch.ones(8, device=device))
        loss.backward()
        grads = [p.grad for p in model.parameters() if p.requires_grad]
        assert grads and all(g is not None and torch.isfinite(g).all() for g in grads), name
        print(json.dumps({"config": name, "mode": "static", "pred_shape": list(pred.shape),
                          "loss": float(loss),
                          "params": sum(p.numel() for p in model.parameters() if p.requires_grad)}), flush=True)
    del model
    torch.cuda.empty_cache() if device == "cuda" else None

# Brazil dynamic forward (N=27, GINE edge_dim=4) for the two edge-sensitive configs.
data_br = prepare(ROOT, "brazil", ROOT / "data/processed/coherent_daily_v5/brazil")
by_name = {c["name"]: c for c in SCREEN_CONFIGS}
for name in ["dyn_gine_geo", "dyn_gcn_learned", "dyn_gcn_resid"]:
    config = by_name[name]
    tensors, _ = tensor_inputs(data_br, "D", config, device)
    x, future, y, anchor, anchor_w, nodes = tensors
    model = build_model(config, data_br, x.shape[-1], future.shape[-1], device)
    model.train()
    ids = np.asarray(data_br["splits"]["train"][:54])
    day_pos, _ = make_day_index(data_br, ids)
    local = (x[torch.as_tensor(ids, device=device)],
             future[torch.as_tensor(ids, device=device)],
             y[torch.as_tensor(ids, device=device)],
             anchor[torch.as_tensor(ids, device=device)])
    xb, fb, yb, ab, present = gather_day_batch(local, day_pos, np.arange(1))
    pred = model(xb, fb, ab, present)
    assert pred.shape == ab.shape and torch.isfinite(pred).all(), name
    loss = loss_value(pred, yb, present)
    loss.backward()
    print(json.dumps({"config": name, "dataset": "brazil", "mode": "dynamic",
                      "batch": list(xb.shape), "loss": float(loss)}), flush=True)
    del model
    torch.cuda.empty_cache() if device == "cuda" else None

# Batching-equivalence check: the vectorised MP layer must match the same
# layer applied one timestep at a time (the pre-optimisation formulation).
from src.models.stgnn_v7 import _MessagePassing
torch.manual_seed(7)
for kind, edge_dim in [("gcn", 0), ("gat", 0), ("gine", 2)]:
    layer = _MessagePassing(16, kind, 5, edge_dim=edge_dim).to(device)
    layer.eval()
    h = torch.randn(2, 6, 5, 16, device=device)
    adj_raw = torch.tensor([[0., 1., 0., 1., 0.], [1., 0., 1., 0., 0.], [0., 1., 0., 0., 1.],
                            [1., 0., 0., 0., 1.], [0., 0., 1., 1., 0.]], device=device)
    present = torch.tensor([[1., 1., 1., 0., 1.], [1., 1., 0., 1., 1.]], device=device)
    edge = torch.randn(5, 5, edge_dim, device=device) if edge_dim else torch.zeros(5, 5, 0, device=device)
    adj_norm = torch.eye(5, device=device)[None].expand(2, 5, 5).clone()
    with torch.inference_mode():
        full = layer(h, adj_norm=adj_norm, adj_raw=adj_raw, present=present, edge=edge)
        parts = [layer(h[:, t:t + 1], adj_norm=adj_norm, adj_raw=adj_raw,
                       present=present, edge=edge) for t in range(6)]
        sliced = torch.cat(parts, dim=1)
    diff = float((full - sliced).abs().max())
    print(json.dumps({"mp_equivalence": kind, "max_abs_diff": diff}), flush=True)
    assert diff < 1e-5, (kind, diff)

print("SMOKE OK")
