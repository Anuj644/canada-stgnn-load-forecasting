"""Improvement-round experiment matrix (dev branch only, torch-free).

One entry per (config, cache) pair so the matrix can be listed and tested
without a GPU stack. Every graph variant ships with the same fixed-machinery
controls as the v7 ablation rule: identity adjacency (message passing with
no cross-region flow) and no message passing (static architecture). A
component earns its place only if removing it worsens Canada test MAE.

Caches are protocol-v8 builds (src/data/coherent_benchmark_v8.py):
- v8_avail: history-only eligibility + DST days included.
- v8_avail_quality: v8_avail + graded quality column 28.
- v8_hist168: v8_avail with a 168-hour input window.
"""
from __future__ import annotations

CACHES = {
    "v8_avail": {"require_complete_targets": False, "dst_days": "include"},
    "v8_avail_quality": {"require_complete_targets": False, "dst_days": "include",
                         "quality_channel": True},
    "v8_hist168": {"require_complete_targets": False, "dst_days": "include",
                   "history_hours": 168},
}

# Winner configuration from the published v7 round, as the base every
# improvement variant modifies one axis of.
WINNER = {"graph_mode": "dynamic", "mp_layer": "gcn", "mp_adj": "intertie",
          "availability_safe": True, "eve_interact": True}


def _variant(name, cache, **over):
    config = dict(WINNER)
    config.update(over)
    config["name"] = name
    return {"name": name, "cache": cache, "config": config}


def _with_controls(name, cache, **over):
    """Graph variant plus its identity and no-message-passing controls."""
    return [
        _variant(name, cache, **over),
        _variant(f"{name}_identity", cache, **{**over, "mp_adj": "identity"}),
        _variant(f"{name}_no_mp", cache, **{**over, "graph_mode": "static"}),
    ]


def improvement_matrix():
    """Deduplicated [(name, cache, config)] list for the improvement round."""
    entries = []
    # Item 1: availability-safe intertie model vs its controls. The identity
    # and no-mp controls under the SAME corrected protocol are what make the
    # re-measured graph benefit interpretable.
    entries += _with_controls("dyn_gcn_intertie_avail", "v8_avail")
    # Item 2: graded quality channel on top of the availability-safe model.
    entries += _with_controls("dyn_gcn_intertie_avail_quality",
                              "v8_avail_quality", quality_channel=True)
    # Item 5a: 168-hour input window.
    entries += _with_controls("dyn_gcn_intertie_avail_hist168",
                              "v8_hist168", history_hours=168)
    # Item 5b: geographic graph (existing v7 adjacency, corrected protocol).
    entries += _with_controls("dyn_gcn_geo_avail", "v8_avail", mp_adj="geo")
    # Item 5c: demand-correlation graph (train-residual correlations, as in
    # the v7 'resid' adjacency; built from train only by build_graphs_v7).
    entries += _with_controls("dyn_gcn_resid_avail", "v8_avail", mp_adj="resid")
    seen, unique = set(), []
    for entry in entries:
        key = (entry["name"], entry["cache"])
        if key not in seen:
            seen.add(key)
            unique.append(entry)
    return unique
