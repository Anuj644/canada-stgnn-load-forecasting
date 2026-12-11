"""Build the v7 adjacency matrices BEFORE any v7 training (prepare stage).

Writes results/coherent_daily_v7/graphs/graphs.json + graphs.md. Deterministic:
same inputs give byte-identical output, so the frozen plan.json can hash it.

Graphs per dataset:
- geo: binary edges from the v5 cache's edge_index (geographic, distance<=2000km
  for Canada; the paper's transmission graph for Brazil).
- intertie: REAL transmission interconnections.
  Canada: transfer capabilities (MW) from Natural Resources Canada,
  "Powering Canada Strong: A National Strategy for an Electrified Canadian
  Economy" (May 2026), Figure 5 text description (total transfer capability):
    BC->AB 800, AB->BC 1000  -> BC-AB 900 (symmetric mean)
    ON<->QC 1970            -> ON-QC 1970
    QC->NB 1029, NB->QC 785 -> QC-NB 907
    NB->PE 300, PE->NB 170  -> NB-PE 235
    NB->NS 150, NS->NB 194  -> NB-NS 172
    NS<->NL 475             -> NS-NL 475
  NL->QC 5428 is EXCLUDED on purpose: it is Labrador (Churchill Falls)
  generation export flowing through Quebec, not an interconnection of the
  island grid whose demand HFED measures; the island connects via NS-NL
  (Maritime Link). ON-NB is NOT included: no direct tie exists (power flows
  via QC). This corrects the in-repo DOCUMENTED_INTERCONNECTIONS list in
  src/models/stgnn/graph_builder.py, which includes ON-NB ("indirect but
  balanced"), mislabels NB-NS as the Maritime Link, and omits NS-NL.
  Brazil: the paper's own transmission graph (binary edges from edge_index);
  the cache's edge_features carry capacity/line_len but are RobustScaler-
  standardised, so raw capacities are not recoverable — binary is used.
- resid: edges from TRAIN-residual correlations of the v5 winner
  (mae_eve_interact, level D, seed-mean predictions). Daily-mean residual per
  region on TRAIN only (never validation or test), Pearson r across days,
  edge where |r| >= 0.3, weight |r|. Source files:
  results/coherent_daily_v6_signals/part2/residuals_{canada,brazil}.npz
  (train_resid + train_ids; region per sample from the v5 cache nodes array).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.coherent_benchmark_v5 import prepare, hash_file  # noqa: E402

# NRCan "Powering Canada Strong" (May 2026), Figure 5: symmetric means of the
# directional total transfer capabilities, MW. See module docstring for the
# NL-QC exclusion and the ON-NB correction.
CANADA_INTERTIE_MW = {
    ("BC", "AB"): 900.0,
    ("ON", "QC"): 1970.0,
    ("QC", "NB"): 907.0,
    ("NB", "PE"): 235.0,
    ("NB", "NS"): 172.0,
    ("NS", "NL"): 475.0,
}
INTERTIE_SOURCE = ("Natural Resources Canada, 'Powering Canada Strong: A National "
                   "Strategy for an Electrified Canadian Economy' (May 2026), Figure 5 "
                   "text description (total transfer capability in MW). "
                   "https://natural-resources.canada.ca/energy-sources/electricity-infrastructure/"
                   "powering-canada-strong-national-strategy-electrified-canadian-economy")
RESID_THRESHOLD = 0.3


def _edges(matrix, states):
    return [[states[i], states[j]] for i in range(len(states)) for j in range(i + 1, len(states))
            if matrix[i, j] > 0]


def _geo_matrix(data):
    n = len(data["states"])
    mat = np.zeros((n, n), dtype=np.float32)
    for a, b in np.asarray(data["edge_index"]).T:
        mat[int(a), int(b)] = 1.0
    np.fill_diagonal(mat, 0.0)
    return mat


def _resid_matrix(dataset, data):
    """Train-residual daily-mean correlation matrix (regions x regions)."""
    src = ROOT / f"results/coherent_daily_v6_signals/part2/residuals_{dataset}.npz"
    if not src.exists():
        raise FileNotFoundError(f"v6 signal residuals missing: {src}")
    z = np.load(src)
    states = [str(s) for s in z["states"]]
    assert states == list(data["states"]), f"state order mismatch for {dataset}: {states} vs {list(data['states'])}"
    ids = z["train_ids"]
    resid = np.asarray(z["train_resid"], dtype=np.float64)  # (S, 24)
    nodes = np.asarray(data["nodes"])[ids]
    daily_mean = resid.mean(axis=1)  # one value per (region, day) sample
    records = data["records"].iloc[ids]
    frame = pd.DataFrame({"date": pd.to_datetime(records["forecast_date"]).dt.date,
                          "state": [states[n] for n in nodes], "resid": daily_mean})
    wide = frame.pivot_table(index="date", columns="state", values="resid")
    corr = wide.corr(method="pearson", min_periods=30).reindex(index=states, columns=states)
    corr = np.nan_to_num(corr.to_numpy(dtype=np.float64), nan=0.0)
    np.fill_diagonal(corr, 0.0)
    mat = np.where(np.abs(corr) >= RESID_THRESHOLD, np.abs(corr), 0.0).astype(np.float32)
    np.fill_diagonal(mat, 0.0)
    return corr.astype(np.float32), mat, {"n_train_days": int(wide.shape[0]),
                                          "n_train_samples": int(len(ids)),
                                          "min_periods": 30}


def build(output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    graphs = {}
    lines = ["# ITEC 5205 v7 — adjacency matrices", ""]
    for dataset in ["canada", "brazil"]:
        cache = ROOT / f"data/processed/coherent_daily_v5/{dataset}"
        data = prepare(ROOT, dataset, cache)
        states = list(data["states"])
        entry = {"states": states}
        geo = _geo_matrix(data)
        entry["geo"] = {"matrix": geo.tolist(), "edges": _edges(geo, states),
                        "source": "v5 cache edge_index (geographic <=2000km for Canada; paper transmission graph for Brazil)"}
        if dataset == "canada":
            n = len(states)
            inter = np.zeros((n, n), dtype=np.float32)
            idx = {s: i for i, s in enumerate(states)}
            for (a, b), mw in CANADA_INTERTIE_MW.items():
                inter[idx[a], idx[b]] = mw
                inter[idx[b], idx[a]] = mw
            entry["intertie"] = {"matrix": inter.tolist(), "edges": _edges(inter, states),
                                 "weights_mw": {f"{a}-{b}": mw for (a, b), mw in CANADA_INTERTIE_MW.items()},
                                 "source": INTERTIE_SOURCE,
                                 "excluded": {"NL-QC 5428 MW": "Labrador (Churchill Falls) generation export, not an island-grid interconnection; island connects via NS-NL (Maritime Link)."},
                                 "corrected_vs_repo": "ON-NB not included (no direct tie; flows via QC); NB-NS is the NB-NS tie (not the Maritime Link); NS-NL included (Maritime Link 475 MW). In-repo list: src/models/stgnn/graph_builder.py DOCUMENTED_INTERCONNECTIONS."}
        else:
            entry["intertie"] = {"matrix": geo.tolist(), "edges": _edges(geo, states),
                                 "source": "Paper transmission graph (binary edges from v5 cache edge_index); raw capacities not recoverable from RobustScaler-standardised edge_features."}
        corr, resid, resid_meta = _resid_matrix(dataset, data)
        entry["resid"] = {"matrix": resid.tolist(), "edges": _edges(resid, states),
                          "corr_matrix": corr.tolist(), "threshold": RESID_THRESHOLD,
                          "source": "TRAIN daily-mean residuals of v5 mae_eve_interact (level D, seed-mean), results/coherent_daily_v6_signals/part2/residuals_<dataset>.npz",
                          **resid_meta}
        graphs[dataset] = entry
        lines += [f"## {dataset} ({', '.join(states)})", "",
                  f"- geo: {len(entry['geo']['edges'])} undirected edges: {entry['geo']['edges']}",
                  f"- intertie: {len(entry['intertie']['edges'])} undirected edges: {entry['intertie']['edges']}",
                  f"- resid (|r| >= {RESID_THRESHOLD}, train only): {len(entry['resid']['edges'])} undirected edges: {entry['resid']['edges']}",
                  f"  train days in correlation: {resid_meta['n_train_days']}, train samples: {resid_meta['n_train_samples']}", ""]
        print(json.dumps({"dataset": dataset, "geo_edges": len(entry["geo"]["edges"]),
                          "intertie_edges": len(entry["intertie"]["edges"]),
                          "resid_edges": len(entry["resid"]["edges"])}), flush=True)
    (output / "graphs.json").write_text(json.dumps(graphs, indent=2), encoding="utf-8")
    (output / "graphs.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"graphs_sha256": hash_file(output / "graphs.json")}), flush=True)
    return graphs


if __name__ == "__main__":
    build(ROOT / "results/coherent_daily_v7/graphs")
