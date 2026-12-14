"""Improvement matrix (items 1, 5): every graph variant has both controls."""
from scripts.improvements_matrix import CACHES, improvement_matrix


def test_every_variant_has_identity_and_no_mp_controls():
    matrix = improvement_matrix()
    names = {e["name"] for e in matrix}
    for entry in matrix:
        if entry["name"].endswith(("_identity", "_no_mp")):
            continue
        assert f"{entry['name']}_identity" in names
        assert f"{entry['name']}_no_mp" in names


def test_controls_differ_only_in_the_graph_axis():
    by_name = {e["name"]: e for e in improvement_matrix()}
    base = by_name["dyn_gcn_intertie_avail"]["config"]
    identity = by_name["dyn_gcn_intertie_avail_identity"]["config"]
    no_mp = by_name["dyn_gcn_intertie_avail_no_mp"]["config"]
    assert identity["mp_adj"] == "identity" and identity["graph_mode"] == "dynamic"
    assert no_mp["graph_mode"] == "static"
    for key in ("mp_layer", "availability_safe", "eve_interact"):
        assert base[key] == identity[key] == no_mp[key]


def test_matrix_covers_all_improvement_axes():
    matrix = improvement_matrix()
    names = {e["name"] for e in matrix}
    assert "dyn_gcn_intertie_avail" in names            # item 1
    assert "dyn_gcn_intertie_avail_quality" in names    # item 2
    assert "dyn_gcn_intertie_avail_hist168" in names    # item 5 window
    assert "dyn_gcn_geo_avail" in names                 # item 5 geographic
    assert "dyn_gcn_resid_avail" in names               # item 5 correlation
    assert all(e["cache"] in CACHES for e in matrix)
    assert all(e["config"]["availability_safe"] for e in matrix)
