"""Part 2 step 3b: Brazil level-E SUBSET test via the same XGB residual-corrector
protocol as Canada. Corrector trained on TRAIN residuals, evaluated on VALIDATION.
Features come from the already-built `extra` array (history window, issue-time-safe).
Also verifies GDP/population/plant_cap are static per state (no daily variation)."""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd

JP = "".join(chr(c) for c in (0x30C9, 0x30AD, 0x30E5, 0x30E1, 0x30F3, 0x30C8))
ROOT = Path(r"C:\Users\ragha\OneDrive") / JP / "Projects" / "canada-stgnn-load-forecasting"
OUT = ROOT / "results" / "coherent_daily_v6_signals" / "part2"
sys.path.insert(0, str(ROOT))
from src.data.coherent_benchmark_v5 import prepare

res = np.load(OUT / "residuals_brazil.npz")
data = prepare(ROOT, "brazil", ROOT / "data/processed/coherent_daily_v5/brazil")
states = list(data["states"]); extra_names = list(data["extra_features"])
print("brazil states:", len(states), states, flush=True)
extra = data["extra"]  # (n,24,39) standardized history values
print("extra shape:", extra.shape, flush=True)
nodes_all = data["nodes"]
for name in ("GDP (R$ billion)", "GDP per capita (R$)", "Population (millions)", "plant_cap"):
    j = extra_names.index(name)
    col = extra[:, 0, j]
    within = [float(col[nodes_all == i].std()) for i in range(len(states))]
    print(f"STATIC CHECK {name}: max within-state std = {max(within):.6f} (0 => constant per state)", flush=True)

j = np.where(np.arange(24) <= 22, np.arange(24) + 1, 0)  # same-hour slot

def feats_for(split):
    ids = data["splits"][split]
    ex = extra[ids]
    n = len(ids)
    F = {}
    def resolve(name):
        if name in extra_names:
            return name
        suffix = name.rsplit("_", 1)[-1]
        cands = [e for e in extra_names if e.startswith(name.split(" (")[0]) and e.endswith("_" + suffix)]
        if len(cands) != 1:
            raise ValueError(f"ambiguous/missing extra column for {name!r}: {cands}")
        return cands[0]
    def col(name):
        return ex[:, :, extra_names.index(resolve(name))]
    def mean24(name):
        return np.nanmean(col(name), axis=1)
    def samehour(name):
        return col(name)[np.arange(n)[:, None], j[None, :]]
    NAME_MAP = {
        "pv_value": "pv", "on_wind_value": "onwind", "off_wind_value": "offwind",
        "TOTAL HOURLY RAIN (mm)_mean": "rain",
        "ATMOSPHERIC PRESSURE AT STATION LEVEL (mB)_mean": "pressure",
        "GLOBAL RADIATION (KJ/m┬▓)_mean": "radiation",
        "DEW POINT TEMPERATURE (┬░C)_mean": "dewpoint",
        "MAXIMUM TEMPERATURE FOR THE LAST HOUR (┬░C)_mean": "tmax",
        "MINIMUM TEMPERATURE FOR THE LAST HOUR (┬░C)_mean": "tmin",
        "WIND MAXIMUM GUST (m/s)_mean": "gust",
        "WIND DIRECTION (gr)_mean": "winddir",
    }
    for name, key in NAME_MAP.items():
        F[f"br_{key}_mean24"] = mean24(name)
        F[f"br_{key}_samehour"] = samehour(name)
    for name, key in (("GDP (R$ billion)", "gdp"), ("GDP per capita (R$)", "gdppc"),
                      ("Population (millions)", "pop"), ("plant_cap", "plantcap")):
        F["br_" + key] = col(name)[:, 0]
    F["br_windsolar_mean24"] = mean24("pv_value") + mean24("on_wind_value") + mean24("off_wind_value")
    F["br_windsolar_samehour"] = samehour("pv_value") + samehour("on_wind_value") + samehour("off_wind_value")
    F["br_season"] = col("season")[:, 0]
    F["br_weekofyear"] = col("weekofyear")[:, 0]
    return F, nodes_all[ids]

f_tr, nodes_tr = feats_for("train")
f_va, nodes_va = feats_for("validation")

def rows_for(split, feats, nodes):
    resid = res[f"{split}_resid"]; actual = res[f"{split}_actual"]
    n = resid.shape[0]
    horizon = np.tile(np.arange(24), n)
    region = np.repeat(nodes, 24)
    X = {"horizon": horizon.astype(float)}
    for r in range(len(states)):
        X[f"region_{states[r]}"] = (region == r).astype(float)
    for name, v in feats.items():
        v = np.asarray(v, dtype=float)
        X[name] = np.repeat(v, 24) if v.ndim == 1 else v.ravel()
    return pd.DataFrame(X), resid.ravel(), actual.ravel(), region, horizon

Xtr, ytr_res, ytr_act, reg_tr, hor_tr = rows_for("train", f_tr, nodes_tr)
Xva, yva_res, yva_act, reg_va, hor_va = rows_for("validation", f_va, nodes_va)
med = Xtr.median(numeric_only=True)
Xtr = Xtr.fillna(med); Xva = Xva.fillna(med)
print(f"brazil train rows {Xtr.shape}, val rows {Xva.shape}", flush=True)

corr_rows = []
for c in [c for c in Xva.columns if not c.startswith("region_") and c != "horizon"]:
    corr_rows.append({"feature": c, "r_residual": float(np.corrcoef(Xva[c], yva_res)[0, 1]),
                      "r_demand": float(np.corrcoef(Xva[c], yva_act)[0, 1])})
corr = pd.DataFrame(corr_rows).sort_values("r_residual", key=np.abs, ascending=False)
corr.to_csv(OUT / "feature_correlations_brazil.csv", index=False)
print(corr.to_string(), flush=True)

from xgboost import XGBRegressor
CONTEXT = ["horizon"] + [f"region_{s}" for s in states]
base_mae = float(np.abs(yva_res).mean())
print(f"\nbrazil base validation MAE (uncorrected): {base_mae:.2f} MW", flush=True)

GROUPS = {
    "brazil_wind_solar": ["br_pv_mean24", "br_pv_samehour", "br_onwind_mean24", "br_onwind_samehour",
                          "br_offwind_mean24", "br_offwind_samehour", "br_windsolar_mean24", "br_windsolar_samehour"],
    "brazil_dewpoint": ["br_dewpoint_mean24", "br_dewpoint_samehour", "br_tmax_mean24", "br_tmax_samehour",
                        "br_tmin_mean24", "br_tmin_samehour"],
    "brazil_weather_sub": ["br_rain_mean24", "br_rain_samehour", "br_pressure_mean24", "br_pressure_samehour",
                           "br_radiation_mean24", "br_radiation_samehour", "br_gust_mean24", "br_gust_samehour",
                           "br_winddir_mean24", "br_winddir_samehour"],
    "brazil_static": ["br_gdp", "br_gdppc", "br_pop", "br_plantcap"],
    "brazil_season": ["br_season", "br_weekofyear"],
}

def run_xgb(cols, label):
    m = XGBRegressor(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8,
                     colsample_bytree=0.8, random_state=0, n_jobs=4, tree_method="hist")
    m.fit(Xtr[cols], ytr_res)
    p = m.predict(Xva[cols])
    mae = float(np.abs(yva_res - p).mean())
    print(f"{label}: val MAE {mae:.2f} (delta {mae-base_mae:+.2f}, {(mae-base_mae)/base_mae*100:+.2f}%)", flush=True)
    return {"group": label, "features": ";".join(cols), "n_features": len(cols),
            "val_mae": mae, "delta_vs_base": mae - base_mae, "pct_vs_base": (mae - base_mae) / base_mae * 100}

results = [run_xgb(CONTEXT, "context_only")]
for gname, cols in GROUPS.items():
    cols = [c for c in cols if c in Xtr.columns]
    if cols:
        results.append(run_xgb(CONTEXT + cols, gname))
all_sub = sorted(set(sum([GROUPS["brazil_wind_solar"], GROUPS["brazil_dewpoint"], GROUPS["brazil_weather_sub"]], [])))
results.append(run_xgb(CONTEXT + all_sub, "brazil_all_subsets"))
pd.DataFrame(results).to_csv(OUT / "xgb_results_brazil.csv", index=False)
print("DONE BRAZIL", flush=True)
