"""Part 2 pass 2: diagnostics on saved Canada artifacts.
- Train-vs-validation per-feature residual correlation (non-transfer check).
- Per-region mean |r| with validation residuals (pooled r is scale-dominated).
- Regularized XGB retest of the groups that hurt in pass 1 (overfit check).
- Combined top groups + paired bootstrap CIs (resampling validation sample-days)."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

JP = "".join(chr(c) for c in (0x30C9, 0x30AD, 0x30E5, 0x30E1, 0x30F3, 0x30C8))
ROOT = Path(r"C:\Users\ragha\OneDrive") / JP / "Projects" / "canada-stgnn-load-forecasting"
OUT = ROOT / "results" / "coherent_daily_v6_signals" / "part2"
sys.path.insert(0, str(ROOT))

res = np.load(OUT / "residuals_canada.npz")
cf = np.load(OUT / "candidate_features_canada.npz")
tg = np.load(OUT / "xgb_targets.npz")
STATES = ["AB", "BC", "NB", "NL", "NS", "ON", "PE", "QC"]

def rows_for(split, prefix):
    resid = res[f"{split}_resid"]; actual = res[f"{split}_actual"]
    n = resid.shape[0]
    horizon = np.tile(np.arange(24), n)
    nodes = tg["reg_tr"] if split == "train" else tg["reg_va"]
    nodes = nodes.reshape(-1, 24)[:, 0]
    region = np.repeat(nodes, 24)
    X = {"horizon": horizon.astype(float)}
    for r in range(8):
        X[f"region_{STATES[r]}"] = (region == r).astype(float)
    for k in cf.files:
        if k.startswith(prefix):
            name = k[len(prefix):]
            v = np.asarray(cf[k], dtype=float)
            X[name] = np.repeat(v, 24) if v.ndim == 1 else v.ravel()
    return pd.DataFrame(X), resid.ravel(), actual.ravel(), region, horizon

Xtr, ytr_res, ytr_act, reg_tr, hor_tr = rows_for("train", "train_")
Xva, yva_res, yva_act, reg_va, hor_va = rows_for("validation", "val_")
med = Xtr.median(numeric_only=True)
Xtr = Xtr.fillna(med); Xva = Xva.fillna(med)
print(f"rows train {Xtr.shape} val {Xva.shape}", flush=True)

feat_cols = [c for c in Xva.columns if c != "horizon" and not c.startswith("region_")]
# train vs validation residual correlation
rows = []
for c in feat_cols:
    r_tr = np.corrcoef(Xtr[c], ytr_res)[0, 1]
    r_va = np.corrcoef(Xva[c], yva_res)[0, 1]
    # per-region mean |r| on validation
    pr = []
    for r in range(8):
        m = reg_va == r
        if m.sum() > 100 and Xva[c][m].std() > 0:
            pr.append(abs(np.corrcoef(Xva[c][m], yva_res[m])[0, 1]))
    rows.append({"feature": c, "r_train": float(r_tr), "r_val": float(r_va),
                 "mean_abs_r_val_per_region": float(np.mean(pr)) if pr else float("nan"),
                 "max_abs_r_val_per_region": float(np.max(pr)) if pr else float("nan")})
cc = pd.DataFrame(rows).sort_values("r_train", key=np.abs, ascending=False)
cc.to_csv(OUT / "feature_correlations_train_vs_val.csv", index=False)
print("top 15 by |r_train| (with validation r):")
print(cc.head(15).to_string(), flush=True)
print("\ntop 15 by mean per-region |r_val|:")
print(cc.sort_values("mean_abs_r_val_per_region", ascending=False).head(15).to_string(), flush=True)

from xgboost import XGBRegressor
CONTEXT = ["horizon"] + [f"region_{s}" for s in STATES]
base_mae = float(np.abs(yva_res).mean())
GROUPS = {
    "demand_long": ["dem_mean48", "dem_mean7d", "dem_std48", "dem_std7d", "dem_trend_24vprior",
                    "dem_wow_growth", "dem_min48", "dem_max48", "dem_slope_6h", "dem_obsfrac_7d"],
    "weather_long": ["temp_mean24", "temp_mean48", "temp_mean7d", "temp_min24", "temp_max24",
                     "temp_trend_6h", "hdd24", "cdd24", "temp_extreme_cold", "temp_extreme_hot",
                     "hum_mean48", "wind_mean48", "wind_max24"],
    "xregion": ["xreg_mean24", "xreg_samehour"],
    "generation_all": [f"gen_{c}_{s}" for c in ("WIND", "SOLAR", "HYDRO", "GAS", "COAL", "DUAL_FUEL", "IMPORT_CABLES", "ON_ISL_WIND") for s in ("mean24", "samehour", "frac")]
                      + ["gen_total_mean24", "gen_total_samehour", "gen_windsolar_mean24", "gen_windsolar_samehour"],
    "cal_holiday_dist": ["cal_days_since_hol", "cal_days_to_hol"],
    "cal_dow_x_hour": [f"cal_dow_{d}" for d in range(7)],
    "cal_weekend": ["cal_is_weekend"],
    "xregion_ON": ["xreg_on_mean24", "xreg_on_samehour"],
}
REG = dict(n_estimators=150, max_depth=3, learning_rate=0.05, subsample=0.7,
           colsample_bytree=0.7, random_state=0, n_jobs=4, tree_method="hist",
           min_child_weight=20, reg_lambda=10.0)
print("\n== regularized retest (150 trees, depth 3, min_child 20, lambda 10) ==", flush=True)
for gname in ("demand_long", "weather_long", "generation_all", "xregion", "cal_holiday_dist"):
    cols = CONTEXT + GROUPS[gname]
    m = XGBRegressor(**REG)
    m.fit(Xtr[cols], ytr_res)
    p = m.predict(Xva[cols])
    mae = float(np.abs(yva_res - p).mean())
    print(f"REG {gname}: val MAE {mae:.2f} (delta {mae-base_mae:+.2f})", flush=True)

# combined runs (standard params) + bootstrap CIs, resampling validation sample-days
STD = dict(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8,
           colsample_bytree=0.8, random_state=0, n_jobs=4, tree_method="hist")
n_val_samples = len(yva_res) // 24
rng = np.random.RandomState(0)
def boot_ci(base_abs, corr_abs, n_boot=1000):
    # per-sample-day MAE difference, resample days
    d = (corr_abs - base_abs).reshape(n_val_samples, 24).mean(axis=1)
    boots = [rng.choice(d, size=n_val_samples, replace=True).mean() for _ in range(n_boot)]
    return float(np.mean(d)), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))

combos = {
    "context_only": CONTEXT,
    "cal_dow_x_hour": CONTEXT + GROUPS["cal_dow_x_hour"],
    "cal_weekend": CONTEXT + GROUPS["cal_weekend"],
    "combo_cal": CONTEXT + GROUPS["cal_dow_x_hour"] + GROUPS["cal_weekend"],
    "combo_cal_xregON": CONTEXT + GROUPS["cal_dow_x_hour"] + GROUPS["cal_weekend"] + GROUPS["xregion_ON"],
}
preds = {}
base_abs = np.abs(yva_res)
for label, cols in combos.items():
    m = XGBRegressor(**STD)
    m.fit(Xtr[cols], ytr_res)
    p = m.predict(Xva[cols])
    preds[label] = p
    mae = float(np.abs(yva_res - p).mean())
    mean_d, lo, hi = boot_ci(base_abs, np.abs(yva_res - p))
    print(f"BOOT {label}: val MAE {mae:.2f} delta {mae-base_mae:+.2f} MW, paired 95% CI [{lo:+.2f}, {hi:+.2f}]", flush=True)
np.savez_compressed(OUT / "pass2_combo_preds.npz", **{k: v for k, v in preds.items()}, yva_res=yva_res)
print("DONE PASS2", flush=True)
