"""Per-region x month sample counts + which Sep dates are missing per region."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "coherent_daily_2026_full"
frame = pd.read_parquet(OUT / "canada" / "dyn_gcn_intertie" / "D" / "seed_42" / "predictions_test2026full.parquet")
samples = frame.drop_duplicates(["state", "forecast_date"]).copy()
samples["forecast_date"] = pd.to_datetime(samples["forecast_date"])
samples["month"] = samples["forecast_date"].dt.strftime("%Y-%m")
pivot = samples.pivot_table(index="state", columns="month", values="forecast_date",
                            aggfunc="count", fill_value=0)
print(pivot.to_string())
print()
print("ROW TOTALS (per region):")
print(pivot.sum(axis=1).to_string())
print()
print("COLUMN TOTALS (per month):")
print(pivot.sum(axis=0).to_string())
print()
print("SEP MISSING DATES PER REGION (requested Sep 1-30, excl none):")
sep_days = pd.date_range("2026-09-01", "2026-09-30", freq="D")
for state in sorted(samples["state"].unique()):
    have = set(samples.loc[samples["state"].eq(state) & samples["month"].eq("2026-09"), "forecast_date"])
    missing = [str(d.date()) for d in sep_days if d not in have]
    print(f"{state}: n={len(have)} missing={missing}")
print()
print("JAN MISSING DATES PER REGION (for contrast):")
jan_days = pd.date_range("2026-01-01", "2026-01-31", freq="D")
for state in sorted(samples["state"].unique()):
    have = set(samples.loc[samples["state"].eq(state) & samples["month"].eq("2026-01"), "forecast_date"])
    missing = [str(d.date()) for d in jan_days if d not in have]
    print(f"{state}: n={len(have)} missing={missing}")
