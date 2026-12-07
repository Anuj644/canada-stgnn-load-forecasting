"""Read-only, reproducible dataset profiling used by the study notebooks.

No download, model fitting, imputation, or mutation of benchmark inputs occurs here.
Descriptive coverage uses the full archive; feature relationships default to train.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.day_ahead_benchmark import (
    REGIONS, WEATHER, align_weather, hourly_native,
)
from src.data.hfed_loader import _read_hfed_csv, load_config, load_region
from src.data.holiday_client import build_holiday_dataframe
from src.data.regional_timezones import TIMEZONES

BRAZIL_STATIC = {
    "state_id", "total_in_capacity", "total_in_length", "total_out_capacity",
    "total_out_length", "x", "y", "pv_pot", "onw_pot", "ofw_pot",
    "avg_in_efficiency", "avg_out_efficiency",
}
CALENDAR = ["year", "month", "day", "hour", "dayofweek", "weekofyear", "quarter", "is_holiday", "season"]
ECONOMIC = ["GDP (R$ billion)", "GDP per capita (R$)", "Population (millions)", "plant_cap"]
GENERATION = ["pv_value", "on_wind_value", "off_wind_value"]
LEGACY_GENERATION = ["WIND", "SOLAR", "HYDRO", "GAS", "COAL", "DUAL_FUEL", "IMPORT_CABLES", "ON_ISL_WIND"]
SOURCES = [
    ("Brazil V2", "Curated dynamic data and grid", "https://zenodo.org/records/18595751"),
    ("Brazil static", "Static state attributes (separate release)", "https://zenodo.org/records/17175783"),
    ("Brazil electricity/grid", "Open Brazilian Energy Data; upstream source cited by curators", "https://zenodo.org/records/7478165"),
    ("Brazil weather", "INMET observations redistributed via Kaggle; curator aggregation", "https://www.kaggle.com/datasets/gregoryoliveira/brazil-weather-information-by-inmet"),
    ("Brazil economy", "IBGE regional accounts; upstream source cited by authors", "https://www.ibge.gov.br/en/statistics/economic/national-accounts/16855-regional-accounts-of-brazil.html"),
    ("Brazil implementation", "Author's preprocessing and model code", "https://github.com/ugoorji12/Grid-Aware_STGNN_for_Multi-Horizon_Load_Forecasting"),
    ("Canada demand", "Statistics Canada / CCEI HFED", "https://energy-information.canada.ca/en/resources/high-frequency-electricity-data"),
    ("Canada weather", "ECCC hourly station archive", "https://api.weather.gc.ca/collections/climate-hourly"),
    ("Canada holidays", "Nager.Date; project uses cached v3 public holidays", "https://github.com/nager/Nager.Date"),
]


def fingerprint(root, paths):
    rows = []
    for path in dict.fromkeys(Path(p) for p in paths):
        with path.open("rb") as handle:
            digest = hashlib.file_digest(handle, "sha256").hexdigest()
        rows.append({"file": path.relative_to(root).as_posix(), "bytes": path.stat().st_size, "sha256": digest})
    return pd.DataFrame(rows)


def load_brazil(root):
    folder = root / "data/external/grid_aware"
    path = folder / "Updated_dynamic_data.csv"
    frame = pd.read_csv(path, encoding="utf-8")
    frame["time"] = pd.to_datetime(frame.date_time, format="%d/%m/%Y %H:%M", errors="raise")
    frame["entity"] = frame.state.astype(str)
    frame = frame.sort_values(["entity", "time"]).reset_index(drop=True)
    numeric = frame.select_dtypes(include="number").columns.tolist()
    temporal = [c for c in numeric if c not in BRAZIL_STATIC]
    static = pd.read_csv(folder / "static_data.csv")
    edges = pd.read_csv(folder / "grid_df.csv")
    return {
        "frame": frame, "target": "load", "numeric": numeric, "temporal": temporal,
        "static": static, "edges": edges, "timezone": None,
        "paths": [path, folder / "static_data.csv", folder / "grid_df.csv", folder / "data_preprocessing.py"],
    }


def load_canada(root):
    processed_path = root / "data/processed/hfed_processed.parquet"
    old = pd.read_parquet(processed_path)
    weather_path = root / "data/weather/eccc/historical_weather.parquet"
    weather = pd.read_parquet(weather_path)
    if weather.duplicated(["region", "time_utc"]).any():
        raise ValueError("Duplicate cached weather keys; inspect before alignment")
    holiday_path = root / "data/holidays/canada_holidays.json"
    raw_holidays = json.loads(holiday_path.read_text(encoding="utf-8"))
    holidays = build_holiday_dataframe({int(y): v for y, v in raw_holidays.items()}, REGIONS)
    config = load_config(root / "config/config.yaml")
    frames, quality = [], []
    paths = [processed_path, weather_path, holiday_path, root / "config/config.yaml",
             root / "data/weather/eccc/provenance.json"]
    for region in REGIONS:
        historical = old.loc[old.region.eq(region)].set_index("time_utc").sort_index()
        if historical.index.has_duplicates:
            raise ValueError(f"Duplicate processed demand keys: {region}")
        demand = historical.demand_mw
        if region == "NL":
            nl_path = root / "data/hfed/2019-01-01_to_2024-12-31/NL/all.csv"
            native = load_region(region, nl_path.parent.parent, "DEMAND", [])
            demand = hourly_native(native, region)
            paths.append(nl_path)
        fresh_path = root / f"data/external/hfed_holdout_2025/{region}.csv"
        fresh = _read_hfed_csv(fresh_path)
        variable = config["download"]["demand_variables"][region]
        if not fresh.ENERGY_FLOWS.eq(variable).all() or not fresh.UNIT_MEASURE.eq("MW").all():
            raise ValueError(f"Unexpected holdout variable/units: {region}")
        fresh = fresh.rename(columns={"TIME_PERIOD": "time_utc", "OBS_VALUE": "demand_mw"})
        fresh_load = hourly_native(fresh, region)
        combined = pd.concat([demand, fresh_load])
        overlap = int(combined.index.duplicated().sum())
        # Matches the benchmark's historical-first policy for overlapping archives.
        combined = combined.groupby(level=0).first().sort_index()
        negatives = int(combined.lt(0).sum())
        combined = combined.where(combined.ge(0))
        start = pd.Timestamp("2019-01-01").tz_localize(TIMEZONES[region]).tz_convert("UTC").tz_localize(None)
        end = pd.Timestamp("2026-01-01").tz_localize(TIMEZONES[region]).tz_convert("UTC").tz_localize(None)
        index = pd.date_range(start, end, freq="h", inclusive="left")
        frame = combined.reindex(index).rename("demand_mw").to_frame()
        w = weather.loc[weather.region.eq(region)].set_index("time_utc")[WEATHER].sort_index()
        frame[WEATHER] = align_weather(w, index)
        for column in LEGACY_GENERATION:
            frame[column] = historical[column].reindex(index) if column in historical else np.nan
        frame["time"] = index
        local = index.tz_localize("UTC").tz_convert(TIMEZONES[region]).tz_localize(None)
        frame["local_time"] = local
        frame["entity"] = region
        frame["year"], frame["month"], frame["day"] = local.year, local.month, local.day
        frame["hour"], frame["dayofweek"] = local.hour, local.dayofweek
        frame["dayofyear"] = local.dayofyear
        frame["weekofyear"] = local.isocalendar().week.to_numpy(dtype=int)
        frame["quarter"] = local.quarter
        dates = holidays.loc[holidays.region.eq(region), "date"]
        frame["is_holiday"] = np.isin(local.date, dates).astype(int)
        frame["is_weekend"] = (local.dayofweek >= 5).astype(int)
        frame["sin_hour"] = np.sin(local.hour * np.pi / 12)
        frame["cos_hour"] = np.cos(local.hour * np.pi / 12)
        frame["sin_doy"] = np.sin(local.dayofyear * 2 * np.pi / 366)
        frame["cos_doy"] = np.cos(local.dayofyear * 2 * np.pi / 366)
        frames.append(frame.reset_index(drop=True))
        quality.append({"entity": region, "negative_demand_excluded": negatives,
                        "overlapping_hour_keys": overlap, "holdout_raw_rows": len(fresh),
                        "holdout_duplicate_timestamps": int(fresh.time_utc.duplicated().sum())})
        paths.append(fresh_path)
    frame = pd.concat(frames, ignore_index=True)
    return {"frame": frame, "target": "demand_mw", "numeric": frame.select_dtypes(include="number").columns.tolist(),
            "quality": pd.DataFrame(quality), "holidays": holidays, "raw_holidays": raw_holidays,
            "paths": paths, "timezone": TIMEZONES, "config": config,
            "weather_provenance": json.loads((root / "data/weather/eccc/provenance.json").read_text(encoding="utf-8"))}


def study_scope(bundle, dataset, training_only=True):
    frame = bundle["frame"]
    time = frame["local_time"] if "local_time" in frame else frame.time
    cutoff = pd.Timestamp("2019-01-01" if dataset == "brazil" else "2024-01-01")
    return frame.loc[time.lt(cutoff)].copy() if training_only else frame.copy()


def coverage(frame, target):
    """Missing timestamps count against a common observed archive span for Brazil.

    Canadian frames already have the complete requested local-year grid.
    This is archive coverage, not availability after forecast-example filtering.
    """
    first, last = frame.time.min(), frame.time.max()
    rows = []
    for entity, group in frame.groupby("entity", sort=True):
        index = pd.date_range(group.time.min() if "local_time" in frame else first,
                              group.time.max() if "local_time" in frame else last, freq="h")
        duplicate = int(group.time.duplicated().sum())
        if duplicate:
            raise ValueError(f"Duplicate entity-hour keys for {entity}: {duplicate}")
        valid = group.loc[np.isfinite(group[target]), "time"]
        rows.append({"entity": entity, "first_valid": valid.min(), "last_valid": valid.max(),
                     "rows": len(group), "expected_hours": len(index), "valid_demand_hours": len(valid),
                     "missing_demand_pct": 100 * (1 - len(valid) / len(index)),
                     "missing_timestamp_hours": len(index.difference(group.time)), "duplicate_keys": duplicate})
    return pd.DataFrame(rows)


def daily_statistics(frame, target):
    """Compute extrema on complete 24-hour days; exclude DST 23/25-hour days."""
    times = frame.local_time if "local_time" in frame else frame.time
    work = frame[["entity", target]].copy()
    work[target] = work[target].where(np.isfinite(work[target]))
    work["date"] = times.dt.normalize()
    work["hour"] = times.dt.hour
    daily = work.groupby(["entity", "date"])[target].agg(n_rows="size", n_valid="count", peak="max", trough="min", mean="mean")
    daily = daily.loc[daily.n_rows.eq(24) & daily.n_valid.eq(24)].copy()
    valid_work = work.merge(daily.reset_index()[["entity", "date"]], on=["entity", "date"])
    # idxmax selects the first tied maximum; sorted source rows retain chronology.
    at_peak = valid_work.loc[valid_work.groupby(["entity", "date"])[target].idxmax()]
    daily = daily.reset_index().merge(at_peak[["entity", "date", "hour"]].rename(columns={"hour": "peak_hour"}), on=["entity", "date"])
    return daily


def variable_group(name, dataset):
    if name in ["load", "demand_mw"]:
        return "Demand"
    if name in GENERATION + LEGACY_GENERATION:
        return "Generation / interchange"
    if name in WEATHER or name.endswith(("_mean", "_std")):
        return "Weather"
    if name in ECONOMIC:
        return "Economy / capacity"
    if name in BRAZIL_STATIC or name in ["name", "state_name", "state", "region", "entity"]:
        return "Region / static grid"
    if name in ["time", "local_time", "date_time"]:
        return "Time key"
    return "Calendar"


def feature_meaning(name, dataset):
    """Human-readable semantics; retain uncertainty rather than invent units/codes."""
    definitions = {
        "load": "Electricity demand for the Brazilian state at this hour; historical input and future prediction target.",
        "demand_mw": "Electricity demand for the province in MW, standardized from its selected HFED demand/load variable.",
        "state": "Brazilian state or Federal District abbreviation; identifies the geographic unit.",
        "state_name": "Full name of the Brazilian state or Federal District.",
        "name": "Full name of the Brazilian state or Federal District in the static node table.",
        "state_id": "Numerical state identifier; a category, not an ordered physical measurement.",
        "region": "Brazilian macro-region code (for example N or NE)." if dataset == "brazil" else "Canadian province code.",
        "entity": "State/province identifier used to group the study; not an additional measured feature.",
        "date_time": "Hourly timestamp as supplied in the Brazilian file; parsed day-first. The file's timezone has not been established.",
        "time": "Standardized observation timestamp; UTC for Canada, original file clock for Brazil.",
        "time_utc": "Observation timestamp expressed in UTC.",
        "local_time": "Observation timestamp converted to the province's local timezone; used to define local days and calendars.",
        "pv_value": "Solar photovoltaic generation value for the state; distinct from solar resource potential.",
        "on_wind_value": "Onshore wind generation value for the state; distinct from wind resource potential.",
        "off_wind_value": "Offshore wind generation value for the state; distinct from wind resource potential.",
        "pv_pot": "State-level solar photovoltaic resource potential; the precise potential metric and units need upstream verification.",
        "onw_pot": "State-level onshore wind resource potential; the precise potential metric and units need upstream verification.",
        "ofw_pot": "State-level offshore wind resource potential; the precise potential metric and units need upstream verification.",
        "x": "Horizontal map coordinate of the state reference point. Raw values appear projected; the coordinate reference system is unverified.",
        "y": "Vertical map coordinate of the state reference point. Raw values appear projected; the coordinate reference system is unverified.",
        "total_in_capacity": "Curated total capacity of connections directed into the state; aggregation and capacity units require upstream verification.",
        "total_out_capacity": "Curated total capacity of connections directed out of the state; aggregation and capacity units require upstream verification.",
        "total_in_length": "Curated total length of connections directed into the state; aggregation and length units require upstream verification.",
        "total_out_length": "Curated total length of connections directed out of the state; aggregation and length units require upstream verification.",
        "avg_in_efficiency": "Curated average efficiency of incoming connections; weighting/aggregation is not established by this audit.",
        "avg_out_efficiency": "Curated average efficiency of outgoing connections; weighting/aggregation is not established by this audit.",
        "GDP (R$ billion)": "State gross domestic product: the value of goods and services produced. The header's currency scale must be verified against the values.",
        "GDP per capita (R$)": "State GDP per resident, supplied as a yearly economic indicator; currency basis and publication availability require verification.",
        "Population (millions)": "State population estimate. The header says millions, but the observed scale needs verification before conversion.",
        "plant_cap": "State-level electricity plant capacity supplied by the curator; capacity units, technology coverage and reference year need verification.",
        "temperature_c": "Observed air temperature at the selected provincial ECCC station, in degrees Celsius.",
        "relative_humidity": "Observed moisture level relative to saturation at the station's air temperature, expressed as a percentage.",
        "wind_speed": "Observed wind speed at the selected ECCC station, in km/h; divide by 3.6 for m/s.",
        "WIND": "Historical wind generation reported in HFED where available; availability differs by province.",
        "SOLAR": "Historical solar generation reported in HFED where available.",
        "HYDRO": "Historical hydroelectric generation reported in HFED where available.",
        "GAS": "Historical natural-gas-fired electricity generation reported in HFED where available.",
        "COAL": "Historical coal-fired electricity generation reported in HFED where available.",
        "DUAL_FUEL": "Historical generation from dual-fuel electricity facilities as classified by the HFED provider.",
        "IMPORT_CABLES": "Electricity supplied through PEI's import cables; an observed flow, not the cables' rated capacity.",
        "ON_ISL_WIND": "Wind electricity generated on Prince Edward Island.",
        "year": "Calendar year of the observation.",
        "month": "Calendar month number, 1 (January) through 12 (December).",
        "day": "Day of the month, 1 through 31.",
        "hour": "Hour of the day, 0 through 23; province-local in Canada, supplied file clock in Brazil.",
        "dayofweek": "Day of the week, 0 (Monday) through 6 (Sunday); checked against the timestamp.",
        "dayofyear": "Ordinal day within the year, 1 through 365 or 366.",
        "weekofyear": "ISO week number within the week-based year; checked against the timestamp.",
        "quarter": "Calendar quarter: 1 (January–March) through 4 (October–December).",
        "is_holiday": "Binary flag indicating a public holiday. Canadian applicability is province-specific; Brazilian provider/jurisdiction remains unverified.",
        "season": "Curator-supplied season category. The numerical code-to-season mapping is not documented in the available inputs.",
        "is_weekend": "Binary flag: 1 for Saturday/Sunday and 0 for weekdays.",
        "sin_hour": "Sine of hour × 2π/24; paired with cos_hour so adjacent hours around midnight remain close in the encoding.",
        "cos_hour": "Cosine of hour × 2π/24; the second component of cyclical time-of-day encoding.",
        "sin_doy": "Sine of day-of-year × 2π/366; paired with cos_doy to encode annual seasonality.",
        "cos_doy": "Cosine of day-of-year × 2π/366; the second component of cyclical annual encoding.",
        "Source": "Identifier of the connection's source state in the grid file; the current model adds edges in both directions.",
        "Target": "Identifier of the connection's destination state in the grid file; not a forecasting label.",
        "capacity": "Curated transmission capacity associated with the connection; original capacity units and aggregation need verification.",
        "line_eff": "Curated transmission-line efficiency value; retain the supplied scale until upstream definitions are verified.",
        "line_len": "Curated length of the transmission connection; original distance units and aggregation need verification.",
        "line_carrier": "Numerical code for the line's carrier/technology type; the code-to-type mapping needs verification.",
    }
    if name in definitions:
        return definitions[name]
    if name.endswith("_observed"):
        measurement = name.removesuffix("_observed")
        return f"Availability mask for {measurement}: 1 when the measurement exists and 0 when missing, before scaling. Distinguishes missing inputs from real zero values."
    if name.startswith("calendar_"):
        index = int(name.split("_")[-1])
        components = ["sin_hour", "cos_hour", "sin_doy", "cos_doy"]
        if index < 4:
            return feature_meaning(components[index], dataset)
        if index < 11:
            return f"One-hot weekday indicator for {['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday'][index-4]}; 1 on that weekday, otherwise 0."
        if index == 11:
            return feature_meaning("is_holiday", dataset)
    if name.endswith(("_mean", "_std")):
        base, suffix = name.rsplit("_", 1)
        label = base.split(" (")[0]
        weather = {
            "TOTAL HOURLY RAIN": "rainfall accumulated over the hour",
            "ATMOSPHERIC PRESSURE AT STATION LEVEL": "air pressure measured at station elevation",
            "GLOBAL RADIATION": "incoming solar radiation (direct and diffuse)",
            "AIR TEMPERATURE": "air temperature",
            "DEW POINT TEMPERATURE": "temperature at which the air's water vapour would condense",
            "MAXIMUM TEMPERATURE FOR THE LAST HOUR": "highest air temperature recorded during the preceding hour",
            "MINIMUM TEMPERATURE FOR THE LAST HOUR": "lowest air temperature recorded during the preceding hour",
            "REL HUMIDITY FOR THE LAST HOUR": "relative humidity during the hour",
            "WIND DIRECTION": "wind direction; circular-angle encoding needs care",
            "WIND MAXIMUM GUST": "maximum wind-gust speed",
            "WIND SPEED": "wind speed",
        }
        if label in weather:
            aggregation = "Mean" if suffix == "mean" else "Standard deviation"
            return f"{aggregation} across contributing weather-station readings for the state and hour, measuring {weather[label]}. The standard deviation describes spatial variability, not forecast uncertainty."
    raise ValueError(f"Feature meaning has not been documented: {name}")


def field_dictionary(bundle, dataset):
    rows = []
    original = bundle["frame"].drop(columns=["time", "entity"], errors="ignore")
    for name in original:
        group = variable_group(name, dataset)
        if dataset == "brazil":
            usage = "Temporal input in author feature list and current reimplementation" if name in bundle["temporal"] else "Metadata / graph attributes; excluded from temporal input"
            source = "Author-curated V2 file; upstream lineage listed separately"
        else:
            usage = ("Current benchmark measurement" if name in ["demand_mw", *WEATHER]
                     else "Earlier processed archive only; NOT a current benchmark input" if name in LEGACY_GENERATION
                     else "Derived calendar; current encoding uses hour/day-of-year sin-cos, weekday one-hot, holiday flag"
                     if group == "Calendar" else "Join / identification key")
            source = ("Statistics Canada HFED" if name in ["demand_mw", *LEGACY_GENERATION]
                      else "ECCC station observations" if name in WEATHER else "Nager.Date cached v3" if name == "is_holiday"
                      else "Derived from local timestamp / region identity")
        if name in ["load", "demand_mw", *LEGACY_GENERATION]:
            unit = "MW (generation/interchange semantics vary by field)"
        elif name in GENERATION:
            unit = "Release generation values; physical units require upstream verification"
        elif name == "temperature_c":
            unit = "degrees C"
        elif name == "relative_humidity":
            unit = "%"
        elif name == "wind_speed":
            unit = "km/h (ECCC); convert before comparing with Brazil m/s"
        elif name in ECONOMIC:
            unit = "Header unit NOT independently verified; do not rescale from name alone"
        elif group == "Weather":
            unit = "As labelled in original column; aggregation/units inherited from curator"
        elif name in ["x", "y"]:
            unit = "Projected coordinates; CRS not established by this audit"
        else:
            unit = "Categorical / timestamp / numeric; see raw name and checks"
        rows.append({"field": name, "meaning": feature_meaning(name, dataset), "group": group, "dtype": str(original[name].dtype), "units_or_encoding": unit,
                     "source": source, "current_use": usage})
    return pd.DataFrame(rows)


def profile_variable(frame, name, target):
    rows = []
    for entity, group in frame.groupby("entity", sort=True):
        x = pd.to_numeric(group[name], errors="coerce").replace([np.inf, -np.inf], np.nan)
        y = pd.to_numeric(group[target], errors="coerce").replace([np.inf, -np.inf], np.nan)
        both = x.notna() & y.notna()
        varying = both.sum() >= 3 and x[both].nunique() > 1 and y[both].nunique() > 1
        observed = x.dropna()
        rows.append({"entity": entity, "observed": int(x.notna().sum()), "missing_pct": x.isna().mean() * 100,
                     "unique": x.nunique(), "zero_pct_of_observed": x.eq(0).sum() / max(x.notna().sum(), 1) * 100,
                     "min": x.min(), "p01": observed.quantile(.01) if len(observed) else np.nan,
                     "median": observed.median() if len(observed) else np.nan, "mean": x.mean(),
                     "p99": observed.quantile(.99) if len(observed) else np.nan, "max": x.max(), "std": x.std(),
                     "paired_observations": int(both.sum()),
                     "within_region_spearman_with_demand": x[both].corr(y[both], method="spearman") if varying and name != target else np.nan})
    return pd.DataFrame(rows)


def plot_variable(frame, name, target, group):
    """Fixed-seed subsampling for display only; tables always use all scope rows."""
    import matplotlib.pyplot as plt
    work = frame[["entity", "time", name] + ([target] if name != target else [])].copy()
    work[name] = pd.to_numeric(work[name], errors="coerce").replace([np.inf, -np.inf], np.nan)
    fig, axes = plt.subplots(1, 3, figsize=(15, 3.3))
    observed = work[name].dropna()
    if observed.empty:
        for ax in axes:
            ax.text(.5, .5, "No observations in analysis scope", ha="center", va="center", transform=ax.transAxes)
        return fig
    categorical = group == "Calendar" or name in ["state_id", "line_carrier"]
    if categorical and observed.nunique() <= 60:
        observed.value_counts().sort_index().plot.bar(ax=axes[0], color="#147d92")
        axes[0].tick_params(axis="x", labelrotation=75)
    else:
        axes[0].hist(observed, bins=45, color="#147d92")
    axes[0].set_title("Observed values (raw scale)")
    axes[0].set_ylabel("Hourly rows")
    # Plot one representative entity; never pool MW across differently sized regions.
    entity = work.groupby("entity")[name].count().idxmax()
    own = work.loc[work.entity.eq(entity)].set_index("time")[name]
    own.resample("MS").mean().plot(ax=axes[1], color="#147d92")
    axes[1].set_title(f"Monthly mean · {entity}")
    axes[1].set_ylabel(name)
    if name == target:
        work["month"] = frame["local_time"].dt.month if "local_time" in frame else frame.time.dt.month
        means = work.groupby(["entity", "month"])[target].mean().unstack(0)
        # Each line divided by its entity mean; visual pattern comparison only.
        means.div(means.mean()).plot(ax=axes[2], legend=False, alpha=.55)
        axes[2].set_title("Monthly demand / entity mean")
        axes[2].set_ylabel("Ratio")
    elif categorical and observed.nunique() <= 60:
        # Within-entity normalization avoids province size driving the relation.
        norm = frame[target] / frame.groupby("entity")[target].transform("mean")
        grouped = pd.DataFrame({name: frame[name], "relative_demand": norm}).groupby(name).relative_demand.mean()
        grouped.plot.bar(ax=axes[2], color="#e08c36")
        axes[2].set_title("Mean relative demand by category")
        axes[2].tick_params(axis="x", labelrotation=75)
    else:
        points = work.loc[work.entity.eq(entity), [name, target]].dropna()
        points = points.sample(min(len(points), 2500), random_state=42)
        axes[2].scatter(points[name], points[target], s=4, alpha=.2, color="#e08c36")
        axes[2].set_title(f"Demand relationship · {entity}")
        axes[2].set_xlabel(name)
        axes[2].set_ylabel("Demand (MW)")
    fig.tight_layout()
    return fig


def calendar_checks(frame):
    time = frame.local_time if "local_time" in frame else frame.time
    expected = {"year": time.dt.year, "month": time.dt.month, "day": time.dt.day,
                "hour": time.dt.hour, "dayofweek": time.dt.dayofweek,
                "weekofyear": time.dt.isocalendar().week.astype(int), "quarter": time.dt.quarter}
    return pd.DataFrame([{"field": name, "rows_checked": len(frame),
                          "timestamp_mismatches": int(frame[name].ne(values).sum())}
                         for name, values in expected.items() if name in frame])


def release_checks(root):
    folder = root / "data/external/grid_aware"
    rows = []
    record = json.loads((folder / "zenodo_record_v2.json").read_text(encoding="utf-8"))
    old_record = json.loads((folder / "zenodo_record.json").read_text(encoding="utf-8"))
    for path in [folder / "Updated_dynamic_data.csv", folder / "grid_df.csv", folder / "static_data.csv"]:
        source = old_record if path.name == "static_data.csv" else record
        item = next(r for r in source["files"] if r["key"] == path.name)
        with path.open("rb") as handle:
            md5 = hashlib.file_digest(handle, "md5").hexdigest()
        expected = item["checksum"].split(":")[-1]
        rows.append({"file": path.name, "release": source["id"], "expected_md5": expected, "actual_md5": md5, "matches": expected == md5})
    return pd.DataFrame(rows)


def source_table():
    return pd.DataFrame(SOURCES, columns=["dataset", "source", "url"])
