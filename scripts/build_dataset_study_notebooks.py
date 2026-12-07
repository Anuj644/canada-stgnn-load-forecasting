"""Build the three executable dataset-study notebooks from local source schemas.

Run from the repository root. Building does not execute notebook cells or fetch data.
Execute with scripts/execute_dataset_study.py or Jupyter's Run All.
"""
from pathlib import Path
import sys
import argparse

import nbformat as nbf
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data.dataset_study import CALENDAR, ECONOMIC, GENERATION, LEGACY_GENERATION, WEATHER, variable_group

OUT = ROOT / "notebooks"
OUT.mkdir(exist_ok=True)
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--only", nargs="*", help="Regenerate only these notebook filenames, preserving other executed notebooks")
ARGS = parser.parse_args()


def md(text):
    return nbf.v4.new_markdown_cell(text.strip())


def code(text):
    return nbf.v4.new_code_cell(text.strip())


SETUP = '''
from pathlib import Path
import sys, json, platform
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display, Markdown
from matplotlib_inline.backend_inline import configure_inline_support
plt.switch_backend('module://matplotlib_inline.backend_inline')
configure_inline_support(get_ipython(), 'inline')

ROOT = Path.cwd().resolve()
if not (ROOT / 'src').exists():
    ROOT = next(p for p in ROOT.parents if (p / 'src/data/dataset_study.py').exists())
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src.data.dataset_study import *
pd.set_option('display.max_columns', 20)
pd.set_option('display.max_colwidth', 100)
plt.rcParams.update({'figure.dpi': 95, 'axes.spines.top': False, 'axes.spines.right': False})
OUTPUT = ROOT / 'notebooks/outputs/dataset_study'
OUTPUT.mkdir(parents=True, exist_ok=True)
print('Repository:', ROOT)
print('Python:', platform.python_version(), '| pandas:', pd.__version__, '| NumPy:', np.__version__)
'''

SCOPE = '''
# Keep True for feature engineering / hyperparameter decisions.
# False enables retrospective analysis of already-inspected later periods.
# This does NOT make a new test set and must not guide confirmatory tuning.
TRAINING_ONLY = True
analysis = study_scope(bundle, DATASET, TRAINING_ONLY)
SCOPE_TAG = 'training' if TRAINING_ONLY else 'archive_retrospective'
target = bundle['target']
dictionary = field_dictionary(bundle, DATASET)
display(Markdown(f"**Analysis scope:** {'training-period only' if TRAINING_ONLY else 'full archive; retrospective'}; "
                 f"{len(analysis):,} region-hour rows. Tables use all scope rows; scatter plots are sampled only for display."))
display(dictionary)
dictionary.to_csv(OUTPUT / f'{DATASET}_field_dictionary.csv', index=False)
'''

OVERVIEW = '''
frame = bundle['frame']
display(pd.DataFrame([{
    'rows': len(frame), 'regions': frame.entity.nunique(),
    'first_timestamp': frame.time.min(), 'last_timestamp': frame.time.max(),
    'raw_columns_in_study_frame': len(frame.columns),
    'duplicate_entity_hour_keys': int(frame.duplicated(['entity', 'time']).sum()),
}]))
archive_coverage = coverage(frame, bundle['target'])
display(archive_coverage)
archive_coverage.to_csv(OUTPUT / f'{DATASET}_archive_coverage.csv', index=False)
display(source_table())
'''

DEMAND = '''
scope_coverage = coverage(analysis, target)
display(scope_coverage)
daily = daily_statistics(analysis, target)
hourly = analysis.groupby('entity')[target].agg(minimum_hourly='min', maximum_hourly='max', average_hourly='mean')
daily_summary = daily.groupby('entity').agg(complete_24h_days=('date','size'),
    average_daily_peak=('peak','mean'), average_daily_trough=('trough','mean'),
    average_daily_range=('peak', lambda x: np.nan))
daily_summary['average_daily_range'] = daily.assign(span=daily.peak-daily.trough).groupby('entity').span.mean()
display(hourly.join(daily_summary).round(3))
hourly.join(daily_summary).to_csv(OUTPUT / f'{DATASET}_{SCOPE_TAG}_demand_summary.csv')
fig, axes = plt.subplots(1, 2, figsize=(14, 4))
daily.groupby('peak_hour').size().reindex(range(24), fill_value=0).plot.bar(ax=axes[0], color='#147d92')
axes[0].set(title='Daily peak-hour frequency · analysis scope', xlabel='Local hour (Canada) / file hour (Brazil)', ylabel='Complete region-days')
by_month = daily.assign(month=daily.date.dt.month).groupby(['entity','month'])[['peak','trough']].mean()
entity = daily.groupby('entity').size().idxmax()
by_month.loc[entity].plot(ax=axes[1])
axes[1].set(title=f'Average daily peak and trough · {entity}', ylabel='Demand (MW)', xlabel='Month')
plt.tight_layout(); plt.show()
display(calendar_checks(analysis))
'''

LAGS = '''
# Relationships computed inside the chosen scope, never across train/validation boundaries.
lag_rows = []
for entity, group in analysis.groupby('entity'):
    own = group.set_index('time')[target].sort_index()
    for lag in [1, 2, 3, 6, 12, 24, 48, 168]:
        previous = own.reindex(own.index - pd.Timedelta(hours=lag))
        previous.index = own.index
        both = own.notna() & previous.notna()
        lag_rows.append({'entity': entity, 'lag_hours': lag, 'paired_hours': int(both.sum()),
                         'pearson': own[both].corr(previous[both]) if both.sum() > 2 else np.nan})
lags = pd.DataFrame(lag_rows)
display(lags.pivot(index='entity', columns='lag_hours', values='pearson').round(3))
lags.to_csv(OUTPUT / f'{DATASET}_{SCOPE_TAG}_demand_lags.csv', index=False)
display(Markdown('Lag correlations are descriptive. The next-day final hours may require older lags because issuance is before the previous day finishes. Use the causal example builder, not an unrestricted dataframe shift, for training.'))
'''


def variable_note(name, group):
    if group == "Demand":
        return "Forecast target and historical input. Study seasonal lags and per-region scaling; never feed target-day demand as an input. Minimum and maximum are observations, not automatic outlier-removal cutoffs."
    if group == "Weather":
        return "Candidate historical exogenous input. Check coverage, missing masks and units. Same-hour association is descriptive, not forecast importance or proof of causation. Never supply realized target-day weather as an input. Brazil's mean/std aggregation is inherited; Canada's single station is a proxy."
    if group == "Economy / capacity":
        return "Coarse contextual feature repeated over hourly rows. Check within-region changes and publication dates. Header units and retrospective revisions need upstream verification; annual values must not be assumed known in advance."
    if group == "Generation / interchange":
        return "Historical generation/interchange candidate; check zeros and region coverage. Generation responds to demand and weather, so association alone is not evidence of independent predictive value. Canadian legacy columns are not currently supplied to the corrected benchmark and lack equivalent 2025 observations."
    if group == "Calendar":
        return "Known calendar context. Numeric category codes are labels, not necessarily continuous quantities. Compare timestamp-derived values; encode cyclical hour/year with sin/cos and weekday categorically. Brazilian season coding and holiday jurisdiction/provider are not established by the downloaded CSV."
    return "Identifier or static context. Do not treat identifier numbers as ordered measurements. Projected coordinates require a verified CRS; repeated static values do not provide independent hourly evidence."


def variable_cells(fields, dataset):
    cells = []
    for name in fields:
        group = variable_group(name, dataset)
        cells += [md(f"### `{name}`\n\n**{group}.** {variable_note(name, group)}"), code(f'''
profile = profile_variable(analysis, {name!r}, target)
display(profile.round(4))
profile.insert(0, 'field', {name!r})
profiles.append(profile)
fig = plot_variable(analysis, {name!r}, target, {group!r})
plt.show(); plt.close(fig)
''')]
    return cells


def save(name, cells):
    if ARGS.only is not None and name not in ARGS.only:
        return
    notebook = nbf.v4.new_notebook(cells=cells)
    notebook.metadata.update(kernelspec={"display_name": "Python (project .venv)", "language": "python", "name": "python3"},
                             language_info={"name": "python", "version": sys.version.split()[0]})
    nbf.write(notebook, OUT / name)
    print(name, len(cells), 'cells')


brazil_header = pd.read_csv(ROOT / 'data/external/grid_aware/Updated_dynamic_data.csv', nrows=2)
brazil_fields = brazil_header.select_dtypes(include='number').columns.tolist()
brazil = [md('''
# Brazilian V2 dataset study

This notebook studies **every column in the downloaded updated Brazilian dynamic file**, plus the separate static-node and grid-edge tables. It is a dataset audit, not a new model experiment.

**Reproduce:** activate the project environment and Run All. Files are read locally; no downloads or model training occur. The original V1 dynamic release is excluded as requested. Static attributes still come from the separately supplied original release because V2 contains only the updated dynamic table and grid table.

**Scope:** archive coverage uses 2017–2020. Distributions, relationships, demand extrema and feature guidance default to **2017–2018 only**, the training period. Later periods have already been inspected in earlier experiments; changing scope does not restore a blinded test.
'''), code(SETUP), code("DATASET = 'brazil'\nbundle = load_brazil(ROOT)"), md('## Sources, schema and archive coverage'), code(OVERVIEW),
code('''
display(release_checks(ROOT))
assert release_checks(ROOT).matches.all(), 'Local release differs from pinned Zenodo checksums'
display(pd.DataFrame({'temporal_input_from_author_list': bundle['temporal']}))
print('Numeric temporal columns:', len(bundle['temporal']))
print('Weather mean/std columns:', sum(name.endswith(('_mean', '_std')) for name in bundle['temporal']))
display(frame[['state', 'state_name', 'state_id', 'region']].drop_duplicates().sort_values('state'))
'''), md('''
### Interpretation and provenance limits

- Timestamps are parsed **day-first** (`DD/MM/YYYY HH:MM`). The CSV does not establish a timezone; this notebook does not silently relabel it UTC or Brazilian local time.
- The author source code explicitly lists 39 temporal inputs. Static state and aggregate grid fields are excluded from the temporal sequence, even though they appear in the CSV.
- Weather is supplied as curator-produced mean/std fields. The underlying INMET station selection, weighting, original imputation and publication-time availability are not reconstructed by this study. Mean/std are aggregation descriptors, not calibrated forecast uncertainty.
- GDP/population/capacity values may be repeated or retrospectively revised. Column names alone are not sufficient evidence of physical scale or availability at issue.
- The paper references V1, but its available dynamic file lacks the reported training years and has different names. Our numerical comparison uses V2 and is a **controlled reimplementation**, not an exact historical replication.
'''), md('## Training-only analysis configuration and complete field dictionary'), code(SCOPE),
md('## Demand, daily peaks/troughs and calendar consistency\nDaily extrema use only complete 24-hour region-days. A descriptive maximum is not a model prediction. No national sum is constructed.'), code(DEMAND),
md('## Demand lag study'), code(LAGS), md('## Every numeric variable\nTables retain raw values, including negative renewable observations; training code clips negative Brazilian renewable generation to zero. Correlations are calculated within each region on contemporaneous observations, not pooled across state sizes. They are exploratory associations, not causal attribution or out-of-sample feature importance.'), code('profiles = []')]
brazil += variable_cells(brazil_fields, 'brazil')
brazil += [md('## Non-numeric identifiers and timestamp fields'), code('''
for name in ['state', 'state_name', 'region', 'date_time']:
    display(pd.DataFrame({'field': [name], 'dtype': [str(frame[name].dtype)], 'missing': [int(frame[name].isna().sum())],
                          'unique': [frame[name].nunique()], 'examples': [', '.join(frame[name].astype(str).unique()[:8])]}))
'''), md('## Static node and grid-edge variables'), code('''
display(bundle['static'])
display(bundle['edges'])
for title, table in [('Static node attributes', bundle['static']), ('Grid edge attributes', bundle['edges'])]:
    display(Markdown(f'### {title}'))
    display(table.describe(include='all').T)
    display(table.isna().sum().rename('missing').to_frame())
    numeric = table.select_dtypes(include='number')
    fig, axes = plt.subplots(1, max(len(numeric.columns), 1), figsize=(max(3*len(numeric.columns), 6), 3))
    for ax, name in zip(np.atleast_1d(axes), numeric):
        ax.hist(numeric[name].dropna(), bins=15, color='#147d92'); ax.set_title(name)
    plt.tight_layout(); plt.show(); plt.close(fig)
states = set(frame.state)
display(pd.DataFrame([{'static_state_count': bundle['static'].state.nunique(),
    'grid_rows': len(bundle['edges']), 'self_loops_in_file': int(bundle['edges'].Source.eq(bundle['edges'].Target).sum()),
    'duplicate_directed_pairs': int(bundle['edges'].duplicated(['Source','Target']).sum()),
    'unknown_endpoint_rows': int((~bundle['edges'].Source.isin(states) | ~bundle['edges'].Target.isin(states)).sum())}]))
display(Markdown('Node inputs: x, y, pv_pot, onw_pot, ofw_pot. Edge inputs: capacity, line_eff, line_len, line_carrier. Source/Target and state names are identifiers. Aggregated in/out capacity, length and efficiency columns in the dynamic CSV are excluded from the temporal input list. The current implementation symmetrizes grid connections.'))
'''), md('## Evidence for model tuning and unresolved checks'), code('''
all_profiles = pd.concat(profiles, ignore_index=True)
all_profiles.to_csv(OUTPUT / f'brazil_{SCOPE_TAG}_variable_profiles.csv', index=False)
display(all_profiles.groupby('field').agg(max_missing_pct=('missing_pct','max'),
    regions_constant=('unique', lambda x: int((x <= 1).sum())),
    median_within_region_spearman=('within_region_spearman_with_demand','median')).round(4))
negative_generation = analysis[GENERATION].lt(0).sum().rename('negative_raw_values')
display(negative_generation.to_frame())
display(analysis[ECONOMIC].agg(['min','median','max']).T)
display(Markdown('**Before new fitting:** verify calendar anomalies and holiday provenance, economic units/release dates, capacity and renewable potential units, grid snapshot date/CRS, and upstream weather imputation. Choose candidate groups from training data; compare them through separately trained, matched validation ablations. Correlation does not justify automatically discarding a feature.'))
manifest = fingerprint(ROOT, bundle['paths'] + [Path(ROOT / 'src/data/dataset_study.py')])
display(manifest)
manifest.to_csv(OUTPUT / 'brazil_source_manifest.csv', index=False)
''')]
save('01_brazil_v2_dataset_study.ipynb', brazil)

canada_fields = ['demand_mw', *WEATHER, *LEGACY_GENERATION, 'year', 'month', 'day', 'hour', 'dayofweek',
                 'dayofyear', 'weekofyear', 'quarter', 'is_holiday', 'is_weekend', 'sin_hour', 'cos_hour', 'sin_doy', 'cos_doy']
canada = [md('''
# Canadian HFED, weather and calendar dataset study

This notebook studies **demand, historical weather, calendar/holiday information, legacy generation fields, masks, seasonal lags and geographic graph metadata**. It uses the same demand merge, Newfoundland alignment and weather alignment rules as the corrected benchmark.

**Reproduce:** activate the project environment and Run All. Only local cached files are read. No downloads, feature selection, model fitting or changes to frozen inputs occur.

**Scope:** coverage spans requested local calendar years 2019–2025, including missing hours before some provinces begin reporting. Variable relationships and demand summaries default to **pre-2024 training dates**. Exact benchmark fitting additionally purges boundary examples; this notebook's broad training-period descriptions do not replace the causal example builder.
'''), code(SETUP), code("DATASET = 'canada'\nbundle = load_canada(ROOT)"), md('## Sources, schema and archive coverage'), code(OVERVIEW),
md('''
### What was combined

- Historical processed HFED demand; native Newfoundland readings rebuilt into hours aligned at :30 UTC; separately cached 2025 HFED demand. Negative demand is excluded. Historical archive wins when hourly timestamps overlap, matching the benchmark.
- ECCC temperature, relative humidity and wind speed, aligned exactly or from an observation at most 30 minutes earlier. No interpolation from the future.
- Nager.Date cached v3 holiday responses, mapped by national/provincial applicability. Calendar fields are reconstructed in each province's IANA timezone.
- Generation/interchange fields come from the **earlier processed historical archive only** and are not current benchmark inputs. They are included here to audit available supplementary data, not to claim a complete generation dataset.
- Hourly demand is assumed available after its interval ends. At 23:00 issuance the latest demand interval starts at 22:00 local. Actual historical publication delays and revisions are not reconstructed.
'''), code('''
display(bundle['quality'])
display(pd.DataFrame([{'province': r, 'demand_variable': bundle['config']['download']['demand_variables'][r],
                       'timezone': TIMEZONES[r]} for r in REGIONS]))
stations = pd.DataFrame([{'province': row['region'], 'station': row['station']['STATION_NAME'],
                         'station_id': row['station']['STN_ID'], 'climate_id': row['station']['CLIMATE_IDENTIFIER'],
                         'distance_to_reference_km': row['distance_km'],
                         'training_2019_coverage_min': min(row['selection_2019_coverage'].values())}
                        for row in bundle['weather_provenance']['selections']])
display(stations)
display(Markdown('One station per province is a local proxy, not population-weighted provincial weather. Station selection uses training-year coverage but also requires inventory metadata spanning 2019–2025: it is not a purely historical as-of station-selection reconstruction.'))
'''), md('## Training-only analysis configuration and complete field dictionary'), code(SCOPE),
md('## Demand, daily peaks/troughs and calendar consistency\nDaily extrema use complete 24-hour local days. DST days of 23/25 hours are excluded from these daily summaries. No cross-province sum is presented.'), code(DEMAND),
md('## Demand lag study'), code(LAGS), md('## Every numeric variable\nWeather relationships use historical observations only. Tables use all training-period observations and show each province separately. All-zero, absent and constant columns are different conditions; the profiles keep them distinct.'), code('profiles = []')]
canada += variable_cells(canada_fields, 'canada')
canada += [md('## Raw HFED metadata fields and source categories'), code('''
raw_path = ROOT / 'data/external/hfed_holdout_2025/ON.csv'
raw_example = pd.read_csv(raw_path, nrows=4)
display(raw_example.T)
display(Markdown('REF_AREA and COUNTERPART_AREA identify scope; ENERGY_FLOWS identifies the measurement; TIME_PERIOD is UTC; OBS_VALUE is the numerical reading; DATETIME_LOCAL and offset fields describe local time; UNIT_MEASURE and UNIT_MULT describe units. DATAFLOW, FREQ, MEASURE_TYPE, OBS_STATUS and CONF_STATUS are metadata. They are not 15 independent numerical model inputs. Native frequencies and demand definitions vary by province.'))
display(bundle['holidays'].head(16))
example_year = min(bundle['raw_holidays'])
display(pd.DataFrame(bundle['raw_holidays'][example_year]).head(12))
display(Markdown('Raw holiday fields include date, localName/name, countryCode, global, counties, types, fixed and launchYear. The current benchmark uses the province-specific binary is_holiday flag; it does not feed holiday names or all response metadata to a neural network.'))
'''), md('## What is actually encoded for models'), code('''
cache = ROOT / 'data/processed/hfed_extension_eccc_v2'
metadata = json.loads((cache / 'metadata.json').read_text(encoding='utf-8'))
display(pd.DataFrame({'current_dynamic_feature': metadata['features'],
                      'meaning': [feature_meaning(name, DATASET) for name in metadata['features']]}))
with np.load(cache / 'examples.npz', allow_pickle=False) as archive:
    display(pd.DataFrame([{'tensor': key, 'shape': str(archive[key].shape), 'dtype': str(archive[key].dtype)}
                          for key in ['dynamic','covariates','actual','nodes','node_x','edge_index','edge_features']]))
    masks = archive['dynamic'][:, :, [metadata['features'].index(f'{c}_observed') for c in ['demand_mw', *WEATHER]]]
    # Stored dynamic masks are robust-scaled; inverse scaling is needed for interpretation.
    indices = [metadata['features'].index(f'{c}_observed') for c in ['demand_mw', *WEATHER]]
    physical_masks = masks * archive['feature_scale'][indices] + archive['feature_center'][indices]
    display(pd.DataFrame({'mask': [f'{c}_observed' for c in ['demand_mw', *WEATHER]],
                          'observed_fraction_in_all_prepared_histories': physical_masks.mean(axis=(0,1))}))
    coordinates = archive['node_x'].copy()
    edges = archive['edge_index'].copy()
display(Markdown('**Current recurrent inputs:** 24 historical hours × 20 fields: 4 measurements, 4 observed masks, 12 calendar values. Target covariates: 7 seasonal lags + 7 availability flags + 12 known-calendar values = 26 per target hour. Some models deliberately use only a subset. Missing values become zero only after scaling and alongside masks; zero is not an observed demand imputation.'))
display(Markdown('**Calendar mapping:** calendar_0/1 = hour sin/cos; calendar_2/3 = day-of-year sin/cos (366 denominator); calendar_4…10 = Monday…Sunday one-hot; calendar_11 = holiday. Other named calendar columns studied above are candidate/inspection fields, not all distinct current model channels.'))
display(pd.DataFrame([{'province': r, 'reference_latitude': REGION_COORDS[r][0], 'reference_longitude': REGION_COORDS[r][1]}
                     for r in REGIONS]))
display(pd.DataFrame({'source': [REGIONS[i] for i in edges[0]], 'target': [REGIONS[i] for i in edges[1]]}))
display(Markdown('The current graph connects regional reference points within 2,000 km and uses distance as the edge feature. It is a geographic proxy, not measured line capacity or electrical topology. Reference coordinates are repository metadata and need stronger point-level citations before an authoritative grid study. Earlier correlation/interconnection graphs are not the current matched graph.'))
'''.replace('REGION_COORDS', 'REGION_COORDS')), md('## Prepared-example coverage versus archive coverage'), code('''
coverage_path = ROOT / 'results/hfed_extension_eccc_v4/regional_coverage.csv'
if coverage_path.exists():
    display(pd.read_csv(coverage_path))
display(pd.Series(metadata['exclusions'], name='excluded_forecast_examples').to_frame())
display(Markdown('Archive hourly counts above include observations that may never form eligible examples. Prepared forecasts require enough history, a 24-hour day, available targets and purged boundaries. Saved forecast coverage must not be presented as raw archive coverage.'))
'''), md('## Variable guidance, limitations and source hashes'), code('''
all_profiles = pd.concat(profiles, ignore_index=True)
all_profiles.to_csv(OUTPUT / f'canada_{SCOPE_TAG}_variable_profiles.csv', index=False)
display(all_profiles.groupby('field').agg(max_missing_pct=('missing_pct','max'),
    regions_constant_or_absent=('unique', lambda x: int((x <= 1).sum())),
    median_within_region_spearman=('within_region_spearman_with_demand','median')).round(4))
display(Markdown('**Before new fitting:** handle unequal province coverage explicitly; retain weather masks; verify weather wind-speed conversion for shared-input experiments; audit sparse generation before adding it; preserve Newfoundland and DST rules; keep lag availability causal; use training-only scaling and validation-only configuration selection. Raw correlation does not identify an optimal model.'))
manifest = fingerprint(ROOT, bundle['paths'] + [ROOT / 'src/data/dataset_study.py',
    ROOT / 'src/data/day_ahead_benchmark.py', ROOT / 'src/data/regional_timezones.py',
    ROOT / 'data/processed/hfed_extension_eccc_v2/metadata.json'])
display(manifest)
manifest.to_csv(OUTPUT / 'canada_source_manifest.csv', index=False)
''')]
# Explicit import rather than relying on wildcard exports of an implementation dependency.
canada.insert(3, code('from src.models.stgnn.graph_builder import REGION_COORDS'))
save('02_canada_dataset_study.ipynb', canada)

comparison = [md('''
# Brazil V2 versus Canadian HFED: dataset comparison

Run notebooks 01 and 02 first. This notebook reads their computed CSV summaries and checks the frozen prepared examples. **V1 dynamic data is out of scope.** The static Brazilian node table remains a separately sourced input.

The goal is to distinguish data availability, measurement definitions, feature encoding and forecasting tasks before designing matched ablations. It does not rank trained models or tune on test outcomes.
'''), code(SETUP), md('## Sources and comparison matrix'), code('''
display(source_table())
comparison = pd.DataFrame([
('Geographic units','27 states / federal units','8 provinces'),
('Archive period','2017–2020 in updated dynamic file','2019–2025 requested; actual coverage differs by province'),
('Demand','load; state-level MW','demand_mw; selected provincial HFED variables, MW'),
('Weather','22 mean/std columns, 11 meteorological measurements','3 historical variables, one selected ECCC station per province'),
('Wind speed','m/s column label','km/h; divide by 3.6 for comparison'),
('Calendar','9 supplied numerical fields; provenance/codes partly undocumented','Local timestamp derivatives and province-specific cached holidays'),
('Generation','PV, onshore and offshore wind values','Sparse legacy historical columns; not current corrected benchmark inputs'),
('Economy','GDP, GDP per capita, population, plant capacity','Not currently collected for the benchmark'),
('Node attributes','Projected x/y and renewable potentials','Regional latitude/longitude reference points'),
('Edges','Curated grid with capacity/efficiency/length/carrier','Geographic <=2,000 km graph with distance'),
('Time convention','Day-first timestamp; timezone not established','UTC storage; IANA local-day targets, Newfoundland :30 alignment'),
('Forecast task','Hourly issuance; +1,+6,+24 endpoint targets','23:00 local issuance; next-day 24-hour curve'),
('Missingness policy','Current loader requires finite inputs; upstream filling not reconstructed','Masked inputs, missing targets omitted from scoring'),
('Splits','Train 2017–2018; validate Jan–Jun 2019; test Jul–Dec 2019 and 2020','Train before 2024; validate Jan–Jun 2024; test Jul–Dec 2024 and 2025'),
], columns=['Aspect','Brazil V2','Canada'])
display(comparison)
comparison.to_csv(OUTPUT / 'dataset_comparison.csv', index=False)
'''), md('## Measured coverage and train-period demand scales'), code('''
required = [OUTPUT / f'{d}_{kind}.csv' for d in ['brazil','canada']
            for kind in ['archive_coverage','training_demand_summary','field_dictionary','source_manifest']]
missing = [p.name for p in required if not p.exists()]
assert not missing, f'Run notebooks 01 and 02 first. Missing: {missing}'
for dataset in ['brazil','canada']:
    display(Markdown(f'### {dataset.title()}'))
    display(pd.read_csv(OUTPUT / f'{dataset}_archive_coverage.csv'))
    display(pd.read_csv(OUTPUT / f'{dataset}_training_demand_summary.csv').round(2))
'''), md('## Shared variables and feature groups'), code('''
shared = pd.DataFrame([
('Demand','load','demand_mw','Same broad quantity; regional definitions/scales differ'),
('Air temperature','AIR TEMPERATURE (°C)_mean','temperature_c','Same unit; curator aggregation versus single station'),
('Relative humidity','REL HUMIDITY FOR THE LAST HOUR (%)_mean','relative_humidity','Same broad quantity; aggregation differs'),
('Wind speed','WIND SPEED (m/s)_mean','wind_speed','Convert Canada km/h to m/s; aggregation differs'),
('Hour/year/weekday','Supplied calendar fields','Local timestamp-derived fields','Use consistent cyclic/categorical encoding; Brazil timezone needs verification'),
('Holiday','is_holiday','is_holiday','Brazil provider/jurisdiction unverified; Canada national/provincial mapping'),
('Seasonal demand lags','Derived from load','Derived from demand_mw','Known-at-issuance constraints must match each task'),
], columns=['Concept','Brazil field','Canadian field','Comparability condition'])
display(shared)
display(Markdown('Shared-input does not mean identical measurement quality. No Canadian rainfall, pressure, radiation, dew point, gust, economic or physical-grid features should be invented to match Brazil. Geography is not electrical topology. Missingness masks can be provided in both datasets even where the Brazilian curated data are complete.'))
'''), md('## Candidate matched-ablation design'), code('''
display(pd.DataFrame([
('A','Demand history','Demand history','Hold seasonal-lag policy fixed or ablate it separately'),
('B','Demand + calendars/holidays','Demand + calendars/holidays','Verify Brazilian codes/timezone first'),
('C','Demand + shared historical weather','Demand + shared historical weather','Temperature/humidity/wind; harmonize units'),
('D','Demand + shared weather + calendars','Demand + shared weather + calendars','Core cross-country feature comparison'),
('E','Full available Brazilian context','Full available Canadian context','Dataset-specific information; not an identical-input comparison'),
], columns=['Level','Brazil','Canada','Condition']))
display(Markdown('Train each applicable model/level separately with the same forecast keys and seed protocol. Naive rules are invariant to weather/calendar additions and should not be duplicated. Select configurations on mean validation MAE; report MAE, RMSE, MAPE and Canadian daily peak magnitude/timing. The proposed STGNN architecture remains undecided. These notebooks do not establish a winning model.'))
'''), md('## Audit findings derived from the files'), code('''
brazil = pd.read_csv(OUTPUT / 'brazil_training_variable_profiles.csv')
canada = pd.read_csv(OUTPUT / 'canada_training_variable_profiles.csv')
display(Markdown('### Features absent or constant in at least one training region'))
for title, table in [('Brazil',brazil),('Canada',canada)]:
    display(Markdown(f'**{title}**'))
    display(table.loc[table['unique'].le(1), ['field','entity','observed','missing_pct','unique']])
display(Markdown('Absence can require masking or excluding a feature group; constancy within one region can still provide between-region context. Feature removal decisions require validation experiments rather than automatic correlation thresholds.'))
'''), md('''
## What must be resolved before stronger claims

1. **Brazilian publication-time provenance:** upstream imputation, station aggregation, economic revisions, grid snapshot date, coordinate CRS and holiday/season coding are not reconstructed. Audit observed calendar mismatches from notebook 01 before trusting those features.
2. **Canadian coverage:** distinguish absent years, internal missing observations and forecast-example exclusions. A single station does not represent an entire province, and generation coverage is incomplete.
3. **Forecast definitions:** Brazil endpoint accuracy cannot identify the full next-day peak. Full Canadian daily curves are an adaptation applied equally to base and proposed models.
4. **Evaluation integrity:** broad training-period analysis here precedes exact example-boundary purging in the training builder. Previously inspected test periods remain exploratory for further development. Reserve genuinely untouched data for a new confirmation.
5. **No guaranteed spatial improvement:** the dataset study supports feature and graph choices; only controlled training/evaluation establishes whether the extension or regional edges help.

**Reading order:** sources/coverage → per-variable evidence → candidate feature sets → matched training experiments. All reported numerical tables come from local files; no synthetic data or model scores are inserted.
'''), code('''
for dataset in ['brazil','canada']:
    display(Markdown(f'### {dataset.title()} source fingerprints'))
    display(pd.read_csv(OUTPUT / f'{dataset}_source_manifest.csv'))
print('Comparison complete. This notebook does not modify inputs or train models.')
''')]
comparison[6:6] = [md('''
## Measured comparison plots

Coverage uses each requested archive. Weather plots compare **region-level training medians**, not pooled raw observations or a national weather estimate. Training periods and climate differ between countries, so these plots describe the datasets; they do not rank data quality or forecasting methods. Canadian wind medians are converted from km/h to m/s here only; source files remain unchanged.
'''), code('''
fig, axes = plt.subplots(1, 2, figsize=(14, 4))
for ax, dataset in zip(axes, ['brazil','canada']):
    table = pd.read_csv(OUTPUT / f'{dataset}_archive_coverage.csv')
    ax.bar(table.entity, 100-table.missing_demand_pct, color='#147d92')
    ax.set(title=f'{dataset.title()} observed demand / expected archive hours', ylabel='Coverage (%)', ylim=(0,105))
    ax.tick_params(axis='x', labelrotation=75)
plt.tight_layout(); plt.show(); plt.close(fig)
br = pd.read_csv(OUTPUT / 'brazil_training_variable_profiles.csv')
ca = pd.read_csv(OUTPUT / 'canada_training_variable_profiles.csv')
shared_weather = [
    ('Temperature (degrees C)', 'AIR TEMPERATURE (°C)_mean', 'temperature_c', 1),
    ('Relative humidity (%)', 'REL HUMIDITY FOR THE LAST HOUR (%)_mean', 'relative_humidity', 1),
    ('Wind speed (m/s)', 'WIND SPEED (m/s)_mean', 'wind_speed', 1/3.6),
]
fig, axes = plt.subplots(1, 3, figsize=(14,4))
for ax, (title, bfield, cfield, factor) in zip(axes, shared_weather):
    # Preserve raw source headers (which contain mojibake in some unit labels),
    # but match weather concepts by their unambiguous name and aggregation.
    prefix = bfield.split(' (')[0]
    matching = br.field.str.startswith(prefix + ' (') & br.field.str.endswith('_mean')
    assert br.loc[matching, 'field'].nunique() == 1, f'Ambiguous/missing Brazilian field: {bfield}'
    b = br.loc[matching, 'median'].dropna()
    c = ca.loc[ca.field.eq(cfield), 'median'].dropna()*factor
    ax.boxplot([b, c], tick_labels=['Brazil','Canada'])
    ax.set(title=title, ylabel='Distribution of region training medians')
plt.tight_layout(); plt.show(); plt.close(fig)
''')]
save('03_dataset_comparison.ipynb', comparison)
