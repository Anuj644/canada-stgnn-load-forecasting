# Build a credible Grid Aware improvement

> Follow-up verification: the original Zenodo V1 dynamic file actually covers
> 2019–2020 and cannot reproduce the paper's training period. The updated
> [V2 release](https://zenodo.org/records/18595751) was downloaded and verified to
> cover 2017–2020. Use V2 dynamic data plus V1 static attributes; the earlier
> recommendation below to pin V1 alone was incorrect. The runnable benchmark
> protocol is in `docs/grid_aware_benchmark.md`.

**The strongest experiment is a small, availability-aware residual correction added to a faithful Grid-Aware baseline, with a separate gate for each province and forecast hour.** Keep the paper’s frozen static graph representation, improve its handling of predictable daily/weekly demand, and let the spatial correction approach zero when neighbors are unhelpful or stale. This directly addresses the current project’s central problem: geographic and identity graphs achieve almost identical errors. It is a testable extension, not an established accuracy gain or proven novel architecture. All 31 files in the three paper collections were screened; two have extraction limitations, and several concern different targets or duplicate studies. No new model training was performed in this review.

**First reproduce the actual base paper.** Orji, Güven and Stowell’s *Grid-Aware Spatio-Temporal Graph Neural Networks for Multi-Horizon Load Forecasting* uses 27 Brazilian states, data from 2017–2019, and 24-hour input histories. The reported setup trains on 2017–2018, validates on January–June 2019, and tests on July–December 2019. Static node attributes and edge attributes enter a GATv2 encoder with one-hop and two-hop branches. Its graph embeddings are initialized, frozen and cached, then concatenated with historical dynamic inputs before an LSTM or GRU. This is materially different from the current repository’s temporal-convolution encoder followed by fixed neighbor pooling and a seasonal residual head. ([Paper and author implementation](https://github.com/ugoorji12/Grid-Aware_STGNN_for_Multi-Horizon_Load_Forecasting))

The paper reports selected lead times of 1, 6 and 24 hours; its experiment labels describe endpoint targets rather than our complete next-calendar-day trajectory. Exact output slicing should be verified against the training implementation before reproduction because some prose mixes horizon-vector and endpoint language. At 24 hours, Table 3 reports GAT-GRU MAE **63.70 MW**, RMSE **146.30 MW**, and MAPE **4.54%**; GAT-LSTM reports **64.44 MW**, **151.10 MW**, and **3.93%**. These are Brazilian results, not thresholds for the Canadian model. A lower Canadian MAPE does not establish superiority. ([Base paper, pp. 4–8](https://energy.acm.org/eir/grid-aware-spatio-temporal-graph-neural-networks-for-multi-horizon-load-forecasting/))

Simply making the static graph encoder trainable is a poor research claim. **The authors already test end-to-end unfreezing.** Their ablation improves one-hour MAE from 31.79 to 30.93, but worsens six-hour MAE from 48.95 to 53.62 and 24-hour MAE from 64.44 to 65.53; reported training time rises from 1,662 to 5,643 seconds. Retaining the frozen static prior while adding a small causal correction is therefore a more focused hypothesis than training a larger graph network. ([Base paper, p. 9](https://energy.acm.org/eir/grid-aware-spatio-temporal-graph-neural-networks-for-multi-horizon-load-forecasting/))

There are two valid comparison routes. A **Canadian adaptation** implements the paper’s architecture and our extension on identical HFED inputs, issue times, targets, splits and observed cases; the claim is improvement over the adapted Grid-Aware method on HFED. An **original-task reproduction** uses the Brazilian data and the paper’s exact task, then tests the extension there. The curated dataset is public, including an approximately 182 MB dynamic-data file, so the latter is feasible if original-paper superiority is required. Pin the study’s dataset version and audit the published code before treating a reproduction discrepancy as a model gain. ([Study dataset, version 1](https://zenodo.org/records/17175783))

**The present results support an ensemble advantage, not useful spatial information.** On the saved October–December 2024 matched cohort, the identity model’s MAE is 213.20 MW, the geographic model’s is 213.23 MW, and the validation-selected ensemble’s is **207.19 MW**, about **2.82% lower than identity**. The ensemble MAE and RMSE were reproduced directly from its Parquet predictions: 207.1928 and 443.4754 MW. This verifies the artifact calculation, but not the entire selection history or causal availability of its inputs. ([Saved summary](<C:/Users/ragha/OneDrive/ドキュメント/Projects/canada-stgnn-load-forecasting/results/ensemble_clean_validation_summary.json>))

The alternative 205.22 MW ensemble used test-tuned weights. The full-period 179.77 MW figure also uses test-tuned horizon weights and a different cohort; it is not a clean final-test result. The newer summaries use 29,402 observations, whereas the older leaderboard uses 26,221. Do not combine those scores into one ranking. Since repeated design decisions have already examined 2024 performance, a final claim needs a fresh holdout or genuinely outer rolling evaluations that remain outside model selection. ([Full-period summary](<C:/Users/ragha/OneDrive/ドキュメント/Projects/canada-stgnn-load-forecasting/results/ensemble_gen5_summary.json>))

Coverage is uneven. The October–December cohort contains only **168 Nova Scotia observations**, ending October 7, while Alberta contributes 1,104 and ends November 17. Most other provinces contribute roughly 2,160 cases. This cannot support a claim of complete eight-province winter performance. Publish region/month coverage and investigate source truncation without imputing missing evaluation labels. ([Forecast artifact](<C:/Users/ragha/OneDrive/ドキュメント/Projects/canada-stgnn-load-forecasting/results/predictions_ens_perhour_clean.parquet>))

There is also a timestamp question to resolve before further benchmarking. The resampler floors timestamps and averages samples inside each hourly bucket. The residual example builder includes the 23:00 bucket while recording issuance at 23:00. **If that bucket represents [23:00, 24:00), it is unfinished at issuance.** Raw HFED measurement conventions must establish the answer; this is a conditional availability concern, not proven leakage. Apply a consistent interval-end rule across every model, including Newfoundland’s half-hour offset and DST transitions. ([Resampler](<C:/Users/ragha/OneDrive/ドキュメント/Projects/canada-stgnn-load-forecasting/src/data/resampler.py>), [example builder](<C:/Users/ragha/OneDrive/ドキュメント/Projects/canada-stgnn-load-forecasting/src/models/stgnn/residual.py>))

**Test the extension in stages so the source of any gain is clear.** Begin with the faithful frozen Grid-Aware model and strong temporal controls using the same feature and tuning budgets. Next add a seasonal baseline combining same-hour previous-day, previous-week and calendar information, and predict its remaining error. The current anchor simply chooses the first available daily lag; a learned temporal baseline is a plausible improvement by itself. Generate residual training targets through chronological cross-fitting where a learned baseline is involved. Never construct residuals using a decomposition fitted on the full future series.

Then add a small dynamic correction that reads historical residual anomalies from neighbors. Estimate residual similarity on training data, rather than assuming common daily demand cycles prove useful interregional dependence. Condition the correction’s gate on province, target hour, calendar, own history, neighbor observation coverage and observation age. The conceptual forecast is `seasonal baseline + own temporal correction + gate × neighbor correction`. Preserve the frozen static representation as a prior. The gate must be able to suppress harmful neighbor information; it should not force all regions to share equally.

The decisive comparisons are base Grid-Aware, base plus seasonal residuals, that same residual model without neighbor access, and the complete gated model. Add identity and shuffled/random graph controls with comparable capacity. Only a gain over the same temporal residual model establishes incremental spatial value. Static/dynamic graph combinations, attention, residual decomposition and gating already appear in this collection, and recent work explicitly separates parameter sharing from neighbor access; novelty must be stated narrowly and checked further. ([STEGNN](https://doi.org/10.1016/j.epsr.2023.109873), [cross-attention residual model](https://doi.org/10.1016/j.ijepes.2025.111275), [diagnostic protocol](https://arxiv.org/abs/2610.35074))

Test a 168-hour context against the paper’s 24 hours and the current model’s 48 hours as a separate ablation. Keep training-only scalers and graph estimates. Predeclare the primary metric, retain overall MW MAE, macro regional normalized errors, RMSE and peak MAE, and use paired day-block confidence intervals with multiple seeds. An aspirational 3–5% reduction is a useful engineering target, not a forecast of the experiment’s outcome. Reject claims based on one favorable seed, one missing-data cohort, or changing the primary metric after seeing results.

Uncertainty is a secondary route if point accuracy saturates. The base paper identifies missing uncertainty quantification as a limitation. Compare season/hour-dependent residual quantiles or causal rolling calibration against simple empirical intervals and the existing PBC adaptation. Report CRPS or pinball loss, coverage and interval width together. Gen5’s recorded 80% interval coverage is only 72.63%, so calibration needs attention; wider intervals alone are not an improvement. The Nature PBC paper concerns weeks-three/four weather forecasts and cannot supply directly comparable hourly electricity scores. ([PBC paper](https://www.nature.com/articles/s41586-026-11126-x), [local calibration results](<C:/Users/ragha/OneDrive/ドキュメント/Projects/canada-stgnn-load-forecasting/results/residual_gen5_summary.json>))

**The complete screening inventory explains which ideas transfer.** The following tables cover all 31 files; the linked research notes retain page references and source details. “Reviewed” here means extraction and screening of the method and experiment sections, not independent reproduction of reported results. Two Raghav files had extraction limits noted explicitly. ([Raghav evidence](<C:/Users/ragha/OneDrive/ドキュメント/Projects/canada-stgnn-load-forecasting/research_notes/Beating published load forecasting baselines/raghav.md>), [Anuj evidence](<C:/Users/ragha/OneDrive/ドキュメント/Projects/canada-stgnn-load-forecasting/research_notes/Beating published load forecasting baselines/anuj.md>), [Imthiyas evidence](<C:/Users/ragha/OneDrive/ドキュメント/Projects/canada-stgnn-load-forecasting/research_notes/Beating published load forecasting baselines/imthiyas_and_audit.md>))

| Raghav collection: 11 files | Finding for this project |
|---|---|
| Lightweight Multi-View Approach | Compact temporal comparator; public Ontario component, partly private datasets. |
| Multi-Scale STGNN for Multienergy | Learned graphs/multiple temporal scales are prior art; one page failed extraction. |
| GNNs for Time Series survey | Background taxonomy, no single competing forecasting model. |
| Bayesian Optimization for Short-Term Electricity Demand | Ontario/weather comparator; selected seasonal weekdays differ from our test. |
| Graph Neural Networks for Electricity Load Forecasting | Expert aggregation and attention; summed-node evaluation differs. |
| Grid-Aware STGNN | Confirmed base; reproduce frozen graph-plus-temporal architecture. |
| Advancing subseasonal forecasting | PBC method source; weather horizons and metrics differ. |
| Extreme Weather via Sample Screening and Fine-Tuning | Image-only local PDF; full OCR review incomplete; weather-dependent approach. |
| Spatial-Temporal Residential STLF via GNNs | Learned household adjacency; provincial transfer needs testing. |
| Original STGCN | Traffic architecture reference, not a load-score benchmark. |
| STGNN Urban Computing survey | Background rather than a numeric target. |

| Anuj collection: 10 files | Finding for this project |
|---|---|
| Cross-attention causal ST convolution | Residual-based graphs and fusion; one-to-four-hour experiments. |
| ST graph attention-enabled Transformer | Suppresses harmful household neighbors; supports selective gating. |
| Gated STGNN for wide-area buses | Space-before-time comparator; target-day weather availability requires care. |
| GCN-based STLF: spatial information | Weekly aggregated feeder target, not hourly day-ahead output. |
| MLFGCN | Load-only graph attention/TCN; exact horizon unresolved in inspected settings. |
| PowerGNN | Electrical-state prediction, not directly demand forecasting. |
| Deep-learning STLF survey | Broad background, no one model to beat. |
| Spatial-temporal embedding GNN | Directed dynamic graphs and periodic embeddings; 24-hour result is an endpoint. |
| Transformer STG multi-energy | Long trajectories and uncertainty opportunity; multi-energy inputs differ. |
| Graph Convolutional Recurrent Networks | One-hour target with shuffled split; do not copy that evaluation protocol. |

| Imthiyas collection: 10 numbered files | Finding for this project |
|---|---|
| 1: Energy-STGNN | Server energy telemetry, not provincial demand. |
| 2: BuildSTG | Building graph/GRU, next-hour task and weather-rich inputs. |
| 3: Does adding graph structure improve predictions? | Nguyen household benchmark; seasonal naive remains strong after aggregation. |
| 4: Fresh-air/air-conditioning STGNN-TA | Simulated system variables and minute data; different target. |
| 5: Does a graph inferred from smart meters help? | Conference version of file 3; not an independent study. |
| 6: Dynamic STGNN residential framework | Static/dynamic graphs and gating already exist; six-hour/minute tasks. |
| 7: Renewable energy cluster output | Generation target; reported graph-only gain is very small. |
| 8: Deep Hybrid Spatiotemporal Learning | Facility forecasting; data, horizon and split details insufficient for parity. |
| 9: Power allocation with STGNN/RL | Wireless communications; exclude from electricity-load baseline count. |
| 10: Power demand and dynamic pricing | Uncertainty ideas; dataset/horizon/units insufficiently specified for reproduction. |

The immediate research decision is therefore concrete: implement the faithful base, establish a strong seasonal temporal control, and test whether a small gated spatial residual adds reliable skill. If the spatial branch contributes nothing, retain that finding and narrow the claim to temporal or probabilistic improvements. A credible improvement over Grid-Aware requires the comparison to survive those controls; the current saved scores do not yet establish it.
