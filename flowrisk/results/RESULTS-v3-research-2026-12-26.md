# FlowRisk V3 portable weighted tree

Single predeclared research candidate; eligible on known validation: **True**. Prior test already observed; no modern independent capture, no deployment, no automatic action. This is documentation for a separate offline weighted histogram-gradient-boosted tree experiment; the existing published FlowRisk v2 LightGBM Zeek/Argus24 profiles, weights, thresholds and model-card metadata remain unchanged. The comparison below uses the archived UNSW MLP, not the published LightGBM v2, so it is not evidence that this candidate outperforms both currently distributed profiles. Candidate weights and raw data are not included in this publication. Portable JSON exactly matched estimator within numerical tolerance and equal confusion counts on calibration/validation and all historical partitions.

|Partition|Model|Recall|FPR|FPR upper Wilson 95%|AP|Analysis|Fuzzers|Hypothetical alerts/10k at 1% prevalence|
|---|---|---:|---:|---:|---:|---:|---:|---:|
|validation|candidate|67.57%|0.67%|0.952%|0.9466|100.00%|12.67%|134.1|
|validation|baseline|56.60%|0.69%|0.978%|0.9122|100.00%|8.22%|125.3|
|historical novel unique diagnostic|candidate|63.59%|0.89%|0.979%|0.9677|13.19%|13.36%|151.6|
|historical novel unique diagnostic|baseline_conservative|52.49%|1.18%|1.278%|0.9530|12.71%|9.03%|169.0|
|historical novel unique diagnostic|baseline_archived_threshold|55.72%|1.55%|1.667%|0.9530|13.19%|14.10%|209.3|

Historical dataset academic license; raw data stayed local. Shadow gate CLOSED irrespective of historical results. 1% prevalence projections assume identical rates and are not live estimates.

## Verification and limits

- Fit: 28,490 signature-deduplicated rows; threshold validation: 6,938 rows; unique novel nonconflicting historical diagnostic: 87,609 rows (40,617 positive; 46,992 benign). Capture/time/group metadata are absent, so exact-signature separation does not establish modern independent generalization.
- A single capped inverse-square-root weighted 100-tree candidate was frozen before this V3 scoring run; validation selection was predefined, threshold and temperature from distinct training-source partitions. The historical test was already observed, and was only descriptive here; even known validation was observed in earlier exploratory work.
- Local pickle-free JSON model (not published) exactly matched sklearn raw logits (max absolute difference 0.0 across five evaluation partitions) with identical confusion matrices at selected thresholds. Seven V3 regression tests passed, including bounded model/input validation and invalid-record abstention. Historical MLP archive hashes match the preceding verification. No GPU, real traffic, or automatic network intervention was used in this run.
- At 1% hypothetical prevalence the validation projection is 134.1 alerts/10,000 flows, but the historical diagnostic projects 151.6, above the 150 limit. These are hypothetical point estimates; no independent modern traffic or extractor-unit parity is established. Real shadow-mode gate remains closed.
- Dataset: [UNSW-NB15](https://research.unsw.edu.au/projects/unsw-nb15-dataset), academic research only, commercial use needs owner permission. Original source terms govern; no raw data redistribution.

## Independent reviewer input

Kaggle security_ai_training_material, version 1: two valid FlowRisk design responses each from Gemini 3.8 Flash, GPT-6.3 Astra and Claude Opus 5.5; all six explicitly marked release_ready=false. Gemini 4 Neon completed both tasks but supplied empty response text, so no recommendations were credited. The 32-case shared benchmark (including benign-text augmentation cases) used $0.807448250 total, not solely FlowRisk. These are design suggestions, not model training/evaluation evidence. See [prospective validation protocol](FUTURE-VALIDATION-v3-2026-12-26.md) for independently verified sample-size math, capture separation, abstention and workload/uncertainty safeguards.
