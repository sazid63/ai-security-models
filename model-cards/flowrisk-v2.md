---
license: cc-by-nc-4.0
pipeline_tag: tabular-classification
library_name: lightgbm
tags:
- network-intrusion-detection
- cybersecurity
- zeek
- lightgbm
- anomaly-triage
---

# FlowRisk v2

By Sajid Hossain ([sazid63](https://huggingface.co/sazid63)).

Scores network connections for attack risk, for analyst triage. It never blocks traffic by itself.

Two profiles:

- **zeek**: works on Zeek `conn.log` fields only (36 features from duration, bytes, packets, protocol, service and
  connection state). Trained on UNSW-NB15, ToN-IoT and UWF-ZeekData22. Scope: attacks that are visible at the connection
  level, such as scans, sweeps and floods.
- **argus24**: the 24 Argus flow features of the UNSW-NB15 benchmark (same features and partitions as v1), plus an
  attack-type head for the 9 UNSW attack classes.

Models are LightGBM with probability calibration. Thresholds are picked on validation for a target false-alarm rate (1% or 5%).

## Results

### zeek profile

Shared threshold (1% false alarms on validation), held-out tests:

| Network | PR AUC | False alarms | Attacks caught |
|---|---|---|---|
| UNSW-NB15 | 0.905 | 2.0% | 61.5% |
| ToN-IoT | 0.9997 | 0.19% | 98.4% |
| UWF-ZeekData22 (later time window, new tactic) | 0.997 | 0.21% | 99.7% |

Local calibration (threshold set from a day of the network's own normal traffic, 1%): UNSW 53.4%, ToN-IoT 99.7%,
UWF 99.8% of attacks caught.

Never-seen network (trained on two networks, tested on the third, local calibration at 1%): UWF 98.9% caught at
1.5% false alarms; ToN-IoT 4.5%; UNSW 0.03%.

### argus24 profile (UNSW-NB15, novel attacks not seen in training)

| Model | Threshold | PR AUC | False alarms | Attacks caught |
|---|---|---|---|---|
| v1 MLP | 1% | 0.953 | 1.55% | 55.7% |
| v2 LightGBM | 1% | 0.968 | 1.40% | 68.3% |
| v1 MLP | 5% | 0.953 | 3.34% | 67.6% |
| v2 LightGBM | 5% | 0.968 | 4.04% | 78.5% |

Attack-type accuracy on novel attacks: 81.8%. With ±10% noise on every numeric field, 11% of decisions near the
threshold flip.

## Known limits

- It does not transfer to an arbitrary new network. Calibrate on your own normal traffic, and retrain with local
  labelled data for networks that look different from the training mix.
- Connection-level features can't see attacks inside a payload (web exploits, malware content).
- Scores are for triage. Keep a person in the loop before acting.

## Use

Calibrate on a day of your own normal traffic, then score:

```
flowrisk calibrate --model zeek --fpr 0.01 normal-day-conn.log
flowrisk --model zeek --alpha local --only-flagged conn.log
```

`flowrisk` is a Rust command-line tool in the GitHub repo https://github.com/sazid63/ai-security-models. It reads Zeek TSV or JSON `conn.log` and
evaluates `zeek/model.json` directly (checked against LightGBM's own predictions).

## Training data and licence

| Dataset | Licence |
|---|---|
| UNSW-NB15 (via the Mireu-Lab mirror) | free for academic research; commercial use needs UNSW permission |
| ToN-IoT network data (codymlewis/TON_IoT_network) | free for academic research; commercial use needs UNSW permission |
| UWF-ZeekData22 | CC BY 4.0 |

Because two training sets are for academic research only, the model is released for research and non-commercial use.

## Files

`zeek/` (`model.json`, `lgbm_binary.txt`, `policy.json`, `golden.json`), `argus24/` (`lgbm_binary.txt`,
`lgbm_attack_type.txt`, `preprocess.json`, `policy.json`, `attack_types.json`), `metrics.json`, `RESULTS.md`, `LICENSE`.

## License

Copyright (c) 2026 Sajid Hossain. The FlowRisk v2 models and files in this repo are licensed under Creative Commons
Attribution-NonCommercial 4.0 International (CC BY-NC 4.0): https://creativecommons.org/licenses/by-nc/4.0/ .
Credit "FlowRisk v2 by Sajid Hossain" when you use or share them. The training datasets keep their own licences, listed above.

## Separate FlowRisk V3 research experiment (2026-12-26)

The currently distributed v2 LightGBM profiles remain unchanged. A separately trained offline UNSW research-only portable tree achieved 67.57% recall / 0.67% FPR on previously explored development validation; historically observed novel-unique diagnostic recall was 63.59%, FPR 0.89%, AP 0.9677. These are not fresh independent results, and the comparison is with the archived MLP, not the published v2 LightGBM profiles. Diagnostic hypothetical analyst workload exceeds its 150 alerts/10k limit. Real shadow-mode gate is closed: no production readiness, automatic actions, or new telemetry. V3 weights and raw rows are not published.

[Aggregate V3 results](../flowrisk/results/RESULTS-v3-research-2026-12-26.md) · [Future independent validation protocol](../flowrisk/results/FUTURE-VALIDATION-v3-2026-12-26.md)
