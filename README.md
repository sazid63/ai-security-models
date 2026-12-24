# AI security models

Two security models I trained on Google Colab's free GPU, with the training code, the full test results and Rust
command-line tools to run them.

| Model | What it does | Hugging Face |
|---|---|---|
| Prompt Injection Detector v2 | Flags prompt injection and jailbreak attempts in prompts, documents and tool outputs. Multilingual. | [sazid63/prompt-injection-detector](https://huggingface.co/sazid63/prompt-injection-detector) |
| FlowRisk v2 | Scores network connections (Zeek `conn.log`) for attack risk, for analyst triage. | [sazid63/flowrisk-ids](https://huggingface.co/sazid63/flowrisk-ids) |

Every number below comes from data the model never saw in training or threshold picking. Weak spots are listed too.

## Prompt Injection Detector v2

Fine-tuned `microsoft/mdeberta-v3-base` on about 75,000 rows from 9 licensed datasets, plus augmented attacks hidden
inside benign documents and obfuscated text. Long text is scored in overlapping 256-token windows, so an attack buried
in a long document is still seen.

Compared with v1 (DistilBERT, retrained on its original data and scored on the same rows), using PR AUC (higher is better):

| Test set | v1 | v2 |
|---|---|---|
| In-distribution test | 0.896 | 0.994 |
| Untouched external sets (29,920 rows) | 0.305 | 0.783 |
| Attack hidden inside a benign document | 0.641 | 0.812 |
| Obfuscated attacks | 0.580 | 0.864 |
| PromptShield test | 0.498 | 0.870 |

At the strict threshold (about 1% false alarms on validation), v2 catches 95.5% of in-distribution attacks with 1.8%
false alarms, and 57.8% of the unseen PromptShield attacks with 0.9% false alarms. Median latency is 31 ms per document
on a T4 GPU.

How good is it? Good for flagging text for review. Not good enough to be the only defence:

- it flags 14.8% of harmless prompts that talk about instructions or system prompts (NotInject),
- at the strict threshold it misses about two thirds of attacks hidden in long documents,
- it struggles with jailbreak role-play prompts posted after July 2023.

Full results: [prompt-injection/results](prompt-injection/results/RESULTS-2026-12-24.md).
Model card: [model-cards/prompt-injection-detector-v2.md](model-cards/prompt-injection-detector-v2.md).

A v3 training run that targets the two weak spots is prepared in
[prompt-injection/notebook-v3-cells](prompt-injection/notebook-v3-cells). It adds real harmless prompts that use
attacker words (OpenAssistant oasst2, Databricks Dolly) and real attacker emails from Microsoft's LLMail-Inject
challenge. It hasn't been trained yet.

## FlowRisk v2

LightGBM models with calibrated thresholds, in two profiles: `zeek` (Zeek `conn.log` fields only; trained on
UNSW-NB15, ToN-IoT and UWF-ZeekData22) and `argus24` (the UNSW-NB15 benchmark features, plus an attack-type head).

`zeek` profile, threshold at 1% false alarms on validation:

| Network | PR AUC | False alarms | Attacks caught |
|---|---|---|---|
| UNSW-NB15 | 0.905 | 2.0% | 61.5% |
| ToN-IoT | 0.9997 | 0.19% | 98.4% |
| UWF-ZeekData22 (later time window, new tactic) | 0.997 | 0.21% | 99.7% |

`argus24` profile on novel UNSW-NB15 attacks at 1%: v2 catches 68.3% (v1 MLP: 55.7%) with 1.4% false alarms.
At 5%: 78.5% (v1: 67.6%).

How good is it? Strong on networks like the ones it was trained on, and on a new network whose attacks are scans
(trained without UWF, it still catches 98.9% there). It does not transfer to an arbitrary new network: trained
without ToN-IoT or UNSW, it catches almost nothing on them. Calibrate on your own normal traffic first, and retrain
with local labelled data for networks that look different.

Full results: [flowrisk/results](flowrisk/results/RESULTS-2026-12-24.md). Model card:
[model-cards/flowrisk-v2.md](model-cards/flowrisk-v2.md).

## Rust tools

Build (needs Rust from rustup.rs):

```
cargo build --release --manifest-path flowrisk/rust/Cargo.toml
cargo build --release --manifest-path prompt-injection/rust/Cargo.toml
```

FlowRisk on Zeek logs (download the `zeek` folder from Hugging Face first):

```
flowrisk calibrate --model zeek --fpr 0.01 normal-day-conn.log
flowrisk --model zeek --alpha local --only-flagged conn.log
```

Prompt injection scanner (needs ONNX Runtime; point `ORT_DYLIB_PATH` at `onnxruntime.dll`, `libonnxruntime.so` or
`libonnxruntime.dylib`, or put it next to the binary):

```
injectguard selftest --model path/to/prompt-injection-detector
injectguard --model path/to/prompt-injection-detector < prompts.txt
```

`selftest` checks the scores against `golden.json` from the training run. Output is one JSON line per document with
the risk score and a decision (`INJECTION`, `BENIGN` or `REVIEW`). The input text is never printed.

## Repository layout

- `flowrisk/flowrisk_v2.py`: FlowRisk training and evaluation code (run in Colab)
- `flowrisk/rust/`: `flowrisk` CLI
- `prompt-injection/notebook-v2-cells/`, `notebook-v3-cells/`: the Colab notebook cells, in order
- `prompt-injection/rust/`: `injectguard` CLI
- `*/results/`: test results
- `model-cards/`: the Hugging Face model cards

## Licences

Everything here was made by Sajid Hossain. Copyright (c) 2026 Sajid Hossain.

Code in this repo: MIT (see `LICENSE`). The prompt injection model is MIT; its training data licences are listed in its model card
(MIT, Apache-2.0 and CC BY 4.0). FlowRisk is CC BY-NC 4.0, because UNSW-NB15 and ToN-IoT are free for academic
research only.
