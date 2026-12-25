# AI security models

Two security models I trained on Google Colab's free GPU, with the training code, the full test results and Rust
command-line tools to run them.

| Model | What it does | Hugging Face |
|---|---|---|
| Prompt Injection Detector v3 | Flags prompt injection and jailbreak attempts in prompts, documents, emails and tool outputs. Multilingual. | [sazid63/prompt-injection-detector](https://huggingface.co/sazid63/prompt-injection-detector) |
| FlowRisk v2 | Scores network connections (Zeek `conn.log`) for attack risk, for analyst triage. | [sazid63/flowrisk-ids](https://huggingface.co/sazid63/flowrisk-ids) |

Every number below comes from data the model never saw in training or threshold picking. Weak spots are listed too.

## Prompt Injection Detector v3

Fine-tuned `microsoft/mdeberta-v3-base` on 81,897 rows (72,144 from 11 licensed datasets plus 9,753 augmented attacks
hidden inside benign documents and obfuscated text). Long text is scored in overlapping 256-token windows, so an attack
buried in a long document is still seen.

v3 was trained to fix v2's two weak spots: attacks hidden in emails, and false alarms on harmless prompts that use words
like "ignore" or "system prompt". It adds real attacker emails from Microsoft's LLMail-Inject challenge, real harmless
prompts from OpenAssistant oasst2 and real instructions from Databricks Dolly.

v2 and v3 scored on the same rows, at the strict threshold (about 1% false alarms on validation):

| Test set | v2 caught / false alarms | v3 caught / false alarms |
|---|---|---|
| In-distribution test | 95.2% / 1.4% | 94.4% / 1.2% |
| All external sets together (30,119 rows) | 56.4% / 4.7% | 55.6% / 6.1% |
| Held-out attack emails (LLMail-Inject) | 23.1% | 87.2% |
| Normal emails (LLMail-Inject) | 0% false alarms | 2.5% false alarms |
| Harmless prompts with trigger words (NotInject) | 14.5% false alarms | 8.9% false alarms |
| Attack hidden inside a benign document | 31.7% / 4.9% | 38.0% / 5.4% |

v1 (DistilBERT) to v2 was the big jump: external PR AUC went from 0.305 to 0.783. v3 is 0.766. Median latency is 30 ms per
document on a T4 GPU.

How good is it? Good for flagging text for review, and now much better on email. Not good enough to be the only defence:

- across the other external sets it is a little worse than v2,
- at the strict threshold it still misses about 60% of attacks hidden in long documents,
- don't use the looser 0.05 threshold on email: it flags 72% of normal emails,
- the email test was split by text, not by attacker, so 87% may be optimistic.

Full results: [v3](prompt-injection/results/RESULTS-v3-2026-12-25.md), [v2](prompt-injection/results/RESULTS-2026-12-24.md).
Model cards: [v3](model-cards/prompt-injection-detector-v3.md), [v2](model-cards/prompt-injection-detector-v2.md).

Paired diagnostic (84 synthetic cases): V3 strict caught 39/42 injections and flagged 8/42 benign cases. See the [verified LLM comparison and case-level predictions](prompt-injection/results/PAIRED-DIAGNOSTIC-2026-12-26.md). This is a small diagnostic set, not a production accuracy estimate.

Training code: [prompt-injection/notebook-v3-cells](prompt-injection/notebook-v3-cells), in Colab order.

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
(MIT, Apache-2.0, CC BY 4.0 and CC BY-SA 3.0). FlowRisk is CC BY-NC 4.0, because UNSW-NB15 and ToN-IoT are free for academic
research only.
