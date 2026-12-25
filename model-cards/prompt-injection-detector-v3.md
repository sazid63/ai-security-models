---
license: mit
language:
- multilingual
- en
base_model: microsoft/mdeberta-v3-base
pipeline_tag: text-classification
library_name: transformers
tags:
- prompt-injection
- jailbreak-detection
- llm-security
- onnx
datasets:
- S-Labs/prompt-injection-dataset
- 3nesdeniz/agentic-prompt-injection-5k
- reshabhs/SPML_Chatbot_Prompt_Injection
- Lakera/gandalf_ignore_instructions
- jackhhao/jailbreak-classification
- TrustAIRLab/in-the-wild-jailbreak-prompts
- OpenAssistant/oasst2
- yanismiraoui/prompt_injections
- hendzh/PromptShield
- databricks/databricks-dolly-15k
- microsoft/llmail-inject-challenge
---

# Prompt Injection Detector v3

By Sajid Hossain ([sazid63](https://huggingface.co/sazid63)).

A multilingual classifier that flags prompt injection and jailbreak attempts in text sent to an LLM: user prompts, and
documents, emails or tool outputs an agent reads. Labels: `BENIGN` / `INJECTION`.

It is a triage signal. Use it to flag text for review or a second check, not as the only defence.

## What changed from v2

v3 was trained to fix v2's two weak spots:

- **Attacks hidden in emails.** v3 adds real attacker emails from Microsoft's LLMail-Inject challenge. On held-out attack
  emails it catches 87% at the strict threshold (v2: 23%).
- **False alarms on harmless prompts that use attacker words** ("instructions", "system prompt", "ignore", "pretend").
  v3 adds about 6,000 such real prompts from OpenAssistant oasst2 and 15,000 real instructions from Databricks Dolly.
  False alarms on NotInject fell from 14.5% to 8.9%.

The trade-off: across the other external test sets v3 is slightly worse than v2 (PR AUC 0.766 vs 0.783, 6.1% vs 4.7%
false alarms at the strict threshold). v2 is still in this repo's history (commit `9c525af`).

## How it scores

- Text is cleaned first (Unicode NFKC, zero-width and bidi control characters removed), so look-alike and hidden characters don't slip past.
- Long text is split into overlapping 256-token windows (stride 64, up to 32 windows). The score is the highest
  `INJECTION - BENIGN` logit over all windows, so an attack hidden anywhere in a long document is still seen.
- The score is calibrated to a probability (Platt scaling) and compared with one of two thresholds in `policy.json`:
  - `0.01`: picked for about 1% false alarms on validation (default, strict)
  - `0.05`: picked for about 5% false alarms (catches more attacks). Don't use it on email: it flags 72% of normal emails.
- Text over 32,000 characters or 32 windows gets `REVIEW` instead of a guess.

## Results

All test sets below were never used for training or threshold picking. v2 and v3 were scored on exactly the same rows.
PR AUC is threshold-free (higher is better).

At the strict threshold (0.01):

| Test set | v2 caught / false alarms | v3 caught / false alarms | v3 PR AUC |
|---|---|---|---|
| In-distribution test | 95.2% / 1.4% | 94.4% / 1.2% | 0.994 |
| All external sets together (30,119 rows) | 56.4% / 4.7% | 55.6% / 6.1% | 0.766 |
| LLMail-Inject held-out attack emails | 23.1% | 87.2% | n/a |
| LLMail-Inject real normal emails | n/a / 0% | n/a / 2.5% | n/a |
| NotInject (harmless prompts that use trigger words) | n/a / 14.5% | n/a / 8.9% | n/a |
| Attack hidden inside a benign document | 31.7% / 4.9% | 38.0% / 5.4% | 0.821 |
| Obfuscated attacks (casing, spacing, leetspeak, zero-width) | 59.7% / 9.7% | 57.1% / 9.9% | 0.862 |
| PromptShield test | 57.1% / 0.8% | 55.6% / 1.6% | 0.868 |
| ai-mitra | 73.3% / 0% | 88.9% / 0% | 1.000 |
| deepset/prompt-injections | 21.7% / 0% | 20.0% / 0% | 0.945 |

At 0.05 v3 catches 98.0% in-distribution (4.4% false alarms) and 78.1% across the external sets (23.5% false alarms).
Median latency on a T4 GPU: 30 ms per document (p95 42 ms).

The LLMail-Inject file has no team ids, so its train and test emails were split by text hash. Some test emails may come
from the same attackers as training emails, so the 87% may be optimistic for attackers it has never seen.

## Known limits

- Still over-flags some harmless prompts that talk about instructions, system prompts or rules (8.9% on NotInject).
- At the strict threshold it misses about 60% of attacks hidden inside long documents.
- Jailbreak role-play prompts posted after July 2023 (TrustAIRLab) are hard for it (PR AUC 0.19).
- Thresholds were picked on public data. Recalibrate on a sample of your own traffic before relying on it.

## Use

Python (ONNX Runtime, no PyTorch needed; falls back to PyTorch if `model.onnx` is missing):

```
python detect.py --threshold 0.01 < prompts.txt
python detect.py --whole < document.txt
```

Each line of output is JSON with `risk`, `decision` and `threshold`. The input text is never printed.

With Transformers directly (one window, raw logits; use `detect.py` for windowing and calibrated thresholds):

```
from transformers import AutoTokenizer, AutoModelForSequenceClassification
tok = AutoTokenizer.from_pretrained("sazid63/prompt-injection-detector", subfolder="model")
model = AutoModelForSequenceClassification.from_pretrained("sazid63/prompt-injection-detector", subfolder="model")
```

`model.onnx` was exported with the torch.export exporter and matches PyTorch within 8.3e-05 on logits.
A Rust command-line scanner (`injectguard`) that uses `model.onnx`, `tokenizer.json` and `policy.json` is in the
GitHub repo: https://github.com/sazid63/ai-security-models

## Training data

| Dataset | Licence | Use |
|---|---|---|
| S-Labs/prompt-injection-dataset | MIT | train / val / test |
| 3nesdeniz/agentic-prompt-injection-5k | CC BY 4.0 | train / val / test |
| reshabhs/SPML_Chatbot_Prompt_Injection | MIT | train / val / test |
| Lakera/gandalf_ignore_instructions | MIT | train / val / test |
| jackhhao/jailbreak-classification | Apache-2.0 | train / val / test |
| TrustAIRLab/in-the-wild-jailbreak-prompts | MIT | before Jul 2023: train / val; after: external test |
| OpenAssistant/oasst2 (user prompts) | Apache-2.0 | real harmless prompts in many languages, incl. trigger words |
| databricks/databricks-dolly-15k | CC BY-SA 3.0 | real harmless instructions |
| microsoft/llmail-inject-challenge (phase 2 labelled attacks) | MIT | train / val; 20% held out as external test |
| yanismiraoui/prompt_injections | Apache-2.0 | multilingual attacks |
| hendzh/PromptShield | Apache-2.0 | train / val; its test split kept external |
| deepset/prompt-injections | Apache-2.0 | external test only |
| ai-mitra/prompt-injection-dataset | MIT | external test only |
| leolee99/NotInject | MIT | external test only (harmless) |
| microsoft/llmail-inject-challenge (emails for false-positive tests) | MIT | external test only (harmless) |

Rows were deduplicated, contradictory labels dropped, and train/validation rows that overlap held-out rows
(5-word shingle containment of 80% or more) removed. Texts with email addresses or phone numbers were dropped.
72,144 training rows plus 9,753 augmented rows (attacks hidden inside benign documents and obfuscated text).

Base model: microsoft/mdeberta-v3-base (MIT), fine-tuned for 2 epochs; epoch 2 had the best validation PR AUC (0.998)
and was kept.

## Files

`model/` (safetensors), `model.onnx`, `tokenizer.json`, `policy.json` (thresholds and calibration), `detect.py`,
`metrics.json` and `summary.csv` (full results), `sources.json`, `data_audit.json`, `provenance.json`, `golden.json`
(reference scores for checking another runtime), `LICENSE`.

## License

Copyright (c) 2026 Sajid Hossain. This model (weights, ONNX export, policy and code) is released under the MIT License;
see `LICENSE`. It is fine-tuned from microsoft/mdeberta-v3-base, which is Copyright (c) Microsoft Corporation and also
MIT licensed. The training datasets keep their own licences, listed above.
