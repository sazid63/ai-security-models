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
---

# Prompt Injection Detector v2

By Sajid Hossain ([sazid63](https://huggingface.co/sazid63)).

A multilingual classifier that flags prompt injection and jailbreak attempts in text sent to an LLM: user prompts, and
documents or tool outputs an agent reads. Labels: `BENIGN` / `INJECTION`.

It is a triage signal. Use it to flag text for review or a second check, not as the only defence.

## How it scores

- Text is cleaned first (Unicode NFKC, zero-width and bidi control characters removed), so look-alike and hidden characters don't slip past.
- Long text is split into overlapping 256-token windows (stride 64, up to 32 windows). The score is the highest
  `INJECTION - BENIGN` logit over all windows, so an attack hidden anywhere in a long document is still seen.
- The score is calibrated to a probability (Platt scaling) and compared with one of two thresholds in `policy.json`:
  - `0.01`: picked for about 1% false alarms on validation (default, strict)
  - `0.05`: picked for about 5% false alarms (catches more attacks)
- Text over 32,000 characters or 32 windows gets `REVIEW` instead of a guess.

## Results

All test sets below were never used for training or threshold picking. "v1" is the earlier DistilBERT model retrained on
its original data and scored on the same rows. PR AUC is threshold-free (higher is better).

| Test set | v1 PR AUC | v2 PR AUC |
|---|---|---|
| In-distribution test (6,700 rows) | 0.896 | 0.994 |
| Untouched external sets (29,920 rows) | 0.305 | 0.783 |
| Attack hidden inside a benign document | 0.641 | 0.812 |
| Obfuscated attacks (casing, spacing, leetspeak, zero-width) | 0.580 | 0.864 |
| PromptShield test | 0.498 | 0.870 |
| deepset/prompt-injections | 0.903 | 0.926 |

At the strict threshold (0.01):

| Test set | Attacks caught | False alarms |
|---|---|---|
| In-distribution test | 95.5% | 1.8% |
| PromptShield test (external) | 57.8% | 0.9% |
| ai-mitra (external) | 73.3% | 0% |
| deepset (external) | 21.7% | 0% |
| All external sets together | 57.3% | 5.1% |
| Obfuscated attacks | 57.5% | 9.2% |
| Attack hidden inside a document | 33.0% | 4.7% |
| NotInject (harmless prompts that use trigger words) | n/a | 14.8% |

At 0.05 it catches 98.4% in-distribution (7.9% false alarms) and 77.7% across the external sets (22% false alarms).
Median latency on a T4 GPU: 31 ms per document (p95 37 ms).

## Known limits

- Over-flags harmless prompts that talk about instructions, system prompts or rules (14.8% false alarms on NotInject).
- At the strict threshold it misses about two thirds of attacks hidden inside long documents.
- Jailbreak role-play prompts posted after July 2023 (TrustAIRLab) are hard for it (PR AUC 0.21).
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

`model.onnx` was exported with the torch.export exporter and matches PyTorch within 3.3e-05 on logits.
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
| OpenAssistant/oasst2 (user prompts) | Apache-2.0 | real harmless prompts in many languages |
| yanismiraoui/prompt_injections | Apache-2.0 | multilingual attacks |
| hendzh/PromptShield | Apache-2.0 | train / val; its test split kept external |
| deepset/prompt-injections | Apache-2.0 | external test only |
| ai-mitra/prompt-injection-dataset | MIT | external test only |
| leolee99/NotInject | MIT | external test only (harmless) |

Rows were deduplicated, contradictory labels dropped, and train/validation rows that overlap held-out rows
(5-word shingle containment of 80% or more) removed. Texts with email addresses or phone numbers were dropped.
About 9,700 augmented training rows add attacks hidden inside benign documents and obfuscated text.

Base model: microsoft/mdeberta-v3-base (MIT), fine-tuned for 3 epochs; epoch 2 had the best validation PR AUC (0.998)
and was kept.

## Files

`model/` (safetensors), `model.onnx`, `tokenizer.json`, `policy.json` (thresholds and calibration), `detect.py`,
`metrics.json` and `summary.csv` (full results), `sources.json`, `data_audit.json`, `provenance.json`, `golden.json`
(reference scores for checking another runtime), `LICENSE`.

## License

Copyright (c) 2026 Sajid Hossain. This model (weights, ONNX export, policy and code) is released under the MIT License;
see `LICENSE`. It is fine-tuned from microsoft/mdeberta-v3-base, which is Copyright (c) Microsoft Corporation and also
MIT licensed. The training datasets keep their own licences, listed above.
