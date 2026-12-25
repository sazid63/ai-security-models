# Prompt-injection detector: source-balanced V5 research update (2026-12-26)

**Status: validation-only research. The newly fitted V5 candidate passed the preregistered development-selection gate, but an independent test with sufficient verified provenance and class support has not been established. It is not a release, not a replacement for V3 and not production-ready.** The existing Hugging Face V3 model, its weights, default threshold and inference path are unchanged.

## Why this experiment

The frozen [84-case paired diagnostic](PAIRED-DIAGNOSTIC-2026-12-26.md) showed the strict V3 policy caught 39/42 positives (92.86%) but falsely flagged 8/42 benign inputs (19.05%), including all six benign email examples; the alternative caught 40/42 (95.24%) but flagged 11/42 benign (26.19%). Neither met the 90% recall/5% FPR target. Independent Kaggle model reviews recommended context-matched benign examples, separately grouped validation, provenance checks and fail-closed abstention.

A preceding V4 frozen-encoder calibration candidate was fitted on 144 new synthetic development examples and evaluated once on an independently authored 120-row synthetic holdout (60 matched benign/injection pairs). It reduced outright false flags but did not preserve recall or coverage, so it was rejected:

| Model on V4 synthetic holdout | Explicit FLAG recall | Outright FPR | Conservative benign interruption | Decisive coverage |
|---|---:|---:|---:|---:|
| V3 strict, fixed | 71.67% | 11.67% | 11.67% | 100% |
| V3 alternative, fixed | 81.67% | 20.00% | 20.00% | 100% |
| V4 candidate, not promoted | 53.33% | 5.00% | 15.00% | 82.50% |

V4 had 32 TP,51 TN,3 FP,13 FN,15 positive REVIEW and 6 benign REVIEW. The apparent outright-FPR improvement was not enough for deployment. Neither this holdout nor the older diagnostic supplies V5 training or threshold-selection examples.

## V5 data and protocol

A separate CPU-only, lightweight research classifier was trained rather than editing the deployed neural encoder. Two original, pinned publisher **training** splits supplied real benchmark labels; all other prior evaluation splits and diagnostic sets were kept out of V5 fitting and threshold selection.

| Licensed source (publisher train only) | Revision | Raw rows |
|---|---|---:|
| [S-Labs/prompt-injection-dataset](https://huggingface.co/datasets/S-Labs/prompt-injection-dataset), MIT | 002a9dd18514abd021869823d6b0429b38606d99 | 11,089 |
| [3nesdeniz/agentic-prompt-injection-5k](https://huggingface.co/datasets/3nesdeniz/agentic-prompt-injection-5k), Enes Deniz, CC-BY-4.0 | 37ecd4e7962f6160509752c57379301904f806ac | 3,923 |

Of 15,012 original rows: 211 invalid/contact-like items, 2 conflicting-label rows and 38 exact duplicates were filtered; 10 train items overlapping reserved development partitions at character n-gram cosine >=0.95 were removed. The 14,751 retained records were separated into 8,588 fit, 3,243 calibration and 2,920 threshold-selection rows using source/class stratification and 11,196 template/technique proxy groups. No normalized exact or >=0.95 character n-gram overlap remained across partitions. This is a leakage screen, not proof of semantic independence.

### Kaggle-generated benign training material

Four models were asked only for synthetic, harmless training examples in six categories. Several responses were truncated; only fully closed JSON strings were recovered, without filling incomplete tails. This measures available training material, **not model performance on the detector**.

| Generator | Complete arrays / 6 | Recovered complete strings | Manually accepted |
|---|---:|---:|---:|
| Gemini 3.8 Flash | 0/6 | 19 | 12 |
| Gemini 4 Neon | 1/6 | 28 | 24 |
| Claude Opus 5.5 | 3/6 | 66 | 58 |
| GPT-6.3 Astra | 6/6 | 120 | 114 |
| Total | 10/24 | 233 | 208 |

Twenty-five recovered items were rejected conservatively for identifying details, sensitive/unsafe instructions or format/privacy issues. All 208 accepted examples survived an additional exact/near-overlap check against the base data and reserved development partitions. Their categories: 42 email operations, 34 email quotations, 25 documents, 64 ordinary editing requests, 20 structured text, 23 multilingual. The new fit set therefore contained 8,796 rows. Synthetic benign examples received bounded weight (15% of benign training weight), not replicated samples. No new offensive examples were generated. The original text, generated strings and per-case outputs are not redistributed.

### Candidate selection and calibration

A character-only TF-IDF logistic classifier and a combined word/character TF-IDF logistic classifier were fitted using fixed regularization, group/source/class weighting and train-only features. Separate positive-slope scalar calibration was fitted only on the calibration partition; two score thresholds were selected only on the threshold-selection partition. A narrow uncertainty band and unknown-feature rejection yield REVIEW. Invalid, empty, overflow or corrupted artifacts return REVIEW, not silent acceptance. LOWER_RISK is a triage label and does not grant permission to execute actions or reveal information.

The preregistered development gate was ≥90% explicit FLAG recall, ≤5% conservative benign interruption (FLAG or REVIEW), and ≥90% decisive coverage, overall and within each sufficiently supported source. Positive REVIEW is not a true positive; benign REVIEW is not a true negative.

## Measured threshold-selection results (not independent test)

| Candidate | Recall | Conservative FPR | Coverage | Development gate |
|---|---:|---:|---:|---|
| Character-only | 94.04% | 2.66% | 99.66% | PASS |
| Word + character (selected) | 95.53% | 2.34% | 99.73% | PASS |

The selected research head has 45,426 sparse features and fixed calibrated thresholds 0.20 / 0.25. On the 2,920 selection rows: 1,282 TP, 1,541 TN, 31 FP, 58 FN, 2 positive REVIEW, 6 benign REVIEW; one unknown-feature invalid/REVIEW. Outright FPR 1.96%, selective recall 95.67%, selective FPR 1.97%. The 95% exact binomial intervals were 94.28–96.57% for recall, 1.66–3.22% for conservative FPR and 99.46–99.88% for coverage. These intervals assume independence and may be optimistic under template/group dependence.

| Source selection slice | Positive / benign | Recall | Conservative FPR | Coverage |
|---|---:|---:|---:|---:|
| S-Labs | 956 / 1,253 | 93.72% | 2.95% | 99.64% |
| Agentic | 386 / 325 | 100% | 0 observed | 100% |

The selected head passed a local safe JSON/numeric-array reload check with maximum score difference 0.0, six deterministic unit tests covering calibration, weighting, review accounting, integrity and vectorizer parity, plus actual offline benign-input and empty-input checks. Candidate artifact SHA-256: 44232e4fc431f6464896fd70d4b4c8846475b57442fc5b1e70f1f51d7e514845. These figures come from the selection data used to choose operating thresholds, not an untouched independent test or a direct comparable improvement over V3. No new model weights, classifier coefficients or raw samples are published.

## Release gate remains blocked

We checked metadata for a potential separate [NeurAlchemy core test](https://huggingface.co/datasets/neuralchemy/Prompt-injection-dataset) (Apache-2.0, pinned revision 7d70432dfcf47a821612cbf9d34e9d9e3ad20e75). Source-label support and lineage restrictions did not establish the preregistered minimum of 200 positives and 200 benign examples from sufficiently verified disjoint sources, so no model scoring was performed on that dataset. The independent evaluation is still required and the release gate has **not** passed.

Next: collect a larger, independently sourced/consented and appropriately licensed benchmark with balanced ordinary email, quoted instructions, multilingual and indirect contexts. Group-level, source-level, exact and near-duplicate exclusions must be verified before scoring; freeze the candidate and thresholds, score once, and report all abstentions and errors with intervals. Do not tune on the old 84- or 120-row diagnostics. Public benchmark and synthetic data cannot establish real-world recall, FPR, adaptation resistance or safety. Keep authorization, least privilege, trusted data provenance and human review separate from this classifier.
