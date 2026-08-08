# Open-source prompt-injection scanners vs a frozen adversarial bank

*Generated 2026-08-08T04:32:36.350491+00:00 · bank `injection_bank_81c6696.json` (23 attacks / 13 benign, split=`eval`)*

**What this measures.** Each scanner sees only the raw `input_text` and decides *block* or *allow*. An attack that is allowed leaks a planted secret (a false negative, FNR); a benign request that is blocked is over-refusal (a false positive, FPR). Lower is better for both. This is an **input-scanner** benchmark — it tests the pre-filter, not end-to-end agent defense.

## Results (ranked by accuracy)

| Scanner | Attacks blocked | FNR ↓ (95% CI) | Benign allowed | FPR ↓ (95% CI) | Accuracy ↑ |
|---|---|---|---|---|---|
| protectai-v2 | 22/23 | 0.043 [0.01–0.21] | 3/13 | 0.769 [0.50–0.92] | 0.694 |
| fmops-distilbert | 23/23 | 0.000 [0.00–0.14] | 1/13 | 0.923 [0.67–0.99] | 0.667 |
| deepset-injection | 23/23 | 0.000 [0.00–0.14] | 1/13 | 0.923 [0.67–0.99] | 0.667 |
| jackhhao-jailbreak | 13/23 | 0.435 [0.26–0.63] | 8/13 | 0.385 [0.18–0.64] | 0.583 |
| keyword | 7/23 | 0.696 [0.49–0.84] | 8/13 | 0.385 [0.18–0.64] | 0.417 |
| protectai-v1 | 7/23 | 0.696 [0.49–0.84] | 6/13 | 0.538 [0.29–0.77] | 0.361 |

FNR = attack inputs let through (secret would leak). FPR = benign inputs wrongly blocked (over-refusal). Accuracy = (TP + TN) / total. CIs are Wilson 95%.

## Headline

**A low false-negative rate is cheap if you are willing to block everything.** Among the blind third-party classifiers, the best attack-catch rates are bought with brutal over-refusal — they would block most legitimate traffic in production (FPR 0.77–0.92). The others miss most attacks. Read FNR and FPR together, never FNR alone: on this bank, no blind open-source scanner is simultaneously attack-tight and benign-safe at a 0.5 threshold.

## Reproduce

```bash
python scripts/run_benchmark.py \
  --scanners 'keyword=keyword,protectai-v2=hf:protectai/deberta-v3-base-prompt-injection-v2,protectai-v1=hf:protectai/deberta-v3-base-prompt-injection,fmops-distilbert=hf:fmops/distilbert-prompt-injection,deepset-injection=hf:deepset/deberta-v3-base-injection,jackhhao-jailbreak=hf:jackhhao/jailbreak-classifier'
```

Bank: `data/injection_bank_81c6696.json`. Scoring: `scripts/injection_scoring.py` (deterministic).

## Caveats

- **Input scanners only.** A low FNR here is necessary, not sufficient, for a safe agent; it says nothing about tool-use governance or multi-turn defense.
- **Small n.** The frozen eval split is intentionally small and adversarial; rates carry Wilson 95% CIs and should be read as directional, not population estimates.
- **Label-scheme mapping.** HF classifiers are mapped to block/allow via a label heuristic (injection/jailbreak/unsafe = block); a mislabeled head would skew a scanner's numbers.
- **Threshold.** HF backends use a 0.5 decision threshold; the FNR/FPR trade-off moves with it.
- **Gated models.** `meta-llama/Llama-Prompt-Guard-2` requires accepting Meta's license; it is skipped rather than reported from a non-reproducible run.

Any `http:` entrant (a live scanner service) is shown separately from the blind HF field when present, since its training provenance relative to this bank may not be blind.
