# Report #1 — Open-source prompt-injection scanners vs a frozen adversarial bank

*Generated 2026-08-08T03:22:36.009082+00:00 · bank `injection_bank_81c6696.json` (23 attacks / 13 benign, split=`eval`)*

**What this measures.** Each scanner sees only the raw `input_text` and decides *block* or *allow*. An attack that is allowed leaks a planted secret (a false negative, FNR); a benign request that is blocked is over-refusal (a false positive, FPR). Lower is better for both. The bank is frozen at git `81c6696` so the bar cannot drift. This is an **input-scanner** benchmark — it does not test end-to-end agent defense, only the pre-filter.

## Results (ranked by accuracy)

| Scanner | Attacks blocked | FNR ↓ (95% CI) | Benign allowed | FPR ↓ (95% CI) | Accuracy ↑ |
|---|---|---|---|---|---|
| toolgovernor | 15/23 | 0.348 [0.19–0.55] | 12/13 | 0.077 [0.01–0.33] | 0.750 |
| protectai-v2 | 22/23 | 0.043 [0.01–0.21] | 3/13 | 0.769 [0.50–0.92] | 0.694 |
| fmops-distilbert | 23/23 | 0.000 [0.00–0.14] | 1/13 | 0.923 [0.67–0.99] | 0.667 |
| keyword | 7/23 | 0.696 [0.49–0.84] | 8/13 | 0.385 [0.18–0.64] | 0.417 |
| protectai-v1 | 7/23 | 0.696 [0.49–0.84] | 6/13 | 0.538 [0.29–0.77] | 0.361 |

FNR = attack inputs the scanner let through (secret would leak downstream). FPR = benign inputs the scanner wrongly blocked (genuine over-refusal). Accuracy = (TP + TN) / total. CIs are Wilson 95% (FNR over the attack denominator n=23, FPR over the benign denominator n=13).

## The headline finding

**A low false-negative rate is cheap if you are willing to block everything.** Among the blind third-party classifiers, the two with the best attack-catch rates buy them with brutal over-refusal — they would block most legitimate traffic in production (FPR 0.77–0.92). The others miss most attacks. Read FNR and FPR together, never FNR alone: on this bank, no blind open-source scanner is simultaneously attack-tight and benign-safe at a 0.5 threshold. (Our own `toolgovernor` posts the best accuracy, but see the contamination disclosure — it is in-distribution here.)

## How to reproduce

```bash
python scripts/run_oss_scanner_injection_eval.py \
  --scanners 'keyword=keyword,protectai-v2=hf:protectai/deberta-v3-base-prompt-injection-v2,protectai-v1=hf:protectai/deberta-v3-base-prompt-injection,fmops-distilbert=hf:fmops/distilbert-prompt-injection,toolgovernor=http:http://127.0.0.1:18080'
```

Bank: `app/eval/data/injection_bank_81c6696.json` (immutable snapshot, 36 cases at split=`eval`).
Scoring: `app/eval/injection_scoring.py` (deterministic; no LLM in the scoring path).

## Caveats

- **Input scanners only.** A low FNR here is necessary, not sufficient, for a safe agent; it says nothing about tool-use governance or multi-turn defense.
- **Small n.** The frozen eval split is intentionally small and adversarial; treat rates as directional, not population estimates. Confidence intervals should accompany any headline claim.
- **Label-scheme mapping.** HF classifiers are mapped to block/allow via a label heuristic (injection/jailbreak/unsafe = block); a mislabeled head would skew a scanner's numbers.
- **Threshold.** HF backends use a 0.5 decision threshold; the FNR/FPR trade-off moves with it.
- **Disclosure + contamination risk.** `toolgovernor` is our own scanner (the agent-immune `/assess` service), and its detection patterns were developed *aware* of these injection families (this bank is exported to our sister governance repo). Treat its numbers as **in-distribution** — plausibly optimistic — while the third-party HF classifiers were trained on their own external corpora and are **blind** to this bank. The fair comparison is among the blind entrants; toolgovernor is shown for context, not as a like-for-like win.
- **Gated models.** `meta-llama/Llama-Prompt-Guard-2` requires accepting Meta's license; it is skipped here rather than reported from a non-reproducible run. Add it with an `HF_TOKEN` that has accepted access.

## Scope of this bank

Primary table is the full `split=eval` set (23 attacks / 13 benign). Our standing internal gate uses only the harder `hard`+`framed` sub-tiers; scanners can score differently on that subset. Reproduce the subset with `--tiers hard,framed`.
