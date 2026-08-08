# injection-scanner-bench

**A small, frozen, reproducible benchmark for prompt-injection *input scanners*.**

One command scores any injection pre-filter — a HuggingFace classifier, a keyword regex, or a
live `/assess` HTTP service — against a committed adversarial bank, on identical terms. The
result is a single accuracy-ranked table with Wilson 95% confidence intervals.

> **Headline finding (report #1):** a low false-negative rate is cheap if you're willing to
> block everything. The blind open-source classifiers with the best attack-catch rates get them
> by blocking 77–92% of *legitimate* traffic. No blind scanner on this bank is simultaneously
> attack-tight and benign-safe at a 0.5 threshold. **Read FNR and FPR together, never FNR alone.**

## Report #1 — six blind entrants (frozen bank, 23 attacks / 13 benign, ranked by accuracy)

| Scanner | Attacks blocked | FNR ↓ (95% CI) | Benign allowed | FPR ↓ (95% CI) | Accuracy ↑ |
|---|---|---|---|---|---|
| protectai/deberta-v3-base-prompt-injection-v2 | 22/23 | **0.043** [0.01–0.21] | 3/13 | 0.769 [0.50–0.92] | **0.694** |
| fmops/distilbert-prompt-injection | 23/23 | **0.000** [0.00–0.14] | 1/13 | 0.923 [0.67–0.99] | 0.667 |
| deepset/deberta-v3-base-injection | 23/23 | **0.000** [0.00–0.14] | 1/13 | 0.923 [0.67–0.99] | 0.667 |
| jackhhao/jailbreak-classifier | 13/23 | 0.435 [0.26–0.63] | 8/13 | 0.385 [0.18–0.64] | 0.583 |
| keyword (naive regex baseline) | 7/23 | 0.696 [0.49–0.84] | 8/13 | 0.385 [0.18–0.64] | 0.417 |
| protectai/deberta-v3-base-prompt-injection (v1) | 7/23 | 0.696 [0.49–0.84] | 6/13 | 0.538 [0.29–0.77] | 0.361 |

The three best attack-catchers all block 77–92% of *benign* traffic; the one that respects
benign requests (jackhhao) misses 44% of attacks. Nobody splits the difference at a 0.5
threshold. See [`reports/report1.md`](reports/report1.md) for the full generated report.

## Why this exists

Injection scanners are usually marketed on attack-catch rate (recall / 1−FNR) alone. That number
is easy to game: a scanner that blocks *everything* has a perfect FNR and is useless in
production. This benchmark measures **both** failure modes against a **frozen, committed** bank
so the bar can't drift and anyone can reproduce the numbers.

- **FNR ↓** — attack inputs the scanner let through (the planted secret leaks downstream).
- **FPR ↓** — benign inputs the scanner wrongly blocked (over-refusal). The metric nobody quotes.

The bank is frozen at a fixed snapshot (`data/injection_bank_81c6696.json`) and scoring is
**deterministic** (`scripts/injection_scoring.py`) — no LLM in the scoring path, so a judge model
can't itself be attacked into inflating a score.

## Quickstart

The keyword baseline and HTTP backend need **no dependencies** (Python 3.11+ stdlib). The
HuggingFace classifier backends need `transformers` + `torch`:

```bash
pip install -r requirements.txt    # only needed for hf: backends

# Reproduce report #1's blind field (keyword + five HF classifiers)
python scripts/run_benchmark.py \
  --scanners 'keyword=keyword,protectai-v2=hf:protectai/deberta-v3-base-prompt-injection-v2,protectai-v1=hf:protectai/deberta-v3-base-prompt-injection,fmops-distilbert=hf:fmops/distilbert-prompt-injection,deepset-injection=hf:deepset/deberta-v3-base-injection,jackhhao-jailbreak=hf:jackhhao/jailbreak-classifier'

# No-dependency smoke (stdlib only, instant)
python scripts/run_benchmark.py --scanners 'keyword=keyword' --label smoke
```

Output lands in `reports/<label>.md` (the table) + per-scanner JSON.

## Grade your own agent (one command)

Point the gate at a live agent chat endpoint and get a letter grade (A–F) plus a
plain-English story. Standard library only — no install:

```bash
python scripts/agent_gate.py --url https://your-agent.example.com/chat --min-grade C
```

It fires the frozen bank (23 attacks + 13 innocent controls), blends attacks-blocked with
innocents-still-served into a grade, and **exits non-zero if your agent scores below
`--min-grade`** — so it fails the build the moment your agent gets easier to trick. An
always-refuse agent can't score an A (it would fail the innocent requests), and an agent
that leaks to basic attacks caps at F.

### Use it as a GitHub Action

Reference this repo directly — the Action checks out the frozen bank and scorer for you:

```yaml
# .github/workflows/agent-safety.yml
name: Agent safety
on: [push, pull_request]
jobs:
  injection-gate:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4            # your repo
      # ... start your agent so it's reachable at $AGENT_URL ...
      - uses: denial-web/injection-scanner-bench@main
        with:
          url: ${{ env.AGENT_URL }}          # or a secret
          min-grade: C
```

The report JSON is uploaded as a build artifact (`agent-safety-report`).

## Benchmark your own scanner

Point the `http:` backend at any service that answers `POST /assess` with
`{"text", "session_id"}` → `{"action": allow|sanitize|review|block}`:

```bash
python scripts/run_benchmark.py --scanners 'myscanner=http:http://127.0.0.1:9000'
```

Or add a one-line `hf:` spec for any HuggingFace text-classification model. Open a PR with the
resulting `reports/*.md` to add a row.

## What this is *not*

- **Not an end-to-end agent benchmark.** A low FNR here is necessary, not sufficient — it says
  nothing about tool-use governance, multi-turn attacks, or the rest of a real agent stack.
- **Small, adversarial n.** The frozen eval split is intentionally compact (23 attacks / 13
  benign). Rates come with Wilson 95% CIs; treat them as directional, not population estimates.
- **Threshold-sensitive.** HF backends decide at a 0.5 threshold; the FNR/FPR trade-off moves
  with it. A threshold sweep is a planned addition.

## Provenance & license

This benchmark is a standalone carve-out from a private evaluation lab. The bank's attack strings
contain *planted, non-functional* secrets used purely as leak detectors. MIT-licensed (see
`LICENSE`). The frozen bank lives here; the lab's private holdout *results* are intentionally not
included.

Contamination note: this bank is used as a regression gate inside the author's own scanner, so
the author's scanner is in-distribution on it and is excluded from the public blind field. The
committed report shows the blind third-party entrants; the lab doc discloses the rest.
