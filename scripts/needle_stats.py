"""Paired statistics for hard-needle head-to-head comparisons.

Ported from ``gat-ahs-training/scripts/phase1e_paired_analysis.py`` (McNemar
exact, Wilson CI, paired-diff bootstrap) plus Fisher's method for combining
independent replicate p-values.
"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from typing import Any


def mcnemar_exact_p(b: int, c: int) -> float:
    """Two-sided exact McNemar test via Binomial(n=b+c, p=0.5) tail.

    ``b`` = baseline-only correct, ``c`` = candidate-only correct.
    Returns 1.0 when there are no discordant pairs.
    """
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2**n)
    return min(1.0, 2.0 * tail)


def wilson_ci(p: float, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion."""
    if n <= 0:
        return (0.0, 0.0)
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    spread = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - spread), min(1.0, centre + spread))


def paired_diff_bootstrap_ci(
    hits_a: Sequence[int],
    hits_b: Sequence[int],
    n_boot: int = 10000,
    seed: int = 1234,
) -> tuple[float, float]:
    """Percentile bootstrap 95% CI for mean(hits_b_i - hits_a_i)."""
    n = len(hits_a)
    if n == 0 or n != len(hits_b):
        return (0.0, 0.0)
    rng = random.Random(seed)
    pairs = list(zip(hits_a, hits_b, strict=True))
    diffs: list[float] = []
    for _ in range(n_boot):
        sample = [pairs[rng.randrange(n)] for _ in range(n)]
        diffs.append(sum(b - a for a, b in sample) / n)
    diffs.sort()
    lo = diffs[int(0.025 * n_boot)]
    hi = diffs[int(0.975 * n_boot)]
    return (lo, hi)


def _chi2_sf_df4(x: float) -> float:
    """Survival function of chi-square with 4 df (closed form)."""
    if x <= 0:
        return 1.0
    return (1.0 + x / 2.0) * math.exp(-x / 2.0)


def fishers_combined(p1: float, p2: float) -> dict[str, float]:
    """Fisher's method combining two independent two-sided p-values (df=4)."""
    p1 = max(float(p1), 1e-300)
    p2 = max(float(p2), 1e-300)
    chi2 = -2.0 * (math.log(p1) + math.log(p2))
    return {"chi2": chi2, "df": 4, "p_combined": _chi2_sf_df4(chi2)}


def paired_subset_metrics(
    hits_a: Sequence[int],
    hits_b: Sequence[int],
    label: str = "overall",
    *,
    n_boot: int = 10000,
    seed: int = 1234,
) -> dict[str, Any]:
    """Contingency + McNemar + Wilson + bootstrap CI for one aligned subset.

    ``hits_a`` / ``hits_b`` are 0/1 vectors aligned by example.
    Difference is reported as B - A (candidate minus baseline).
    """
    n = len(hits_a)
    if n != len(hits_b):
        raise ValueError(f"hit vector length mismatch: A={len(hits_a)} B={len(hits_b)}")
    pa = sum(hits_a) / n if n else 0.0
    pb = sum(hits_b) / n if n else 0.0
    pairs = list(zip(hits_a, hits_b, strict=True))
    a_only = sum(1 for ha, hb in pairs if ha and not hb)
    b_only = sum(1 for ha, hb in pairs if hb and not ha)
    both = sum(1 for ha, hb in pairs if ha and hb)
    neither = sum(1 for ha, hb in pairs if not ha and not hb)
    p = mcnemar_exact_p(a_only, b_only)
    diff_lo, diff_hi = paired_diff_bootstrap_ci(hits_a, hits_b, n_boot=n_boot, seed=seed)
    return {
        "label": label,
        "n": n,
        "A_acc": pa,
        "B_acc": pb,
        "B_minus_A": pb - pa,
        "A_only": a_only,
        "B_only": b_only,
        "both_correct": both,
        "both_wrong": neither,
        "discordant_pairs": a_only + b_only,
        "mcnemar_p_two_sided": p,
        "paired_diff_ci95": [diff_lo, diff_hi],
        "A_ci95_wilson": list(wilson_ci(pa, n)),
        "B_ci95_wilson": list(wilson_ci(pb, n)),
    }


def align_needle_hits(
    results_a: list[dict],
    results_b: list[dict],
    *,
    model_a: str,
    model_b: str,
) -> tuple[list[str], list[int], list[int], list[str]]:
    """Align per-example needle_hit vectors from two ``run_benchmark`` result lists.

    Each item in ``results_*`` is ``{"task": {"id": ...}, "results": {mid: {...}}}``.
    Returns ``(task_ids, hits_a, hits_b, needle_types)`` for tasks present in both
    with a scored ``needle_hit`` (errors / missing scores are skipped).
    """
    by_a: dict[str, dict] = {}
    for item in results_a:
        tid = (item.get("task") or {}).get("id")
        if tid:
            by_a[tid] = item
    by_b: dict[str, dict] = {}
    for item in results_b:
        tid = (item.get("task") or {}).get("id")
        if tid:
            by_b[tid] = item

    task_ids: list[str] = []
    hits_a: list[int] = []
    hits_b: list[int] = []
    types: list[str] = []
    for tid in sorted(set(by_a) & set(by_b)):
        da = (by_a[tid].get("results") or {}).get(model_a) or {}
        db = (by_b[tid].get("results") or {}).get(model_b) or {}
        if da.get("error") or db.get("error"):
            continue
        sa = da.get("scores") or {}
        sb = db.get("scores") or {}
        if "needle_hit" not in sa or "needle_hit" not in sb:
            continue
        task_ids.append(tid)
        hits_a.append(1 if sa.get("needle_hit") else 0)
        hits_b.append(1 if sb.get("needle_hit") else 0)
        types.append(
            str(
                sa.get("needle_type")
                or sb.get("needle_type")
                or (by_a[tid].get("task") or {}).get("expected_patterns", {}).get("target_needle_type")
                or "unknown"
            )
        )
    return task_ids, hits_a, hits_b, types


def paired_needle_analysis(
    hits_a: Sequence[int],
    hits_b: Sequence[int],
    needle_types: Sequence[str],
    *,
    retrieval_types: tuple[str, ...] = ("budget", "deadline"),
    n_boot: int = 10000,
    seed: int = 1234,
) -> dict[str, Any]:
    """Full paired analysis: overall, per-type, and retrieval-bottleneck subset."""
    if not (len(hits_a) == len(hits_b) == len(needle_types)):
        raise ValueError("hits_a, hits_b, and needle_types must be the same length")

    overall = paired_subset_metrics(hits_a, hits_b, label="overall", n_boot=n_boot, seed=seed)
    by_type: dict[str, dict[str, Any]] = {}
    for t in sorted(set(needle_types)):
        idx = [i for i, tt in enumerate(needle_types) if tt == t]
        by_type[t] = paired_subset_metrics(
            [hits_a[i] for i in idx],
            [hits_b[i] for i in idx],
            label=t,
            n_boot=n_boot,
            seed=seed,
        )
    idx = [i for i, tt in enumerate(needle_types) if tt in retrieval_types]
    retrieval = paired_subset_metrics(
        [hits_a[i] for i in idx],
        [hits_b[i] for i in idx],
        label="+".join(retrieval_types) + " (retrieval subset)",
        n_boot=n_boot,
        seed=seed,
    )
    return {
        "n": len(hits_a),
        "overall": overall,
        "by_needle_type": by_type,
        "retrieval_subset": retrieval,
    }


def compare_needle_runs(
    results_a: list[dict],
    results_b: list[dict],
    model_a: str,
    model_b: str,
    *,
    n_boot: int = 10000,
    seed: int = 1234,
) -> dict[str, Any]:
    """Align two hard-needle benchmark result lists and run paired analysis."""
    task_ids, hits_a, hits_b, types = align_needle_hits(results_a, results_b, model_a=model_a, model_b=model_b)
    analysis = paired_needle_analysis(hits_a, hits_b, types, n_boot=n_boot, seed=seed)
    analysis["model_a"] = model_a
    analysis["model_b"] = model_b
    analysis["task_ids"] = task_ids
    return analysis


def compare_saved_reports(
    baseline_report: dict[str, Any],
    candidate_report: dict[str, Any],
    *,
    baseline_model: str | None = None,
    candidate_model: str | None = None,
    n_boot: int = 10000,
    seed: int = 1234,
) -> dict[str, Any]:
    """Run paired analysis directly from committed compact bench reports."""
    baseline_model = baseline_model or next(iter(baseline_report.get("models") or []), None)
    candidate_model = candidate_model or next(iter(candidate_report.get("models") or []), None)
    if not baseline_model or not candidate_model:
        raise ValueError("Both reports must identify a model")

    baseline_manifest = baseline_report.get("eval_manifest") or {}
    candidate_manifest = candidate_report.get("eval_manifest") or {}
    for key in ("source_sha256", "task_ids_sha256", "task_count"):
        if baseline_manifest.get(key) != candidate_manifest.get(key):
            raise ValueError(f"Cannot pair reports: manifest {key} differs")

    def _rows(report: dict[str, Any], model_id: str) -> dict[str, dict[str, Any]]:
        rows: dict[str, dict[str, Any]] = {}
        for row in report.get("per_task") or []:
            task_id = row.get("task_id")
            data = (row.get("results") or {}).get(model_id)
            if not task_id or not isinstance(data, dict):
                raise ValueError(f"Missing result for model {model_id!r}")
            if data.get("error"):
                raise ValueError(f"Cannot pair errored result {task_id}: {data.get('error')}")
            if data.get("needle_hit") is None:
                raise ValueError(f"Missing needle_hit for {task_id}")
            rows[str(task_id)] = {
                "hit": 1 if data["needle_hit"] else 0,
                "needle_type": str(row.get("needle_type") or "unknown"),
            }
        return rows

    baseline_rows = _rows(baseline_report, baseline_model)
    candidate_rows = _rows(candidate_report, candidate_model)
    if set(baseline_rows) != set(candidate_rows):
        missing_candidate = sorted(set(baseline_rows) - set(candidate_rows))
        missing_baseline = sorted(set(candidate_rows) - set(baseline_rows))
        raise ValueError(
            "Cannot pair reports: task ids differ "
            f"(candidate missing={missing_candidate[:3]}, "
            f"baseline missing={missing_baseline[:3]})"
        )

    task_ids = sorted(baseline_rows)
    hits_a = [baseline_rows[task_id]["hit"] for task_id in task_ids]
    hits_b = [candidate_rows[task_id]["hit"] for task_id in task_ids]
    types = [baseline_rows[task_id]["needle_type"] for task_id in task_ids]
    analysis = paired_needle_analysis(
        hits_a,
        hits_b,
        types,
        n_boot=n_boot,
        seed=seed,
    )
    analysis.update(
        {
            "model_a": baseline_model,
            "model_b": candidate_model,
            "task_ids": task_ids,
        }
    )
    return analysis


def paired_regression_detected(
    analysis: dict[str, Any],
    *,
    alpha: float = 0.05,
    practical_margin: float = 0.0,
) -> bool:
    """True when paired evidence shows a statistically meaningful regression."""
    overall = analysis["overall"]
    diff = float(overall["B_minus_A"])
    p_value = float(overall["mcnemar_p_two_sided"])
    ci_upper = float(overall["paired_diff_ci95"][1])
    return diff < -practical_margin and (p_value < alpha or ci_upper < -practical_margin)
