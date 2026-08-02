"""Retrieval and generation metrics.

Everything here works on ``qrels`` in the standard TREC shape::

    {query_id: {chunk_id: relevance_grade}}

with grade 0 (or absent) meaning not relevant. Graded metrics (nDCG) use the
grade; binary metrics (recall, precision, MRR) treat any grade > 0 as relevant.
"""

from __future__ import annotations

import math
from typing import Callable, Dict, List, Optional, Sequence


def _relevant_set(judgments: Dict[str, int]) -> set:
    return {cid for cid, grade in judgments.items() if grade > 0}


def recall_at_k(retrieved: Sequence[str], judgments: Dict[str, int], k: int = 10) -> float:
    """Fraction of all relevant items that made it into the top k.

    This is the metric that matters most for RAG: a passage the retriever misses
    is a passage the generator can never use.
    """
    relevant = _relevant_set(judgments)
    if not relevant:
        return 0.0
    return len(set(retrieved[:k]) & relevant) / len(relevant)


def precision_at_k(retrieved: Sequence[str], judgments: Dict[str, int], k: int = 10) -> float:
    """Fraction of the top k that is relevant. Proxy for context-window waste."""
    if k == 0:
        return 0.0
    relevant = _relevant_set(judgments)
    return len(set(retrieved[:k]) & relevant) / min(k, max(len(retrieved), 1))


def hit_rate_at_k(retrieved: Sequence[str], judgments: Dict[str, int], k: int = 10) -> float:
    """1.0 if at least one relevant item is in the top k."""
    return 1.0 if set(retrieved[:k]) & _relevant_set(judgments) else 0.0


def reciprocal_rank(retrieved: Sequence[str], judgments: Dict[str, int], k: int = 10) -> float:
    """1 / rank of the first relevant item, else 0."""
    relevant = _relevant_set(judgments)
    for i, cid in enumerate(retrieved[:k], start=1):
        if cid in relevant:
            return 1.0 / i
    return 0.0


def dcg(gains: Sequence[float]) -> float:
    return sum(g / math.log2(i + 1) for i, g in enumerate(gains, start=1))


def ndcg_at_k(retrieved: Sequence[str], judgments: Dict[str, int], k: int = 10) -> float:
    """Normalized discounted cumulative gain.

    Rewards putting *highly* relevant items near the top, not merely relevant
    ones. The discount is logarithmic, so rank 1 vs 2 matters far more than
    rank 9 vs 10 - which matches how a generator actually uses its context.
    """
    if not judgments:
        return 0.0
    actual = dcg([float(judgments.get(cid, 0)) for cid in retrieved[:k]])
    ideal = dcg(sorted((float(g) for g in judgments.values()), reverse=True)[:k])
    return actual / ideal if ideal > 0 else 0.0


def average_precision(retrieved: Sequence[str], judgments: Dict[str, int], k: int = 10) -> float:
    relevant = _relevant_set(judgments)
    if not relevant:
        return 0.0
    hits = 0
    total = 0.0
    for i, cid in enumerate(retrieved[:k], start=1):
        if cid in relevant:
            hits += 1
            total += hits / i
    return total / min(len(relevant), k)


METRIC_FUNCTIONS: Dict[str, Callable] = {
    "recall": recall_at_k,
    "precision": precision_at_k,
    "hit_rate": hit_rate_at_k,
    "mrr": reciprocal_rank,
    "ndcg": ndcg_at_k,
    "map": average_precision,
}


def evaluate_run(
    run: Dict[str, Sequence[str]],
    qrels: Dict[str, Dict[str, int]],
    k: int = 10,
    metrics: Optional[Sequence[str]] = None,
) -> Dict[str, float]:
    """Average each metric over all queries.

    ``run`` maps query_id -> ranked list of chunk_ids.
    """
    metrics = list(metrics) if metrics else ["recall", "precision", "mrr", "ndcg"]
    totals = {m: 0.0 for m in metrics}
    n = 0
    for qid, judgments in qrels.items():
        retrieved = list(run.get(qid, []))
        for m in metrics:
            totals[m] += METRIC_FUNCTIONS[m](retrieved, judgments, k)
        n += 1
    if n == 0:
        return {f"{m}@{k}": 0.0 for m in metrics}
    return {f"{m}@{k}": round(totals[m] / n, 4) for m in metrics}


def per_query_table(
    run: Dict[str, Sequence[str]],
    qrels: Dict[str, Dict[str, int]],
    k: int = 10,
    metrics: Optional[Sequence[str]] = None,
) -> List[dict]:
    """Per-query breakdown. Averages hide the queries that are actually broken."""
    metrics = list(metrics) if metrics else ["recall", "mrr", "ndcg"]
    rows = []
    for qid, judgments in qrels.items():
        retrieved = list(run.get(qid, []))
        row = {"query_id": qid, "n_relevant": len(_relevant_set(judgments))}
        for m in metrics:
            row[f"{m}@{k}"] = round(METRIC_FUNCTIONS[m](retrieved, judgments, k), 4)
        rows.append(row)
    return rows


def compare_runs(
    runs: Dict[str, Dict[str, Sequence[str]]],
    qrels: Dict[str, Dict[str, int]],
    k: int = 10,
    metrics: Optional[Sequence[str]] = None,
) -> List[dict]:
    """Evaluate several named runs side by side."""
    rows = []
    for name, run in runs.items():
        scores = evaluate_run(run, qrels, k=k, metrics=metrics)
        rows.append({"run": name, **scores})
    return rows


def print_table(rows: Sequence[dict], title: str = "") -> None:
    """Dependency-free table printer so notebooks read the same everywhere."""
    if not rows:
        print("(no rows)")
        return
    headers = list(rows[0].keys())
    widths = {h: max(len(str(h)), max(len(str(r.get(h, ""))) for r in rows)) for h in headers}
    if title:
        print(title)
        print("=" * (sum(widths.values()) + 3 * len(headers)))
    print("  ".join(str(h).ljust(widths[h]) for h in headers))
    print("-" * (sum(widths.values()) + 2 * len(headers)))
    for row in rows:
        print("  ".join(str(row.get(h, "")).ljust(widths[h]) for h in headers))


# ----------------------------------------------------------------------
# Generation-side metrics that need no judge model
# ----------------------------------------------------------------------
def context_precision(answer: str, contexts: Sequence[str]) -> float:
    """Share of the answer's content words that appear somewhere in the context.

    A crude but useful groundedness signal: it cannot detect a well-disguised
    fabrication, but it reliably catches an answer written from parametric
    memory. Module 5 replaces this with a proper LLM judge.
    """
    import re

    def words(text: str) -> set:
        return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if len(w) > 3}

    answer_words = words(answer)
    if not answer_words:
        return 0.0
    context_words = set()
    for c in contexts:
        context_words |= words(c)
    return len(answer_words & context_words) / len(answer_words)


def citation_coverage(answer: str, valid_ids: Sequence[str]) -> dict:
    """Check that every [n] marker in an answer refers to a real source."""
    import re

    cited = re.findall(r"\[([^\]]{1,12})\]", answer)
    valid = set(str(v) for v in valid_ids)
    hallucinated = [c for c in cited if c not in valid]
    return {
        "n_citations": len(cited),
        "unique_cited": len(set(cited)),
        "invalid_citations": hallucinated,
        "all_valid": len(hallucinated) == 0,
        "has_citations": len(cited) > 0,
    }
