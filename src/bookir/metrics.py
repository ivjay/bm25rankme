"""Ranking metrics written from scratch.

Every function takes the ranked document ids for one query and that query's
relevance judgements as ``{doc_id: grade}``. A grade above zero means relevant;
only nDCG uses the size of the grade.
"""

import math
from collections.abc import Mapping, Sequence

Qrels = Mapping[str, int]


def _relevant(qrels: Qrels) -> set[str]:
    return {doc_id for doc_id, grade in qrels.items() if grade > 0}


def precision_at_k(ranked: Sequence[str], qrels: Qrels, k: int) -> float:
    relevant = _relevant(qrels)
    return sum(doc_id in relevant for doc_id in ranked[:k]) / k


def recall_at_k(ranked: Sequence[str], qrels: Qrels, k: int) -> float:
    relevant = _relevant(qrels)
    if not relevant:
        return 0.0
    return sum(doc_id in relevant for doc_id in ranked[:k]) / len(relevant)


def average_precision(ranked: Sequence[str], qrels: Qrels) -> float:
    relevant = _relevant(qrels)
    if not relevant:
        return 0.0
    hits = 0
    total = 0.0
    for rank, doc_id in enumerate(ranked, start=1):
        if doc_id in relevant:
            hits += 1
            total += hits / rank
    return total / len(relevant)


def reciprocal_rank_at_k(ranked: Sequence[str], qrels: Qrels, k: int) -> float:
    relevant = _relevant(qrels)
    for rank, doc_id in enumerate(ranked[:k], start=1):
        if doc_id in relevant:
            return 1 / rank
    return 0.0


def ndcg_at_k(ranked: Sequence[str], qrels: Qrels, k: int) -> float:
    """nDCG with linear gain (gain = grade), the trec_eval definition."""
    dcg = sum(
        qrels.get(doc_id, 0) / math.log2(rank + 1)
        for rank, doc_id in enumerate(ranked[:k], start=1)
        if qrels.get(doc_id, 0) > 0
    )
    ideal = sorted((g for g in qrels.values() if g > 0), reverse=True)[:k]
    idcg = sum(grade / math.log2(rank + 1) for rank, grade in enumerate(ideal, start=1))
    return dcg / idcg if idcg > 0 else 0.0


METRIC_NAMES = ("nDCG@10", "Recall@100", "MRR@10", "MAP", "P@10")


def per_query(
    run: Mapping[str, Sequence[str]],
    qrels: Mapping[str, Qrels],
) -> dict[str, dict[str, float]]:
    """Every metric for every query that has at least one judgement.

    A judged query that is missing from ``run`` scores zero rather than being
    skipped, so a system cannot improve its numbers by returning nothing.
    """
    scores = {}
    for qid, judged in qrels.items():
        if not judged:
            continue
        ranked = run.get(qid, [])
        scores[qid] = {
            "nDCG@10": ndcg_at_k(ranked, judged, 10),
            "Recall@100": recall_at_k(ranked, judged, 100),
            "MRR@10": reciprocal_rank_at_k(ranked, judged, 10),
            "MAP": average_precision(ranked, judged),
            "P@10": precision_at_k(ranked, judged, 10),
        }
    return scores


def evaluate(
    run: Mapping[str, Sequence[str]],
    qrels: Mapping[str, Qrels],
) -> dict[str, float]:
    """Mean of ``per_query`` over the judged queries."""
    scores = per_query(run, qrels)
    if not scores:
        raise ValueError("no judged queries")
    return {name: sum(q[name] for q in scores.values()) / len(scores) for name in METRIC_NAMES}
