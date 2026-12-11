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


def evaluate(
    run: Mapping[str, Sequence[str]],
    qrels: Mapping[str, Qrels],
) -> dict[str, float]:
    """Mean metrics over every query that has at least one judgement.

    A judged query that is missing from ``run`` scores zero rather than being
    skipped, so a system cannot improve its numbers by returning nothing.
    """
    query_ids = [qid for qid, judged in qrels.items() if judged]
    if not query_ids:
        raise ValueError("no judged queries")

    totals = {"nDCG@10": 0.0, "Recall@100": 0.0, "MRR@10": 0.0, "MAP": 0.0, "P@10": 0.0}
    for qid in query_ids:
        ranked = run.get(qid, [])
        judged = qrels[qid]
        totals["nDCG@10"] += ndcg_at_k(ranked, judged, 10)
        totals["Recall@100"] += recall_at_k(ranked, judged, 100)
        totals["MRR@10"] += reciprocal_rank_at_k(ranked, judged, 10)
        totals["MAP"] += average_precision(ranked, judged)
        totals["P@10"] += precision_at_k(ranked, judged, 10)
    return {name: value / len(query_ids) for name, value in totals.items()}
