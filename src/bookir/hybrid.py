"""Hybrid retrieval: fuse several ranked lists with Reciprocal Rank Fusion."""

from collections import defaultdict
from collections.abc import Sequence


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[str]],
    k: int = 60,
    weights: Sequence[float] | None = None,
) -> list[tuple[str, float]]:
    """score(d) = sum over lists of weight / (k + rank of d in that list), rank starting at 1.

    Only ranks are used, so lists whose scores live on different scales
    (BM25 scores and cosine similarities) can be combined without normalising.
    ``weights`` defaults to 1 for every list.
    """
    if weights is None:
        weights = [1.0] * len(rankings)
    if len(weights) != len(rankings):
        raise ValueError("one weight per ranking")
    scores: dict[str, float] = defaultdict(float)
    first_seen: dict[str, int] = {}
    for ranking, weight in zip(rankings, weights):
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] += weight / (k + rank)
            first_seen.setdefault(doc_id, len(first_seen))
    return sorted(scores.items(), key=lambda item: (-item[1], first_seen[item[0]]))


class HybridRetriever:
    def __init__(self, retrievers: Sequence, depth: int = 100, rrf_k: int = 60):
        self.retrievers = list(retrievers)
        self.depth = depth
        self.rrf_k = rrf_k

    def search(self, query: str, k: int = 10) -> list[tuple[str, float]]:
        depth = max(self.depth, k)
        rankings = [[doc_id for doc_id, _ in r.search(query, depth)] for r in self.retrievers]
        return reciprocal_rank_fusion(rankings, self.rrf_k)[:k]
