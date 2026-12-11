"""Okapi BM25 written from scratch on top of an inverted index."""

import bisect
import heapq
import math
from collections import Counter, defaultdict
from collections.abc import Callable, Sequence

from .text import preprocess


class BM25:
    """BM25 with the Lucene-style idf, ln(1 + (N - df + 0.5) / (df + 0.5)), which is never negative.

    ``search`` walks only the posting lists of the query terms, so documents
    that share no term with the query are never touched and never returned.
    """

    def __init__(
        self,
        k1: float = 1.5,
        b: float = 0.75,
        analyzer: Callable[[str], list[str]] = preprocess,
    ):
        self.k1 = k1
        self.b = b
        self.analyzer = analyzer
        self.doc_ids: list[str] = []
        self._index_of: dict[str, int] = {}
        self.doc_lengths: list[int] = []
        self.avg_doc_length = 0.0
        # term -> list of (document index, term frequency)
        self.postings: dict[str, list[tuple[int, int]]] = {}
        self.idf: dict[str, float] = {}

    def fit(self, doc_ids: Sequence[str], texts: Sequence[str]) -> "BM25":
        if len(doc_ids) != len(texts):
            raise ValueError("doc_ids and texts must have the same length")
        if not doc_ids:
            raise ValueError("cannot index an empty corpus")

        postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        self.doc_ids = list(doc_ids)
        self._index_of = {doc_id: index for index, doc_id in enumerate(self.doc_ids)}
        self.doc_lengths = []
        for index, text in enumerate(texts):
            terms = self.analyzer(text)
            self.doc_lengths.append(len(terms))
            for term, freq in Counter(terms).items():
                postings[term].append((index, freq))

        n = len(self.doc_ids)
        self.avg_doc_length = sum(self.doc_lengths) / n
        self.postings = dict(postings)
        self.idf = {
            term: math.log(1 + (n - len(plist) + 0.5) / (len(plist) + 0.5))
            for term, plist in self.postings.items()
        }
        return self

    def search(self, query: str, k: int = 10) -> list[tuple[str, float]]:
        k1, b = self.k1, self.b
        # A zero average length means every document is empty; nothing can match.
        avgdl = self.avg_doc_length or 1.0
        scores: dict[int, float] = defaultdict(float)
        # Repeated query terms count once per occurrence, as in the original implementation.
        for term in self.analyzer(query):
            plist = self.postings.get(term)
            if plist is None:
                continue
            idf = self.idf[term]
            for index, tf in plist:
                norm = k1 * (1 - b + b * self.doc_lengths[index] / avgdl)
                scores[index] += idf * tf * (k1 + 1) / (tf + norm)

        # Ties break on document order so results are deterministic.
        top = heapq.nsmallest(k, scores.items(), key=lambda item: (-item[1], item[0]))
        return [(self.doc_ids[index], score) for index, score in top]

    def explain(self, query: str, doc_id: str) -> list[tuple[str, float]]:
        """Each query term's share of this document's score, largest first; the shares sum to the score."""
        index = self._index_of.get(doc_id)
        if index is None:
            raise KeyError(doc_id)
        avgdl = self.avg_doc_length or 1.0
        norm = self.k1 * (1 - self.b + self.b * self.doc_lengths[index] / avgdl)
        parts: dict[str, float] = defaultdict(float)
        for term in self.analyzer(query):
            tf = self._term_frequency(term, index)
            if tf:
                parts[term] += self.idf[term] * tf * (self.k1 + 1) / (tf + norm)
        return sorted(parts.items(), key=lambda item: -item[1])

    def _term_frequency(self, term: str, index: int) -> int:
        # Posting lists are in ascending document order, so this is a binary search.
        plist = self.postings.get(term, [])
        position = bisect.bisect_left(plist, (index, 0))
        if position < len(plist) and plist[position][0] == index:
            return plist[position][1]
        return 0
