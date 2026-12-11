"""Named retrieval pipelines built over one corpus, sharing their expensive parts."""

import threading
from typing import Protocol

from .bm25 import BM25
from .datasets import REPO_ROOT, Corpus

PIPELINES = ("bm25", "dense", "hybrid", "hybrid+rerank")


class Retriever(Protocol):
    def search(self, query: str, k: int = 10) -> list[tuple[str, float]]: ...


class PipelineFactory:
    """Builds each pipeline on first request and reuses the index underneath it."""

    def __init__(
        self,
        corpus: Corpus,
        k1: float = 1.5,
        b: float = 0.75,
        show_progress: bool = False,
        name: str | None = None,
    ):
        # ``name`` identifies the corpus on disk; with it, cross-encoder scores are cached between runs.
        self.name = name
        self._scorer = None
        self.corpus = corpus
        self.k1 = k1
        self.b = b
        self.show_progress = show_progress
        self._texts = corpus.searchable_texts()
        self._built: dict[str, Retriever] = {}
        # Re-entrant because building "hybrid" calls get() for its parts.
        self._lock = threading.RLock()

    def get(self, name: str) -> Retriever:
        if name not in PIPELINES:
            raise ValueError(f"unknown pipeline {name!r}; choose from {PIPELINES}")
        # Fast path without the lock, so a slow build of one pipeline never blocks a ready one.
        built = self._built.get(name)
        if built is not None:
            return built
        with self._lock:
            if name not in self._built:
                self._built[name] = self._build(name)
            return self._built[name]

    def _build(self, name: str) -> Retriever:
        if name == "bm25":
            return BM25(self.k1, self.b).fit(self.corpus.doc_ids, self._texts)
        if name == "dense":
            from .dense import DenseRetriever

            return DenseRetriever().fit(self.corpus.doc_ids, self._texts, self.show_progress)
        if name == "hybrid":
            from .hybrid import HybridRetriever

            return HybridRetriever([self.get("bm25"), self.get("dense")])
        from .rerank import Reranker

        return Reranker(self.get("hybrid"), self.scorer())

    def scorer(self):
        """The cross-encoder scorer shared by the rerank pipeline and the depth ablation."""
        from .rerank import CrossEncoderScorer

        with self._lock:
            if self._scorer is None:
                cache = REPO_ROOT / ".cache" / "rerank" / f"{self.name}.json" if self.name else None
                self._scorer = CrossEncoderScorer(dict(zip(self.corpus.doc_ids, self._texts)), cache_path=cache)
            return self._scorer
