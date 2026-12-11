"""Second-stage reranking: a cross-encoder rescoring the first stage's candidates."""

import hashlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path

DEFAULT_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


class CrossEncoderScorer:
    """Scores (query, document) pairs, remembering every score it has computed.

    A cross-encoder pass is the slowest step in the project by two orders of
    magnitude, and its score for a pair never changes, so scores are kept in
    memory and, when ``cache_path`` is given, on disk. That lets the depth
    ablation reuse the evaluation's scores instead of running the model again.
    """

    def __init__(
        self,
        texts_by_id: Mapping[str, str],
        model_name: str = DEFAULT_MODEL,
        max_length: int = 512,
        batch_size: int = 32,
        cache_path: Path | None = None,
    ):
        self.texts_by_id = texts_by_id
        self.model_name = model_name
        self.max_length = max_length
        self.batch_size = batch_size
        self.cache_path = cache_path
        self._model = None
        self._scores: dict[str, float] = {}
        self._dirty = False
        if cache_path is not None and cache_path.exists():
            self._scores = json.loads(cache_path.read_text(encoding="utf-8"))

    def _key(self, query: str, doc_id: str) -> str:
        # The document text is part of the key, so an edited document is rescored.
        digest = hashlib.sha256(f"{query}\x00{self.texts_by_id[doc_id]}".encode()).hexdigest()[:20]
        return f"{doc_id}:{digest}"

    def score(self, query: str, doc_ids: Sequence[str]) -> list[float]:
        keys = [self._key(query, doc_id) for doc_id in doc_ids]
        missing = [(key, doc_id) for key, doc_id in zip(keys, doc_ids) if key not in self._scores]
        if missing:
            if self._model is None:
                from sentence_transformers import CrossEncoder

                self._model = CrossEncoder(self.model_name, max_length=self.max_length)
            scores = self._model.predict(
                [(query, self.texts_by_id[doc_id]) for _, doc_id in missing],
                batch_size=self.batch_size,
                show_progress_bar=False,
            )
            for (key, _), value in zip(missing, scores):
                self._scores[key] = float(value)
            self._dirty = True
        return [self._scores[key] for key in keys]

    def save(self) -> None:
        if self.cache_path is not None and self._dirty:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            self.cache_path.write_text(json.dumps(self._scores), encoding="utf-8")
            self._dirty = False


def rerank(scorer: CrossEncoderScorer, query: str, candidates: Sequence[str], depth: int) -> list[tuple[str, float]]:
    """Rescore the first ``depth`` candidates; the rest keep their order, below everything rescored."""
    head, tail = list(candidates[:depth]), list(candidates[depth:])
    if not head:
        return []
    scores = scorer.score(query, head)
    order = sorted(range(len(head)), key=lambda i: (-scores[i], i))
    reranked = [(head[i], scores[i]) for i in order]
    floor = min(scores)
    return reranked + [(doc_id, floor - 1 - offset) for offset, doc_id in enumerate(tail)]


class Reranker:
    """Wraps any retriever. The cross-encoder reads query and document together,
    which is more accurate than comparing two independent vectors but costs one
    model forward pass per candidate, so it only sees the top ``depth`` results.
    """

    def __init__(self, first_stage, scorer: CrossEncoderScorer, depth: int = 50):
        self.first_stage = first_stage
        self.scorer = scorer
        self.depth = depth

    def search(self, query: str, k: int = 10) -> list[tuple[str, float]]:
        candidates = [doc_id for doc_id, _ in self.first_stage.search(query, max(self.depth, k))]
        return rerank(self.scorer, query, candidates, self.depth)[:k]
