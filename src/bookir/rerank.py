"""Second-stage reranking: a cross-encoder rescoring the first stage's candidates."""

from collections.abc import Mapping

DEFAULT_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


class Reranker:
    """Wraps any retriever. The cross-encoder reads query and document together,
    which is more accurate than comparing two independent vectors but costs one
    model forward pass per candidate, so it only sees the top ``depth`` results.
    """

    def __init__(
        self,
        first_stage,
        texts_by_id: Mapping[str, str],
        model_name: str = DEFAULT_MODEL,
        depth: int = 50,
        max_length: int = 512,
        batch_size: int = 32,
    ):
        from sentence_transformers import CrossEncoder

        self.first_stage = first_stage
        self.texts_by_id = texts_by_id
        self.model = CrossEncoder(model_name, max_length=max_length)
        self.depth = depth
        self.batch_size = batch_size

    def search(self, query: str, k: int = 10) -> list[tuple[str, float]]:
        candidates = [doc_id for doc_id, _ in self.first_stage.search(query, max(self.depth, k))]
        if not candidates:
            return []
        head, tail = candidates[: self.depth], candidates[self.depth :]
        scores = self.model.predict(
            [(query, self.texts_by_id[doc_id]) for doc_id in head],
            batch_size=self.batch_size,
            show_progress_bar=False,
        )
        order = sorted(range(len(head)), key=lambda i: (-float(scores[i]), i))
        reranked = [(head[i], float(scores[i])) for i in order]
        # Candidates below the rerank depth keep their first-stage order, after everything reranked.
        floor = min((s for _, s in reranked), default=0.0)
        reranked += [(doc_id, floor - 1 - offset) for offset, doc_id in enumerate(tail)]
        return reranked[:k]
