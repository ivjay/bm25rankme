"""Dense retrieval: embed documents once, then search with a brute-force dot product.

At a few thousand documents an exact NumPy search takes about a millisecond,
so there is no approximate index or vector database here.
"""

import hashlib
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from .datasets import REPO_ROOT

DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"
# bge v1.5 models are trained with this prefix on the query side only.
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
CACHE_DIR = REPO_ROOT / ".cache" / "embeddings"


class DenseRetriever:
    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        query_prefix: str | None = None,
        cache_dir: Path | None = CACHE_DIR,
        batch_size: int = 32,
    ):
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self.model = SentenceTransformer(model_name)
        if query_prefix is None:
            query_prefix = BGE_QUERY_PREFIX if "bge" in model_name.lower() else ""
        self.query_prefix = query_prefix
        self.cache_dir = cache_dir
        self.batch_size = batch_size
        self.doc_ids: list[str] = []
        self.embeddings = np.zeros((0, 0), dtype=np.float32)

    def _cache_path(self, doc_ids: Sequence[str], texts: Sequence[str]) -> Path | None:
        if self.cache_dir is None:
            return None
        digest = hashlib.sha256(self.model_name.encode())
        for doc_id, text in zip(doc_ids, texts):
            digest.update(b"\x00" + doc_id.encode() + b"\x00" + text.encode())
        return self.cache_dir / f"{digest.hexdigest()[:24]}.npy"

    def fit(self, doc_ids: Sequence[str], texts: Sequence[str], show_progress: bool = False) -> "DenseRetriever":
        if len(doc_ids) != len(texts):
            raise ValueError("doc_ids and texts must have the same length")
        self.doc_ids = list(doc_ids)
        path = self._cache_path(doc_ids, texts)
        if path is not None and path.exists():
            self.embeddings = np.load(path)
            return self

        self.embeddings = self.model.encode(
            list(texts),
            batch_size=self.batch_size,
            normalize_embeddings=True,
            show_progress_bar=show_progress,
            convert_to_numpy=True,
        ).astype(np.float32)
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            np.save(path, self.embeddings)
        return self

    def search(self, query: str, k: int = 10) -> list[tuple[str, float]]:
        if not self.doc_ids:
            return []
        vector = self.model.encode(
            self.query_prefix + query, normalize_embeddings=True, convert_to_numpy=True
        ).astype(np.float32)
        scores = self.embeddings @ vector
        k = min(k, len(self.doc_ids))
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top], kind="stable")]
        return [(self.doc_ids[i], float(scores[i])) for i in top]
