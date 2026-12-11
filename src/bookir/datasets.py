"""Corpus loaders: BEIR benchmarks through ir_datasets, and the local book summaries."""

from dataclasses import dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
BOOKS_DIR = REPO_ROOT / "data" / "books"
CMU_BOOKS_FILE = REPO_ROOT / "data" / "cmu_books" / "booksummaries.txt"

# name -> (ir_datasets id of the test split, id of a split to tune on)
BEIR = {
    "scifact": ("beir/scifact/test", "beir/scifact/train"),
    "nfcorpus": ("beir/nfcorpus/test", "beir/nfcorpus/dev"),
}


@dataclass
class Corpus:
    doc_ids: list[str]
    texts: list[str]
    titles: list[str]
    queries: dict[str, str] = field(default_factory=dict)
    qrels: dict[str, dict[str, int]] = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.doc_ids)

    def searchable_texts(self) -> list[str]:
        """Title and body joined, which is how BEIR baselines index documents."""
        return [f"{title}\n{text}" if title else text for title, text in zip(self.titles, self.texts)]


def load_beir(name: str, split: str = "test") -> Corpus:
    import ir_datasets

    if name not in BEIR:
        raise ValueError(f"unknown dataset {name!r}; choose from {sorted(BEIR)}")
    test_id, tune_id = BEIR[name]
    dataset = ir_datasets.load(test_id if split == "test" else tune_id)

    doc_ids, texts, titles = [], [], []
    for doc in dataset.docs_iter():
        doc_ids.append(doc.doc_id)
        texts.append(doc.text)
        titles.append(getattr(doc, "title", "") or "")

    qrels: dict[str, dict[str, int]] = {}
    for qrel in dataset.qrels_iter():
        qrels.setdefault(qrel.query_id, {})[qrel.doc_id] = qrel.relevance
    queries = {q.query_id: q.text for q in dataset.queries_iter() if q.query_id in qrels}
    return Corpus(doc_ids, texts, titles, queries, qrels)


def load_books(directory: Path = BOOKS_DIR) -> Corpus:
    """The hand-collected summaries; the file name without extension is both id and title."""
    paths = sorted(directory.glob("*.txt"))
    if not paths:
        raise FileNotFoundError(f"no .txt files in {directory}")
    doc_ids = [p.stem for p in paths]
    texts = [p.read_text(encoding="utf-8") for p in paths]
    return Corpus(doc_ids, texts, list(doc_ids))


def _title_key(title: str) -> str:
    """Lowercased letters and digits only, so punctuation and spacing differences do not matter."""
    return "".join(ch for ch in title.lower() if ch.isalnum())


def load_cmu_books(path: Path = CMU_BOOKS_FILE, skip_titles: frozenset[str] = frozenset()) -> Corpus:
    """CMU Book Summary Corpus: tab-separated wikipedia id, freebase id, title, author, date, genres, summary."""
    doc_ids, texts, titles = [], [], []
    with path.open(encoding="utf-8") as lines:
        for line in lines:
            fields = line.rstrip("\n").split("\t")
            if len(fields) != 7:
                continue
            wiki_id, _, title, author, _, _, summary = fields
            summary = summary.strip()
            if not title or not summary or _title_key(title) in skip_titles:
                continue
            doc_ids.append(f"cmu:{wiki_id}")
            texts.append(summary)
            titles.append(f"{title} ({author})" if author else title)
    return Corpus(doc_ids, texts, titles)


def load_demo_corpus() -> Corpus:
    """The eleven original books, plus the CMU corpus when it has been fetched.

    A CMU entry for a book already among the eleven is dropped so it is not listed twice.
    """
    books = load_books()
    if not CMU_BOOKS_FILE.exists():
        return books
    # File names use "_" where the title has ":", so match on the full title and on the part before it.
    known = frozenset(_title_key(part) for t in books.titles for part in (t, t.split("_")[0]))
    cmu = load_cmu_books(skip_titles=known)
    return Corpus(books.doc_ids + cmu.doc_ids, books.texts + cmu.texts, books.titles + cmu.titles)
