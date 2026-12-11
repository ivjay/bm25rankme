"""Book search demo.

    flask --app app/app.py run

Search works offline. With Anthropic credentials and the ``rag`` extra installed,
ticking "answer" adds a cited answer generated from the top results.
"""

import json
import math
import os
import re
import threading
import time
import zlib
from pathlib import Path

from flask import Flask, render_template, request, send_from_directory
from markupsafe import Markup, escape

from bookir import rag, usage
from bookir.datasets import REPO_ROOT, load_demo_corpus
from bookir.pipeline import PIPELINES, PipelineFactory
from bookir.text import preprocess, stem, stopword_set

APP_DIR = Path(__file__).resolve().parent
COVERS_DIR = APP_DIR / "covers"
RESULTS_DIR = REPO_ROOT / "results"
SEARCH_LOG = APP_DIR / "instance" / "searches.jsonl"  # local only, not committed
EXPLAIN_DEPTH = 100
SNIPPET_CHARS = 280
WORD = re.compile(r"\w+")

app = Flask(__name__)
corpus = load_demo_corpus()
factory = PipelineFactory(corpus)
factory.get("bm25")  # build the lexical index at startup so the first search is not slow
# Load the embedding model in the background; a dense search before it finishes simply waits for it.
threading.Thread(target=factory.get, args=("dense",), daemon=True).start()

# Example queries that suit the corpus in use: several of the large-corpus ones name books
# the eleven original summaries do not include.
EXAMPLES = (
    ["a man wakes up transformed into an insect", "farm animals overthrow their human owner", "wizard school", "desert planet spice"]
    if len(corpus) > 100
    else ["a boy stranded at sea with a tiger", "wizard school", "desert planet spice", "marriage and a missing wife"]
)
texts = dict(zip(corpus.doc_ids, corpus.texts))
titles = dict(zip(corpus.doc_ids, corpus.titles))
# Covers exist only for the original books, whose id is the cover's file name.
covers = {p.stem: p.name for p in COVERS_DIR.iterdir() if p.stem in texts}


def split_title(doc_id: str) -> tuple[str, str]:
    """CMU titles are stored as 'Title (Author)'; the original books have no author on file."""
    title = titles[doc_id]
    if doc_id.startswith("cmu:") and title.endswith(")") and " (" in title:
        name, author = title[:-1].rsplit(" (", 1)
        return name, author
    return title, ""


def bar_widths(scores: list[float]) -> list[int]:
    """Bar length per result, 12 to 100, relative to the best and worst score shown."""
    if not scores:
        return []
    low, high = min(scores), max(scores)
    if high == low:
        return [100] * len(scores)
    return [round(12 + 88 * (s - low) / (high - low)) for s in scores]


def rank_label(rank: int | None) -> str:
    return f"#{rank}" if rank else f"outside top {EXPLAIN_DEPTH}"


def explanations(query: str, doc_ids: list[str]) -> dict[str, dict]:
    """Why each result is where it is: its rank in the lexical and dense lists that the
    hybrid fuses, its cosine similarity, and how much each query term adds to its BM25 score."""
    if not doc_ids:
        return {}
    bm25, dense = factory.get("bm25"), factory.get("dense")
    bm25_rank = {d: r for r, (d, _) in enumerate(bm25.search(query, EXPLAIN_DEPTH), start=1)}
    dense_rank = {d: r for r, (d, _) in enumerate(dense.search(query, EXPLAIN_DEPTH), start=1)}
    cosines = dense.similarities(query, doc_ids)
    out = {}
    for doc_id, cosine in zip(doc_ids, cosines):
        terms = bm25.explain(query, doc_id)
        largest = terms[0][1] if terms else 1.0
        out[doc_id] = {
            "bm25_rank": rank_label(bm25_rank.get(doc_id)),
            "dense_rank": rank_label(dense_rank.get(doc_id)),
            "cosine": f"{cosine:.3f}",
            "bm25_score": f"{sum(v for _, v in terms):.2f}",
            "terms": [{"term": t, "value": f"{v:.2f}", "bar": round(100 * v / largest)} for t, v in terms],
        }
    return out


def query_stems(query: str) -> set[str]:
    return set(preprocess(query))


def best_window(text: str, stems: set[str]) -> tuple[int, int]:
    """The SNIPPET_CHARS-wide span covering the most distinct query terms, earliest on ties."""
    hits = [
        (m.start(), stem(m.group().lower()))
        for m in WORD.finditer(text)
        if stem(m.group().lower()) in stems
    ]
    if not hits:
        return 0, min(len(text), SNIPPET_CHARS)
    best_start, best_count = hits[0][0], 0
    for i, (start, _) in enumerate(hits):
        count = len({s for pos, s in hits[i:] if pos < start + SNIPPET_CHARS})
        if count > best_count:
            best_start, best_count = start, count
    begin = max(0, best_start - 60)
    end = min(len(text), begin + SNIPPET_CHARS)
    # Snap both ends to whitespace so the snippet never starts or stops inside a word.
    if begin > 0:
        space = text.find(" ", begin, best_start)
        begin = space + 1 if space != -1 else best_start
    if end < len(text):
        space = text.rfind(" ", begin, end)
        if space > begin:
            end = space
    return begin, end


def snippet(text: str, query: str) -> Markup:
    stems = query_stems(query)
    begin, end = best_window(text, stems)
    window = text[begin:end]
    stops = stopword_set()
    out, cursor = [], 0
    for m in WORD.finditer(window):
        word = m.group().lower()
        if word in stops or stem(word) not in stems:
            continue
        out.append(escape(window[cursor : m.start()]))
        out.append(Markup("<mark>") + escape(m.group()) + Markup("</mark>"))
        cursor = m.end()
    out.append(escape(window[cursor:]))
    prefix = "…" if begin > 0 else ""
    suffix = "…" if end < len(text) else ""
    return Markup(prefix) + Markup("").join(out) + Markup(suffix)


@app.route("/")
def index():
    return render_template(
        "index.html", modes=PIPELINES, mode="hybrid", rag_available=rag.available(),
        corpus_size=len(corpus), examples=EXAMPLES,
    )


@app.route("/search")
def search():
    query = request.args.get("q", "").strip()
    mode = request.args.get("mode", "hybrid")
    if mode not in PIPELINES:
        mode = "hybrid"
    want_answer = request.args.get("answer") == "1"
    context = dict(
        query=query, modes=PIPELINES, mode=mode, rag_available=rag.available(),
        want_answer=want_answer, corpus_size=len(corpus), examples=EXAMPLES,
    )
    if not query:
        return render_template("index.html", **context)

    start = time.perf_counter()
    hits = factory.get(mode).search(query, 10)
    elapsed_ms = round((time.perf_counter() - start) * 1000)
    usage.record(
        SEARCH_LOG, query, mode, (time.perf_counter() - start) * 1000, len(hits),
        split_title(hits[0][0])[0] if hits else "",
    )
    widths = bar_widths([score for _, score in hits])
    why = explanations(query, [doc_id for doc_id, _ in hits])
    results = []
    for (doc_id, score), width in zip(hits, widths):
        title, author = split_title(doc_id)
        results.append(
            {
                "title": title,
                "author": author,
                "score": f"{score:.4f}",
                "bar": width,
                "snippet": snippet(texts[doc_id], query),
                "cover": covers.get(doc_id),
                "hue": zlib.crc32(doc_id.encode()) % 360,
                "why": why[doc_id],
            }
        )

    answer, answer_error = None, None
    if want_answer and hits and rag.available():
        try:
            answer = rag.answer(query, [(titles[doc_id], texts[doc_id]) for doc_id, _ in hits[:5]])
        except Exception as error:  # the search results are still worth showing
            app.logger.exception("RAG answer failed")
            answer_error = type(error).__name__
    return render_template(
        "results.html", results=results, answer=answer, answer_error=answer_error, elapsed_ms=elapsed_ms, **context
    )


def benchmark_tables() -> list[dict]:
    """The committed evaluation results, one table per dataset."""
    tables = []
    for path in sorted(RESULTS_DIR.glob("*.json")):
        if path.stem.endswith(("_per_query", "_ablations")):
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        best = max(row["nDCG@10"] for row in data["results"])
        slowest = max(row["ms_per_query"] for row in data["results"])
        for row in data["results"]:
            row["best"] = row["nDCG@10"] == best
            row["bar"] = round(100 * row["nDCG@10"] / best)
            # Latency spans three orders of magnitude, so its bar is on a log scale.
            row["latency_bar"] = round(100 * (1 + _log10(row["ms_per_query"])) / (1 + _log10(slowest)))
        tables.append(data)
    return tables


def _log10(value: float) -> float:
    return math.log10(max(value, 0.1))


@app.route("/analytics")
def analytics():
    summary = usage.summarise(usage.read(SEARCH_LOG))
    busiest = max((m["searches"] for m in summary["modes"]), default=1)
    for m in summary["modes"]:
        m["bar"] = round(100 * m["searches"] / busiest)
    most = summary["top_queries"][0][1] if summary["top_queries"] else 1
    figures = [
        (name, caption)
        for name, caption in (
            ("per_query.png", "Queries improved and harmed by each added stage"),
            ("tradeoff.png", "Accuracy against latency"),
            ("breakdown.png", "Scores by term overlap and query length"),
            ("ablations.png", "Fusion weight and rerank depth"),
            ("bm25_grid.png", "BM25 parameter grid"),
        )
        if (RESULTS_DIR / "figures" / name).exists()
    ]
    return render_template(
        "analytics.html", summary=summary, most=most, tables=benchmark_tables(), figures=figures,
        corpus_size=len(corpus),
    )


@app.route("/figures/<path:filename>")
def serve_figure(filename):
    return send_from_directory(RESULTS_DIR / "figures", filename)


@app.route("/covers/<path:filename>")
def serve_cover(filename):
    return send_from_directory(COVERS_DIR, filename)


if __name__ == "__main__":
    app.run(debug=os.environ.get("FLASK_DEBUG") == "1")
