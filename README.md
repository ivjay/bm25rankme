# IR-System-Evaluation

A retrieval system built up in stages, with each stage measured on public benchmarks:
a from-scratch BM25, dense retrieval with an embedding model, a hybrid of the two, and a
cross-encoder reranker. It comes with a book search demo over about 16,500 plot summaries.

The project started in 2024 as a BM25 exercise over eleven book summaries. This version keeps
that BM25 as the baseline and asks a question the original could not answer: how much does
each newer technique actually add?

## Results

Test splits of two [BEIR](https://github.com/beir-cellar/beir) datasets, both with
human relevance judgements. Everything runs on a laptop CPU (4 threads, no GPU).

**SciFact** (5,183 documents, 300 queries)

| Pipeline | nDCG@10 | Recall@100 | MRR@10 | MAP@100 | ms/query |
|---|---:|---:|---:|---:|---:|
| bm25 | 0.6740 | 0.9276 | 0.6371 | 0.6333 | 2.6 |
| dense | 0.7127 | 0.9417 | 0.6822 | 0.6736 | 31.8 |
| hybrid | **0.7228** | **0.9683** | **0.6837** | **0.6781** | 37.4 |
| hybrid+rerank | 0.6943 | 0.9683 | 0.6631 | 0.6554 | 6067.9 |

**NFCorpus** (3,633 documents, 323 queries)

| Pipeline | nDCG@10 | Recall@100 | MRR@10 | MAP@100 | ms/query |
|---|---:|---:|---:|---:|---:|
| bm25 | 0.3299 | 0.2481 | 0.5319 | 0.1460 | 1.0 |
| dense | 0.3438 | 0.3110 | 0.5300 | 0.1559 | 52.8 |
| hybrid | **0.3637** | **0.3134** | 0.5736 | **0.1759** | 43.3 |
| hybrid+rerank | 0.3576 | 0.3134 | **0.5851** | 0.1736 | 4273.5 |

Raw numbers are in [results/](results/). Reproduce with `python scripts/evaluate.py --dataset scifact --tune`.

### What the numbers say

- **Hybrid is the best pipeline on both datasets.** Fusing BM25 and dense rankings beats
  either one alone, and it costs only a few milliseconds more than dense by itself.
- **The from-scratch BM25 is correct.** With default parameters (`k1=1.5`, `b=0.75`) it
  scores nDCG@10 0.689 on SciFact, in line with published BM25 results for this dataset.
- **Tuning `k1` and `b` did not help on SciFact.** The grid search picked `k1=1.2`, `b=0.4`
  on the training queries, and that setting scored 0.674 on the test queries, below the
  0.689 of the defaults. Across the whole grid the training score moved by less than 0.011,
  so the "best" setting was noise. The table reports the tuned run as it was configured.
- **The reranker made things worse on SciFact and cost 100 to 160 times the latency.**
  `cross-encoder/ms-marco-MiniLM-L-6-v2` was trained on web search queries. SciFact queries
  are scientific claims, and the model reordered a good hybrid ranking into a worse one.
  On NFCorpus it improved the first relevant hit (MRR@10) and slightly lowered nDCG@10.
  A reranker is not a free upgrade; it has to suit the domain. A larger, more general
  model such as `BAAI/bge-reranker-base` is the obvious next thing to measure.

## How it works

```
query ──┬─► BM25 (inverted index, written from scratch) ──┐
        │                                                 ├─► Reciprocal Rank Fusion ─► cross-encoder rerank (top 50) ─► results
        └─► dense (bge-small-en-v1.5, NumPy dot product) ─┘                                                    │
                                                                                           optional: Claude writes a cited answer
```

| Module | What it does |
|---|---|
| [src/bookir/bm25.py](src/bookir/bm25.py) | Okapi BM25 over posting lists; no retrieval library |
| [src/bookir/dense.py](src/bookir/dense.py) | Embeds documents once, caches them, searches by exact dot product |
| [src/bookir/hybrid.py](src/bookir/hybrid.py) | Reciprocal Rank Fusion, `score = Σ 1 / (60 + rank)` |
| [src/bookir/rerank.py](src/bookir/rerank.py) | Cross-encoder rescoring of the first stage's top 50 |
| [src/bookir/metrics.py](src/bookir/metrics.py) | nDCG, recall, MRR, MAP, precision, written from scratch |
| [src/bookir/rag.py](src/bookir/rag.py) | Sends the top passages to Claude and returns an answer with citations |

There is no vector database. At this corpus size an exact search over a NumPy matrix takes
milliseconds, and an approximate index would add complexity without a measurable benefit.

The metrics and BM25 are checked by tests: the metrics against the
[ranx](https://github.com/AmenRa/ranx) library on random runs, and BM25 against hand-computed
scores and a brute-force reference.

## Setup

Python 3.10 or newer.

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows; on macOS/Linux: source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

### Evaluate

```bash
python scripts/evaluate.py --dataset scifact            # all four pipelines
python scripts/evaluate.py --dataset nfcorpus --tune    # grid search k1/b first
python scripts/evaluate.py --dataset scifact --pipelines bm25 hybrid
```

The first run downloads the dataset and models and embeds the corpus; later runs use the cache.
The rerank pipeline takes 20 to 30 minutes per dataset on a CPU.

### Run the demo

```bash
python scripts/fetch_books.py     # optional: adds 16,553 books and builds the dense index
flask --app app/app.py run
```

Without `fetch_books.py` the demo searches the eleven original summaries. The results page has
a selector for the retrieval method, so the same query can be compared across them. With the
large corpus, try "a man wakes up transformed into an insect": BM25 returns unrelated books
that share the words, while dense and hybrid put *The Metamorphosis* first.

To get a written answer with citations above the results, install the extra and provide
Anthropic credentials:

```bash
pip install -e ".[rag]"
ant auth login                    # or set ANTHROPIC_API_KEY
```

## Then and now

The 2024 version reported Recall, Average Precision and NDCG of 1.0 on every query. Those
numbers were meaningless: with no human judgements available, the code took the system's own
top result as the "relevant" document and then scored the system against it. Any ranking
function, including a random one, gets a perfect score that way.

What changed:

| 2024 | Now |
|---|---|
| Relevance labels derived from the system's own output | Human-judged BEIR test sets |
| 11 documents, 10 one-word queries | 5,183 and 3,633 documents, 300 and 323 queries |
| BM25 scored every document for every query term | Scores only the documents in each term's posting list |
| Documents with a score of zero were returned | Only documents that match are returned |
| BM25 only | BM25, dense, hybrid, reranking, optional generated answer |
| Paths hardcoded to one machine; no dependency list | Installable package with tests |

## Data

- `data/books/`: the eleven original summaries.
- [CMU Book Summary Corpus](https://www.cs.cmu.edu/~dbamman/booksummaries.html) (Bamman and
  Smith, 2013), CC BY-SA, downloaded by `scripts/fetch_books.py` and not stored in this repository.
- SciFact and NFCorpus, loaded through [ir_datasets](https://ir-datasets.com/).

## Not done yet

- The book demo has no relevance judgements of its own, so its quality is shown by example
  rather than measured.
- Other rerankers, and query-side techniques such as HyDE, have not been measured.
