# bm25rankme

[![tests](https://github.com/ivjay/bm25rankme/actions/workflows/tests.yml/badge.svg)](https://github.com/ivjay/bm25rankme/actions/workflows/tests.yml)

A retrieval system built up in stages and measured at each one: a from-scratch BM25, dense
retrieval, a hybrid of the two, and a cross-encoder reranker. Every stage is evaluated on public
benchmarks with per-query statistics, ablations and a failure list, and there is a book search
demo over 16,564 plot summaries that explains each result it returns.

The project started in 2024 as a BM25 exercise over eleven book summaries. This version keeps
that BM25 as the baseline and asks the question the original could not answer: how much does
each newer technique actually add, and where?

## Results

Test splits of two [BEIR](https://github.com/beir-cellar/beir) datasets with human relevance
judgements. Everything runs on a laptop CPU (4 threads, no GPU).

| | SciFact (5,183 docs, 300 queries) | | | NFCorpus (3,633 docs, 323 queries) | | |
|---|---:|---:|---:|---:|---:|---:|
| **Pipeline** | **nDCG@10** | **Recall@100** | **ms/query** | **nDCG@10** | **Recall@100** | **ms/query** |
| bm25 | 0.6740 | 0.9276 | 3.0 | 0.3299 | 0.2481 | 0.6 |
| dense | 0.7127 | 0.9417 | 25.1 | 0.3438 | 0.3110 | 21.0 |
| hybrid | **0.7228** | **0.9683** | 33.9 | **0.3637** | **0.3134** | 21.3 |
| hybrid+rerank | 0.6943 | 0.9683 | 4,610.5 | 0.3576 | 0.3134 | 4,577.1 |

![Accuracy against latency](results/figures/tradeoff.png)

### What each stage changes

Averages hide most of what happens. For each added stage, this counts the queries it improved
and harmed, and gives a 95% paired-bootstrap interval for the change in mean nDCG@10.

![Queries improved and harmed by each stage](results/figures/per_query.png)

| Comparison | Dataset | Better / same / worse | Mean change | 95% interval |
|---|---|---:|---:|---|
| hybrid vs bm25 | SciFact | 80 / 196 / 24 | +0.049 | +0.027 to +0.071 |
| hybrid vs bm25 | NFCorpus | 118 / 147 / 58 | +0.034 | +0.021 to +0.048 |
| hybrid vs dense | SciFact | 58 / 196 / 46 | +0.010 | −0.013 to +0.033 |
| hybrid vs dense | NFCorpus | 117 / 124 / 82 | +0.020 | +0.007 to +0.034 |
| hybrid+rerank vs hybrid | SciFact | 48 / 179 / 73 | −0.029 | −0.057 to −0.001 |
| hybrid+rerank vs hybrid | NFCorpus | 100 / 136 / 87 | −0.006 | −0.020 to +0.007 |

### Findings

- **Hybrid beats BM25 on both datasets, and the interval excludes zero on both.** It is the
  only stage for which that holds. Against dense alone the gain is clear on NFCorpus and within
  noise on SciFact.
- **Dense retrieval earns its place on vocabulary mismatch.** On queries where under half the
  terms appear in a relevant document, dense scores 0.430 against BM25's 0.331 on SciFact (99
  queries). When every query term appears, BM25 wins, 0.973 against 0.934 (24 queries). Fusion
  takes most of the benefit of each.
- **The reranker makes results worse, and more reranking makes them worse still.** nDCG@10 on
  SciFact falls steadily from 0.723 with no reranking to 0.694 at depth 50. The model,
  `cross-encoder/ms-marco-MiniLM-L-6-v2`, was trained on web search queries; SciFact queries are
  scientific claims. Its result here is about what a BM25-plus-MiniLM pipeline is reported to
  score on SciFact, so the first stage has simply overtaken the reranker. It costs 135 to
  215 times the latency of the hybrid it is degrading.
- **Fusion is insensitive to its weight.** Any BM25 weight from 0.1 to 0.6 scores within 0.006
  of the best on SciFact. Equal weights, the default, need no tuning.
- **Tuning BM25's `k1` and `b` was noise.** Across 20 settings the tuning-split score moved by
  0.010 on SciFact and 0.005 on NFCorpus. The setting chosen on SciFact's training queries
  scored 0.674 on the test queries, below the 0.689 of the untuned defaults. The table above
  reports the tuned run as configured.
- **The from-scratch BM25 is correct.** With default parameters it scores 0.689 on SciFact, in
  line with published BM25 results for this dataset.
- **Some queries no method can answer.** 22 of 300 SciFact queries and 72 of 323 NFCorpus
  queries have no relevant document in any pipeline's top 10. Many of the NFCorpus ones are
  conversational titles such as "What about pepper plus turmeric in V8 juice?", which share
  no terms with the papers judged relevant.

![Scores by term overlap and query length](results/figures/breakdown.png)

![Fusion weight and rerank depth](results/figures/ablations.png)

The full tables, the BM25 parameter grid, the largest per-query gains and losses, and the list
of missed queries are in [results/ANALYSIS.md](results/ANALYSIS.md). The ablations sweep
settings on the test queries to describe behaviour; none of them feed back into the headline
table, which uses fixed defaults (RRF k=60, equal weights, rerank depth 50).

## How it works

```
query ──┬─► BM25 (inverted index, written from scratch) ──┐
        │                                                 ├─► Reciprocal Rank Fusion ─► cross-encoder rerank (top 50) ─► results
        └─► dense (bge-small-en-v1.5, NumPy dot product) ─┘                                                    │
                                                                                           optional: Claude writes a cited answer
```

| Module | What it does |
|---|---|
| [src/bookir/bm25.py](src/bookir/bm25.py) | Okapi BM25 over posting lists, with a per-term score explanation; no retrieval library |
| [src/bookir/dense.py](src/bookir/dense.py) | Embeds documents once, caches them, searches by exact dot product |
| [src/bookir/hybrid.py](src/bookir/hybrid.py) | Reciprocal Rank Fusion, `score = Σ weight / (60 + rank)` |
| [src/bookir/rerank.py](src/bookir/rerank.py) | Cross-encoder rescoring of the first stage's top 50, with an on-disk score cache |
| [src/bookir/metrics.py](src/bookir/metrics.py) | nDCG, recall, MRR, MAP, precision, written from scratch |
| [src/bookir/analysis.py](src/bookir/analysis.py) | Per-query win/loss counts and paired bootstrap intervals |
| [src/bookir/rag.py](src/bookir/rag.py) | Sends the top passages to Claude and returns an answer with citations |

There is no vector database. At this corpus size an exact search over a NumPy matrix takes
milliseconds, and an approximate index would add complexity without a measurable benefit.

The parts written from scratch are checked by tests: the metrics against the
[ranx](https://github.com/AmenRa/ranx) library on random runs, and BM25 against hand-computed
scores and a brute-force reference.

## The demo

A search page over the eleven original summaries plus 16,553 from the CMU Book Summary Corpus.

- **Switch the method for the same query.** "a man wakes up transformed into an insect"
  returns unrelated books under BM25, which matches the words; dense and hybrid put
  *The Metamorphosis* first.
- **Why this result.** Each result opens to show its rank in the BM25 list and in the dense
  list, its cosine similarity, and how much each query term contributed to its BM25 score.
- **Analytics page** at `/analytics`: the benchmark tables and charts, and a log of the
  searches made in the demo (per-method latency, most common queries, queries that returned
  nothing). The log is a local file and is not sent anywhere.
- **Optional generated answer** with citations, when Anthropic credentials are available.

## Setup

Python 3.10 or newer.

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows; on macOS/Linux: source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

### Reproduce the evaluation

```bash
python scripts/evaluate.py --dataset scifact --tune    # all four pipelines; writes results/ and caches runs
python scripts/ablate.py --dataset scifact             # sweeps and breakdowns, from the cached runs
python scripts/report.py                               # charts and results/ANALYSIS.md
```

The first run downloads the dataset and models and embeds the corpus. The rerank pipeline takes
about 25 minutes per dataset on a CPU; its scores are cached, so the ablations reuse them.
`python scripts/evaluate.py --dataset scifact --retime` measures latency again on a quiet
machine without recomputing anything else.

### Run the demo

```bash
python scripts/fetch_books.py     # optional: adds the CMU books and builds the dense index (about an hour on a CPU)
flask --app app/app.py run
```

Without `fetch_books.py` the demo searches the eleven original summaries. For generated answers:

```bash
pip install -e ".[rag]"
ant auth login                    # or set ANTHROPIC_API_KEY
```

## Then and now

The 2024 version reported Recall, Average Precision and NDCG of 1.0 on every query. Those
numbers were meaningless: with no human judgements available, the code took the system's own
top result as the "relevant" document and then scored the system against it. Any ranking
function, including a random one, gets a perfect score that way.

| 2024 | Now |
|---|---|
| Relevance labels derived from the system's own output | Human-judged BEIR test sets |
| 11 documents, 10 one-word queries | 5,183 and 3,633 documents, 300 and 323 queries |
| One number per metric | Per-query comparisons with confidence intervals, ablations, breakdowns |
| BM25 scored every document for every query term | Scores only the documents in each term's posting list |
| Documents with a score of zero were returned | Only documents that match are returned |
| BM25 only | BM25, dense, hybrid, reranking, optional generated answer |
| Paths hardcoded to one machine; no dependency list | Installable package, tests, CI |

The 2024 code is the first two commits in this repository's history.

## Data

- `data/books/`: the eleven original summaries.
- [CMU Book Summary Corpus](https://www.cs.cmu.edu/~dbamman/booksummaries.html) (Bamman and
  Smith, 2013), CC BY-SA, downloaded by `scripts/fetch_books.py` and not stored in this repository.
- SciFact and NFCorpus, loaded through [ir_datasets](https://ir-datasets.com/).

## Limits

- Two datasets, both scientific or medical, and one model per stage. The reranker finding is
  about this reranker on these domains; a larger general model such as `BAAI/bge-reranker-base`
  is the next thing to measure.
- The generated-answer path is implemented but has not been run end to end or evaluated for
  groundedness.
- The book demo has no relevance judgements of its own, so its quality is shown by example.
- Latency is from a single run on one laptop.
