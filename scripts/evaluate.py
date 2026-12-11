"""Run retrieval pipelines over a BEIR dataset and report metrics and latency.

    python scripts/evaluate.py --dataset scifact
    python scripts/evaluate.py --dataset scifact --pipelines bm25 --tune
"""

import argparse
import itertools
import json
import time
from pathlib import Path

from bookir.bm25 import BM25
from bookir.datasets import BEIR, REPO_ROOT, load_beir
from bookir.metrics import METRIC_NAMES, evaluate, per_query
from bookir.pipeline import PIPELINES, PipelineFactory

RESULTS_DIR = REPO_ROOT / "results"
RUNS_DIR = REPO_ROOT / ".cache" / "runs"  # full rankings, reused by scripts/ablate.py
METRICS = ("nDCG@10", "Recall@100", "MRR@10", "MAP")


def run_queries(retriever, queries: dict[str, str], k: int = 100):
    run = {}
    start = time.perf_counter()
    for qid, text in queries.items():
        run[qid] = [doc_id for doc_id, _ in retriever.search(text, k)]
    return run, (time.perf_counter() - start) * 1000 / len(queries)


def tune_bm25(dataset: str) -> tuple[float, float, list[dict]]:
    """Grid search k1 and b on the tuning split, never on the test queries."""
    corpus = load_beir(dataset, split="tune")
    texts = corpus.searchable_texts()
    best = (-1.0, 1.5, 0.75)
    grid = []
    for k1, b in itertools.product((0.6, 0.9, 1.2, 1.5, 2.0), (0.4, 0.6, 0.75, 0.9)):
        run, _ = run_queries(BM25(k1, b).fit(corpus.doc_ids, texts), corpus.queries)
        score = evaluate(run, corpus.qrels)["nDCG@10"]
        print(f"  k1={k1:<4} b={b:<5} nDCG@10={score:.4f}")
        grid.append({"k1": k1, "b": b, "nDCG@10": score})
        best = max(best, (score, k1, b))
    print(f"best on tuning split: k1={best[1]} b={best[2]} (nDCG@10={best[0]:.4f})")
    return best[1], best[2], grid


def markdown_table(rows: list[dict]) -> str:
    lines = [
        "| Pipeline | " + " | ".join(METRICS) + " | ms/query |",
        "|---|" + "---:|" * (len(METRICS) + 1),
    ]
    for row in rows:
        cells = " | ".join(f"{row[m]:.4f}" for m in METRICS)
        lines.append(f"| {row['pipeline']} | {cells} | {row['ms_per_query']:.1f} |")
    return "\n".join(lines)


def retime(dataset: str) -> None:
    """Measure latency again for an existing result file and update it in place.

    For when the first measurement shared the machine with other work. The rerank
    pipeline is skipped: its scores are cached after the first run, so timing it
    again would measure the cache, not the model.
    """
    out = RESULTS_DIR / f"{dataset}.json"
    payload = json.loads(out.read_text(encoding="utf-8"))
    corpus = load_beir(dataset)
    factory = PipelineFactory(corpus, k1=payload["bm25"]["k1"], b=payload["bm25"]["b"], name=dataset)
    for row in payload["results"]:
        if "rerank" in row["pipeline"]:
            continue
        retriever = factory.get(row["pipeline"])
        retriever.search("warm up", 10)
        _, ms = run_queries(retriever, corpus.queries)
        print(f"{row['pipeline']}: {row['ms_per_query']:.1f} -> {ms:.1f} ms/query")
        row["ms_per_query"] = ms
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", choices=sorted(BEIR), default="scifact")
    parser.add_argument("--pipelines", nargs="+", choices=PIPELINES, default=list(PIPELINES))
    parser.add_argument("--tune", action="store_true", help="grid search BM25 k1/b on the tuning split first")
    parser.add_argument("--k1", type=float, default=1.5)
    parser.add_argument("--b", type=float, default=0.75)
    parser.add_argument("--retime", action="store_true", help="only re-measure latency for an existing result file")
    args = parser.parse_args()

    if args.retime:
        retime(args.dataset)
        return

    k1, b, grid = tune_bm25(args.dataset) if args.tune else (args.k1, args.b, [])

    corpus = load_beir(args.dataset)
    print(f"{args.dataset}: {len(corpus)} documents, {len(corpus.queries)} test queries")
    factory = PipelineFactory(corpus, k1=k1, b=b, show_progress=True, name=args.dataset)

    rows = []
    query_scores = {}
    runs = {}
    for name in args.pipelines:
        retriever = factory.get(name)
        retriever.search("warm up", 10)
        run, ms = run_queries(retriever, corpus.queries)
        runs[name] = run
        query_scores[name] = per_query(run, corpus.qrels)
        scores = {m: sum(q[m] for q in query_scores[name].values()) / len(query_scores[name]) for m in METRIC_NAMES}
        rows.append({"pipeline": name, **scores, "ms_per_query": ms})
        print(f"{name}: nDCG@10={scores['nDCG@10']:.4f} ({ms:.1f} ms/query)")

    RESULTS_DIR.mkdir(exist_ok=True)
    out = RESULTS_DIR / f"{args.dataset}.json"
    payload = {
        "dataset": args.dataset,
        "documents": len(corpus),
        "queries": len(corpus.queries),
        "bm25": {"k1": k1, "b": b, "tuned": args.tune, "grid": grid},
        "results": rows,
    }
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    factory.scorer().save()
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    (RUNS_DIR / f"{args.dataset}.json").write_text(json.dumps(runs), encoding="utf-8")
    detail = RESULTS_DIR / f"{args.dataset}_per_query.json"
    detail.write_text(
        json.dumps({"dataset": args.dataset, "queries": corpus.queries, "scores": query_scores}, indent=1) + "\n",
        encoding="utf-8",
    )
    print(f"\n{markdown_table(rows)}\n\nwrote {out.relative_to(REPO_ROOT)} and {detail.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
