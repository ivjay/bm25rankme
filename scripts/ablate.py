"""Ablations and breakdowns computed from an evaluation run, without re-running retrieval.

    python scripts/evaluate.py --dataset scifact --tune    # first: writes the runs this reads
    python scripts/ablate.py --dataset scifact

Writes results/<dataset>_ablations.json. These sweeps are run on the test queries to
describe how the system behaves; none of their settings are fed back into the
reported results, which use fixed defaults (RRF k=60, equal weights, rerank depth 50).
"""

import argparse
import json

from bookir.datasets import BEIR, REPO_ROOT, load_beir
from bookir.hybrid import reciprocal_rank_fusion
from bookir.metrics import ndcg_at_k
from bookir.pipeline import PipelineFactory
from bookir.rerank import rerank
from bookir.text import preprocess

RESULTS_DIR = REPO_ROOT / "results"
RUNS_DIR = REPO_ROOT / ".cache" / "runs"

RRF_KS = (1, 10, 30, 60, 100, 300)
BM25_WEIGHTS = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
RERANK_DEPTHS = (0, 5, 10, 20, 30, 50)
# (label, lowest value included, first value excluded)
LENGTH_BUCKETS = (("short (up to 5 terms)", 0, 6), ("medium (6-10)", 6, 11), ("long (11+)", 11, float("inf")))
OVERLAP_BUCKETS = (("under half", 0.0, 0.5), ("half to most", 0.5, 1.0), ("every term", 1.0, 1.01))


def mean_ndcg(run: dict[str, list[str]], qrels: dict) -> float:
    return sum(ndcg_at_k(run.get(qid, []), judged, 10) for qid, judged in qrels.items()) / len(qrels)


def fused(bm25: dict, dense: dict, k: int = 60, weights=None) -> dict[str, list[str]]:
    return {
        qid: [doc_id for doc_id, _ in reciprocal_rank_fusion([bm25[qid], dense[qid]], k, weights)[:100]]
        for qid in bm25
    }


def term_overlap(query_terms: set[str], judged: dict, doc_terms: dict[str, set[str]]) -> float:
    """Share of the query's terms found in at least one relevant document."""
    relevant = set().union(*(doc_terms[d] for d, grade in judged.items() if grade > 0 and d in doc_terms))
    return len(query_terms & relevant) / len(query_terms) if query_terms else 0.0


def bucket_means(buckets, values: dict[str, float], per_query: dict) -> list[dict]:
    rows = []
    for label, low, high in buckets:
        qids = [qid for qid, value in values.items() if low <= value < high]
        row = {"bucket": label, "queries": len(qids)}
        for pipeline, scores in per_query.items():
            row[pipeline] = sum(scores[q]["nDCG@10"] for q in qids) / len(qids) if qids else None
        rows.append(row)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", choices=sorted(BEIR), default="scifact")
    args = parser.parse_args()

    runs_path = RUNS_DIR / f"{args.dataset}.json"
    detail_path = RESULTS_DIR / f"{args.dataset}_per_query.json"
    if not runs_path.exists() or not detail_path.exists():
        raise SystemExit(f"run scripts/evaluate.py --dataset {args.dataset} first")
    runs = json.loads(runs_path.read_text(encoding="utf-8"))
    per_query = json.loads(detail_path.read_text(encoding="utf-8"))["scores"]
    corpus = load_beir(args.dataset)
    qrels = corpus.qrels
    out: dict = {"dataset": args.dataset}

    if "bm25" in runs and "dense" in runs:
        bm25, dense = runs["bm25"], runs["dense"]
        out["rrf_k"] = [{"k": k, "nDCG@10": mean_ndcg(fused(bm25, dense, k), qrels)} for k in RRF_KS]
        out["bm25_weight"] = [
            {"weight": w, "nDCG@10": mean_ndcg(fused(bm25, dense, 60, [w, 1 - w]), qrels)} for w in BM25_WEIGHTS
        ]

    if "hybrid" in runs:
        # Scores for the top 50 are already on disk from the evaluation, so this does not run the model.
        factory = PipelineFactory(corpus, name=args.dataset)
        scorer = factory.scorer()
        out["rerank_depth"] = []
        for depth in RERANK_DEPTHS:
            run = {
                qid: [d for d, _ in rerank(scorer, corpus.queries[qid], ranked, depth)] if depth else ranked
                for qid, ranked in runs["hybrid"].items()
            }
            out["rerank_depth"].append({"depth": depth, "nDCG@10": mean_ndcg(run, qrels)})
        scorer.save()

    query_terms = {qid: set(preprocess(text)) for qid, text in corpus.queries.items()}
    relevant_ids = {d for judged in qrels.values() for d, grade in judged.items() if grade > 0}
    texts = dict(zip(corpus.doc_ids, corpus.searchable_texts()))
    doc_terms = {d: set(preprocess(texts[d])) for d in relevant_ids if d in texts}
    lengths = {qid: float(len(terms)) for qid, terms in query_terms.items()}
    overlaps = {qid: term_overlap(query_terms[qid], qrels[qid], doc_terms) for qid in query_terms}
    out["by_query_length"] = bucket_means(LENGTH_BUCKETS, lengths, per_query)
    out["by_term_overlap"] = bucket_means(OVERLAP_BUCKETS, overlaps, per_query)

    titles = dict(zip(corpus.doc_ids, corpus.titles))
    best_run = runs.get("hybrid") or next(iter(runs.values()))
    out["missed_by_all"] = [
        {
            "query": corpus.queries[qid],
            "term_overlap": round(overlaps[qid], 2),
            "relevant": [titles.get(d, d) for d, grade in qrels[qid].items() if grade > 0][:2],
            "retrieved_first": titles.get(best_run[qid][0], "") if best_run[qid] else "",
        }
        for qid in corpus.queries
        if all(scores[qid]["nDCG@10"] == 0 for scores in per_query.values())
    ]

    path = RESULTS_DIR / f"{args.dataset}_ablations.json"
    path.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(f"{args.dataset}: {len(out['missed_by_all'])} queries missed by every pipeline; wrote {path.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
