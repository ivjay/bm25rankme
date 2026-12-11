import math
import random

import pytest

from bookir import metrics


def test_hand_computed_values():
    ranked = ["a", "b", "c", "d"]
    qrels = {"a": 1, "c": 2, "z": 1}

    assert metrics.precision_at_k(ranked, qrels, 2) == 0.5
    assert metrics.recall_at_k(ranked, qrels, 4) == pytest.approx(2 / 3)
    assert metrics.average_precision(ranked, qrels) == pytest.approx((1 / 1 + 2 / 3) / 3)
    assert metrics.reciprocal_rank_at_k(["x", "c"], qrels, 10) == 0.5
    dcg = 1 / math.log2(2) + 2 / math.log2(4)
    idcg = 2 / math.log2(2) + 1 / math.log2(3) + 1 / math.log2(4)
    assert metrics.ndcg_at_k(ranked, qrels, 10) == pytest.approx(dcg / idcg)


def test_zero_grade_judgements_are_not_relevant():
    assert metrics.recall_at_k(["a"], {"a": 0, "b": 1}, 10) == 0.0
    assert metrics.ndcg_at_k(["a"], {"a": 0}, 10) == 0.0


def test_missing_query_counts_as_zero():
    qrels = {"q1": {"a": 1}, "q2": {"b": 1}}
    scores = metrics.evaluate({"q1": ["a"]}, qrels)
    assert scores["nDCG@10"] == 0.5


def test_agrees_with_ranx_on_random_runs():
    ranx = pytest.importorskip("ranx")
    rng = random.Random(0)
    docs = [f"d{i}" for i in range(300)]
    qrels, run, run_scores = {}, {}, {}
    for q in range(40):
        qid = f"q{q}"
        qrels[qid] = {d: rng.choice([1, 1, 2]) for d in rng.sample(docs, rng.randint(1, 15))}
        ranked = rng.sample(docs, 150)
        run[qid] = ranked
        run_scores[qid] = {d: float(len(ranked) - i) for i, d in enumerate(ranked)}

    ours = metrics.evaluate(run, qrels)
    theirs = ranx.evaluate(
        ranx.Qrels(qrels),
        ranx.Run(run_scores),
        ["ndcg@10", "recall@100", "mrr@10", "map", "precision@10"],
    )

    assert ours["nDCG@10"] == pytest.approx(theirs["ndcg@10"])
    assert ours["Recall@100"] == pytest.approx(theirs["recall@100"])
    assert ours["MRR@10"] == pytest.approx(theirs["mrr@10"])
    assert ours["MAP"] == pytest.approx(theirs["map"])
    assert ours["P@10"] == pytest.approx(theirs["precision@10"])
