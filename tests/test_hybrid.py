import pytest

from bookir.hybrid import HybridRetriever, reciprocal_rank_fusion


def test_rrf_scores():
    fused = dict(reciprocal_rank_fusion([["a", "b"], ["b", "c"]], k=60))
    assert fused["b"] == pytest.approx(1 / 62 + 1 / 61)
    assert fused["a"] == pytest.approx(1 / 61)
    assert fused["c"] == pytest.approx(1 / 62)


def test_document_in_both_lists_wins():
    fused = reciprocal_rank_fusion([["a", "b", "c"], ["d", "b", "e"]])
    assert fused[0][0] == "b"


def test_ties_keep_first_seen_order():
    fused = reciprocal_rank_fusion([["a"], ["b"]])
    assert [doc_id for doc_id, _ in fused] == ["a", "b"]


class Fixed:
    def __init__(self, ranking):
        self.ranking = ranking

    def search(self, query, k=10):
        return [(d, 0.0) for d in self.ranking[:k]]


def test_hybrid_retriever_fuses_and_truncates():
    hybrid = HybridRetriever([Fixed(["a", "b", "c"]), Fixed(["c", "b", "d"])])
    results = hybrid.search("anything", k=2)
    assert len(results) == 2
    assert {doc_id for doc_id, _ in results} <= {"a", "b", "c"}


def test_weights_shift_the_fusion():
    lexical, dense = ["a", "b"], ["b", "a"]
    assert reciprocal_rank_fusion([lexical, dense], weights=[1.0, 0.0])[0][0] == "a"
    assert reciprocal_rank_fusion([lexical, dense], weights=[0.0, 1.0])[0][0] == "b"
    with pytest.raises(ValueError):
        reciprocal_rank_fusion([lexical, dense], weights=[1.0])
