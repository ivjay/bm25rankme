import math

import pytest

from bookir.bm25 import BM25
from bookir.datasets import load_books
from bookir.text import preprocess


def whitespace(text):
    return text.split()


def test_score_matches_hand_calculation():
    # Lengths 3, 2, 3 -> avgdl 8/3. "cat" is in 2 of 3 documents.
    bm25 = BM25(k1=1.5, b=0.75, analyzer=whitespace).fit(
        ["d1", "d2", "d3"], ["cat cat dog", "dog bird", "cat fish fish"]
    )
    idf = math.log(1 + (3 - 2 + 0.5) / (2 + 0.5))
    norm = 1.5 * (1 - 0.75 + 0.75 * 3 / (8 / 3))
    expected_d1 = idf * 2 * 2.5 / (2 + norm)
    expected_d3 = idf * 1 * 2.5 / (1 + norm)

    results = bm25.search("cat")

    assert [doc_id for doc_id, _ in results] == ["d1", "d3"]
    assert results[0][1] == pytest.approx(expected_d1)
    assert results[1][1] == pytest.approx(expected_d3)


def test_documents_without_a_query_term_are_not_returned():
    bm25 = BM25(analyzer=whitespace).fit(["d1", "d2"], ["cat dog", "bird fish"])
    assert [doc_id for doc_id, _ in bm25.search("cat")] == ["d1"]
    assert bm25.search("zebra") == []
    assert bm25.search("") == []


def test_k_limits_results():
    bm25 = BM25(analyzer=whitespace).fit(["a", "b", "c"], ["x", "x x", "x y"])
    assert len(bm25.search("x", k=2)) == 2


def test_fit_rejects_bad_input():
    with pytest.raises(ValueError):
        BM25().fit([], [])
    with pytest.raises(ValueError):
        BM25().fit(["a"], [])


def brute_force_scores(doc_ids, texts, query, k1=1.5, b=0.75):
    """The original 2024 implementation's arithmetic: every term against every document."""
    docs = [preprocess(t) for t in texts]
    n = len(docs)
    avgdl = sum(len(d) for d in docs) / n
    scores = {}
    for doc_id, terms in zip(doc_ids, docs):
        total = 0.0
        for term in preprocess(query):
            tf = terms.count(term)
            if tf == 0:
                continue
            df = sum(term in d for d in docs)
            idf = math.log((n - df + 0.5) / (df + 0.5) + 1)
            total += idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * len(terms) / avgdl))
        if total > 0:
            scores[doc_id] = total
    return scores


@pytest.mark.parametrize("query", ["wizard school", "survival at sea", "marriage and mystery", "innovation"])
def test_posting_list_search_agrees_with_brute_force_on_books(query):
    corpus = load_books()
    bm25 = BM25().fit(corpus.doc_ids, corpus.texts)

    got = dict(bm25.search(query, k=len(corpus)))
    expected = brute_force_scores(corpus.doc_ids, corpus.texts, query)

    assert got.keys() == expected.keys()
    for doc_id, score in expected.items():
        assert got[doc_id] == pytest.approx(score)


def test_explain_parts_sum_to_the_score():
    bm25 = BM25(analyzer=whitespace).fit(["d1", "d2", "d3"], ["cat cat dog", "dog bird", "cat fish fish"])
    score = dict(bm25.search("cat dog zebra"))["d1"]

    parts = bm25.explain("cat dog zebra", "d1")

    assert [term for term, _ in parts] == ["cat", "dog"]
    assert sum(value for _, value in parts) == pytest.approx(score)
    assert bm25.explain("bird", "d1") == []
    with pytest.raises(KeyError):
        bm25.explain("cat", "missing")
