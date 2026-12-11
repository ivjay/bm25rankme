from bookir.datasets import load_books, load_cmu_books, _title_key


def test_books_load_with_title_as_id():
    corpus = load_books()
    assert len(corpus) == 11
    assert "Dune" in corpus.doc_ids
    assert all(corpus.texts)


def test_cmu_loader_parses_skips_and_ignores_bad_rows(tmp_path):
    path = tmp_path / "books.txt"
    path.write_text(
        "1\t/m/1\tDune\tFrank Herbert\t1965\t{}\t Desert planet. \n"
        "2\t/m/2\tDune: House Atreides\tBrian Herbert\t1999\t{}\tA prequel.\n"
        "3\t/m/3\tNo Summary\tNobody\t2000\t{}\t\n"
        "a malformed line\n",
        encoding="utf-8",
    )

    corpus = load_cmu_books(path, skip_titles=frozenset({_title_key("Dune")}))

    assert corpus.doc_ids == ["cmu:2"]
    assert corpus.titles == ["Dune: House Atreides (Brian Herbert)"]
    assert corpus.texts == ["A prequel."]
