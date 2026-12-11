from bookir import usage


def test_record_then_read_round_trips(tmp_path):
    log = tmp_path / "nested" / "searches.jsonl"
    usage.record(log, "Wizard  School", "bm25", 5.26, 10, "Od Magic")
    usage.record(log, "zzz", "dense", 31.0, 0)

    entries = usage.read(log)

    assert [e["query"] for e in entries] == ["Wizard  School", "zzz"]
    assert entries[0]["ms"] == 5.3 and entries[0]["top"] == "Od Magic"


def test_read_skips_broken_lines_and_missing_file(tmp_path):
    assert usage.read(tmp_path / "absent.jsonl") == []
    log = tmp_path / "searches.jsonl"
    log.write_text('{"query": "a", "mode": "bm25", "ms": 1, "results": 2}\n{"query": "cut off\n[1, 2]\n', encoding="utf-8")
    assert len(usage.read(log)) == 1


def test_summarise():
    entries = [
        {"query": "Wizard school", "mode": "bm25", "ms": 4.0, "results": 10},
        {"query": "wizard  school", "mode": "hybrid", "ms": 30.0, "results": 10},
        {"query": "zzz", "mode": "bm25", "ms": 6.0, "results": 0},
        {"query": "dune", "mode": "bm25", "ms": 8.0, "results": 3},
    ]

    summary = usage.summarise(entries)

    assert summary["total"] == 4 and summary["distinct_queries"] == 3
    assert summary["top_queries"][0] == ("wizard school", 2)
    assert summary["empty_queries"] == [("zzz", 1)] and summary["empty_share"] == 0.25
    assert summary["modes"][0] == {"mode": "bm25", "searches": 3, "median_ms": 6.0, "p95_ms": 8.0}
    assert summary["recent"][0]["query"] == "dune"


def test_summarise_empty_log():
    summary = usage.summarise([])
    assert summary["total"] == 0 and summary["modes"] == [] and summary["empty_share"] == 0.0
