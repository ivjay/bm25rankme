"""A local search log for the demo and the summary shown on its analytics page.

One JSON object per line, appended to a file on the machine running the demo.
Nothing is sent anywhere.
"""

import json
import statistics
import threading
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

_write_lock = threading.Lock()


def record(path: Path, query: str, mode: str, ms: float, results: int, top: str = "") -> None:
    entry = {
        "at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "query": query,
        "mode": mode,
        "ms": round(ms, 1),
        "results": results,
        "top": top,
    }
    with _write_lock:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as log:
            log.write(json.dumps(entry, ensure_ascii=False) + "\n")


def read(path: Path) -> list[dict]:
    if not path.exists():
        return []
    entries = []
    with path.open(encoding="utf-8") as log:
        for line in log:
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue  # a line cut short by a crash mid-write
            if isinstance(entry, dict) and {"query", "mode", "ms", "results"} <= entry.keys():
                entries.append(entry)
    return entries


def summarise(entries: list[dict], top_n: int = 10, recent_n: int = 15) -> dict:
    by_mode: dict[str, list[float]] = defaultdict(list)
    for entry in entries:
        by_mode[entry["mode"]].append(entry["ms"])
    modes = [
        {
            "mode": mode,
            "searches": len(times),
            "median_ms": statistics.median(times),
            "p95_ms": sorted(times)[min(len(times) - 1, int(0.95 * len(times)))],
        }
        for mode, times in sorted(by_mode.items(), key=lambda item: -len(item[1]))
    ]
    normalised = [" ".join(entry["query"].lower().split()) for entry in entries]
    empty = Counter(q for q, entry in zip(normalised, entries) if entry["results"] == 0)
    return {
        "total": len(entries),
        "distinct_queries": len(set(normalised)),
        "modes": modes,
        "top_queries": Counter(normalised).most_common(top_n),
        "empty_queries": empty.most_common(top_n),
        "empty_share": sum(empty.values()) / len(entries) if entries else 0.0,
        "recent": entries[-recent_n:][::-1],
    }
