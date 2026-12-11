"""Download the CMU Book Summary Corpus (16,559 Wikipedia plot summaries, CC BY-SA)
into data/cmu_books/ and build the demo's dense index so the first search is fast.

    python scripts/fetch_books.py
    python scripts/fetch_books.py --no-index
"""

import argparse
import shutil
import tarfile
import tempfile
import urllib.request
from pathlib import Path

from bookir.datasets import CMU_BOOKS_FILE, load_demo_corpus

URL = "https://www.cs.cmu.edu/~dbamman/data/booksummaries.tar.gz"
MEMBER = "booksummaries/booksummaries.txt"


def fetch() -> None:
    if CMU_BOOKS_FILE.exists():
        print(f"already present: {CMU_BOOKS_FILE}")
        return
    CMU_BOOKS_FILE.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        archive = Path(tmp) / "booksummaries.tar.gz"
        print(f"downloading {URL}")
        with urllib.request.urlopen(URL, timeout=120) as response, archive.open("wb") as out:
            shutil.copyfileobj(response, out)
        # Copy the one expected file out by name; nothing else in the archive is written to disk.
        with tarfile.open(archive) as tar, tar.extractfile(MEMBER) as source:
            with CMU_BOOKS_FILE.open("wb") as out:
                shutil.copyfileobj(source, out)
    print(f"wrote {CMU_BOOKS_FILE}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--no-index", action="store_true", help="download only; skip embedding the corpus")
    args = parser.parse_args()

    fetch()
    corpus = load_demo_corpus()
    print(f"demo corpus: {len(corpus)} books")
    if not args.no_index:
        from bookir.pipeline import PipelineFactory

        print("embedding the corpus (several minutes on a CPU, cached afterwards)")
        PipelineFactory(corpus, show_progress=True).get("dense")
        print("dense index cached")


if __name__ == "__main__":
    main()
