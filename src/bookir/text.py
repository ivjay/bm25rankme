"""Tokenisation and preprocessing shared by the lexical retriever and the snippet code."""

import re
from functools import lru_cache

from nltk.stem import PorterStemmer

from .stopwords import ENGLISH

_TOKEN = re.compile(r"\w+")
_stemmer = PorterStemmer()


def stopword_set() -> frozenset[str]:
    return ENGLISH


@lru_cache(maxsize=200_000)
def stem(token: str) -> str:
    return _stemmer.stem(token)


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


def preprocess(text: str) -> list[str]:
    """Lowercase, split on word characters, drop stopwords, Porter-stem."""
    return [stem(t) for t in tokenize(text) if t not in ENGLISH]
