"""Retrieval-augmented answers: hand the retrieved passages to Claude and get back
an answer whose sentences cite the passages they came from.

Needs the optional ``anthropic`` dependency and credentials (``ant auth login`` or
ANTHROPIC_API_KEY). ``available()`` reports whether both are present so callers can
fall back to plain search.
"""

import os
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

MODEL = "claude-opus-5-5"
FALLBACK_BETA = "server-side-fallback-2026-07-01"

SYSTEM = (
    "You answer questions about books using only the documents provided. "
    "Answer in two to four sentences. If the documents do not contain the answer, "
    "say that the collection does not cover it instead of answering from memory."
)


@dataclass
class Citation:
    title: str
    quote: str


@dataclass
class Segment:
    text: str
    citations: list[Citation] = field(default_factory=list)


@dataclass
class Answer:
    segments: list[Segment]
    refused: bool = False

    @property
    def text(self) -> str:
        return "".join(segment.text for segment in self.segments)


def available() -> bool:
    try:
        import anthropic  # noqa: F401
    except ImportError:
        return False
    if os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"):
        return True
    # `ant auth login` stores its profile here; the zero-argument client reads it.
    return (Path.home() / ".config" / "anthropic").is_dir()


def answer(question: str, passages: Sequence[tuple[str, str]], client=None) -> Answer:
    """``passages`` is a list of (title, text), best first."""
    import anthropic

    if not passages:
        return Answer([Segment("No passages were retrieved for this question.")])
    client = client or anthropic.Anthropic()

    documents = [
        {
            "type": "document",
            "source": {"type": "text", "media_type": "text/plain", "data": text},
            "title": title,
            "citations": {"enabled": True},
        }
        for title, text in passages
    ]
    response = client.beta.messages.create(
        model=MODEL,
        max_tokens=16000,
        output_config={"effort": "medium"},
        betas=[FALLBACK_BETA],
        fallbacks="default",
        system=SYSTEM,
        messages=[{"role": "user", "content": [*documents, {"type": "text", "text": question}]}],
    )
    if response.stop_reason == "refusal":
        return Answer([Segment("The model declined to answer this question.")], refused=True)

    segments = []
    for block in response.content:
        if block.type != "text":
            continue
        citations = [
            Citation(title=c.document_title or passages[c.document_index][0], quote=c.cited_text)
            for c in (block.citations or [])
        ]
        segments.append(Segment(block.text, citations))
    return Answer(segments)
