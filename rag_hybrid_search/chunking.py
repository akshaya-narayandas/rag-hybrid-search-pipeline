"""Word-based document chunking with configurable overlap."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Chunk:
    """A contiguous slice of a document, measured in words."""

    chunk_id: str
    doc_id: str
    text: str
    start_word: int
    end_word: int  # exclusive


def chunk_text(
    doc_id: str,
    text: str,
    chunk_size: int = 60,
    overlap: int = 15,
) -> list[Chunk]:
    """Split *text* into overlapping word windows.

    Args:
        doc_id: Identifier of the source document; chunk ids are derived
            from it as ``"<doc_id>#<index>"``.
        text: The document body. Empty or whitespace-only text produces
            no chunks (rather than one empty chunk).
        chunk_size: Maximum number of words per chunk. Must be positive.
        overlap: Number of words shared between consecutive chunks. Must
            satisfy ``0 <= overlap < chunk_size`` so the window always
            advances.

    Raises:
        ValueError: If ``doc_id`` is empty, ``chunk_size`` is not positive,
            or ``overlap`` is negative or not smaller than ``chunk_size``.
        TypeError: If ``text`` is not a string.
    """
    if not doc_id:
        raise ValueError("doc_id must not be empty")
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0:
        raise ValueError("overlap must not be negative")
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    words = text.split()
    if not words:
        return []

    step = chunk_size - overlap
    chunks: list[Chunk] = []
    start = 0
    index = 0
    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunks.append(
            Chunk(
                chunk_id=f"{doc_id}#{index}",
                doc_id=doc_id,
                text=" ".join(words[start:end]),
                start_word=start,
                end_word=end,
            )
        )
        if end == len(words):
            break
        start += step
        index += 1
    return chunks
