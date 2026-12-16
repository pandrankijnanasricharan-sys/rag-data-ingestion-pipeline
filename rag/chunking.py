"""Chunking strategies used by the RAG ingestion pipeline.

Strategies:
- fixed: fixed character windows with configurable overlap.
- recursive: split on paragraph/line/sentence/word boundaries in that order.
- sentence: group complete sentences up to a target character size.
- semantic: detect topic shifts from Gemini sentence-window embeddings.
"""
from __future__ import annotations

import re
from typing import Callable

import numpy as np

EmbedFn = Callable[[list[str]], np.ndarray]
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")
_PARAGRAPH_SPLIT = re.compile(r"\n\s*\n")


def split_sentences(text: str, max_chars: int = 1800) -> list[str]:
    """Split text into sentences, preserving paragraph boundaries where possible."""
    result: list[str] = []
    for paragraph in _PARAGRAPH_SPLIT.split(text):
        paragraph = re.sub(r"\s+", " ", paragraph).strip()
        if not paragraph:
            continue
        for sentence in _SENTENCE_SPLIT.split(paragraph):
            sentence = sentence.strip()
            while len(sentence) > max_chars:
                cut = sentence.rfind(" ", 0, max_chars)
                cut = cut if cut > 0 else max_chars
                result.append(sentence[:cut].strip())
                sentence = sentence[cut:].strip()
            if sentence:
                result.append(sentence)
    return result


def _window_chunks(text: str, chunk_size: int, overlap: int) -> list[str]:
    if chunk_size < 1:
        raise ValueError("chunk_size must be at least 1")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and smaller than chunk_size")
    text = text.strip()
    if not text:
        return []
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        if end < len(text):
            boundary = text.rfind(" ", start, end)
            if boundary > start:
                end = boundary
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return chunks


def fixed_size_chunks(text: str, chunk_size: int = 1000, overlap: int = 150) -> list[str]:
    """Create character-sized chunks; overlap carries context across boundaries."""
    return _window_chunks(text, chunk_size, overlap)


def recursive_chunks(text: str, chunk_size: int = 1000, overlap: int = 100) -> list[str]:
    """Recursively prefer natural separators before falling back to character windows."""
    if chunk_size < 1:
        raise ValueError("chunk_size must be at least 1")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and smaller than chunk_size")
    text = text.strip()
    if not text:
        return []
    separators = ["\n\n", "\n", ". ", "? ", "! ", "; ", ", ", " "]

    def split_piece(piece: str, level: int) -> list[str]:
        piece = piece.strip()
        if len(piece) <= chunk_size:
            return [piece] if piece else []
        if level >= len(separators):
            return _window_chunks(piece, chunk_size, overlap)
        parts = piece.split(separators[level])
        if len(parts) == 1:
            return split_piece(piece, level + 1)
        rebuilt = []
        sep = separators[level]
        for i, part in enumerate(parts):
            if part.strip():
                rebuilt.append(part.strip() + (sep.strip() if i < len(parts) - 1 and sep.strip() else ""))
        chunks, current = [], ""
        for part in rebuilt:
            candidate = (current + " " + part).strip()
            if len(candidate) <= chunk_size:
                current = candidate
            else:
                if current:
                    chunks.append(current)
                if len(part) > chunk_size:
                    chunks.extend(split_piece(part, level + 1))
                    current = ""
                else:
                    current = part
        if current:
            chunks.append(current)
        if overlap and len(chunks) > 1:
            with_overlap = [chunks[0]]
            for previous, current_chunk in zip(chunks, chunks[1:]):
                tail = previous[-overlap:]
                with_overlap.append((tail + " " + current_chunk).strip())
            return with_overlap
        return chunks

    return split_piece(text, 0)


def sentence_chunks(text: str, chunk_size: int = 1000) -> list[str]:
    """Group whole sentences until the target character count is reached."""
    if chunk_size < 1:
        raise ValueError("chunk_size must be at least 1")
    sentences = split_sentences(text, max_chars=chunk_size)
    chunks: list[str] = []
    current: list[str] = []
    current_len = 0
    for sentence in sentences:
        extra = len(sentence) + (1 if current else 0)
        if current and current_len + extra > chunk_size:
            chunks.append(" ".join(current))
            current, current_len = [], 0
        current.append(sentence)
        current_len += len(sentence) + (1 if len(current) > 1 else 0)
    if current:
        chunks.append(" ".join(current))
    return chunks


class SemanticChunker:
    """Split at high cosine-distance breakpoints between sentence windows."""

    def __init__(
        self,
        embed_fn: EmbedFn,
        *,
        breakpoint_percentile: float = 90.0,
        buffer_size: int = 1,
        min_chunk_chars: int = 300,
        max_chunk_chars: int = 1800,
        overlap_sentences: int = 1,
    ):
        if not 0 <= breakpoint_percentile <= 100:
            raise ValueError("breakpoint_percentile must be between 0 and 100")
        if min_chunk_chars < 1 or max_chunk_chars < min_chunk_chars:
            raise ValueError("Invalid semantic chunk size limits")
        self.embed_fn = embed_fn
        self.percentile = breakpoint_percentile
        self.buffer = max(0, buffer_size)
        self.min_chars = min_chunk_chars
        self.max_chars = max_chunk_chars
        self.overlap = max(0, overlap_sentences)

    def split(self, text: str) -> list[str]:
        sentences = split_sentences(text, self.max_chars)
        if not sentences:
            return []
        if len(sentences) < 3:
            return [" ".join(sentences)]
        windows = [
            " ".join(sentences[max(0, i - self.buffer):min(len(sentences), i + self.buffer + 1)])
            for i in range(len(sentences))
        ]
        embeddings = np.asarray(self.embed_fn(windows), dtype=np.float32)
        if embeddings.ndim != 2 or embeddings.shape[0] != len(windows):
            raise ValueError("embed_fn must return one embedding vector per input text")
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        embeddings = embeddings / norms
        distances = 1.0 - np.sum(embeddings[:-1] * embeddings[1:], axis=1)
        threshold = float(np.percentile(distances, self.percentile))
        groups: list[list[str]] = []
        current = [sentences[0]]
        for i, distance in enumerate(distances):
            if distance > threshold:
                groups.append(current)
                current = []
            current.append(sentences[i + 1])
        groups.append(current)
        groups = self._enforce_sizes(groups)
        rendered = []
        for i, group in enumerate(groups):
            prefix = groups[i - 1][-self.overlap:] if i > 0 and self.overlap else []
            rendered.append(" ".join(prefix + group))
        return rendered

    def _enforce_sizes(self, groups: list[list[str]]) -> list[list[str]]:
        sized: list[list[str]] = []
        for group in groups:
            current: list[str] = []
            for sentence in group:
                candidate = " ".join(current + [sentence])
                if current and len(candidate) > self.max_chars:
                    sized.append(current)
                    current = []
                current.append(sentence)
            if current:
                sized.append(current)
        merged: list[list[str]] = []
        for group in sized:
            if merged and len(" ".join(merged[-1] + group)) <= self.max_chars and len(" ".join(merged[-1])) < self.min_chars:
                merged[-1].extend(group)
            else:
                merged.append(group)
        if len(merged) > 1 and len(" ".join(merged[-1])) < self.min_chars:
            if len(" ".join(merged[-2] + merged[-1])) <= self.max_chars:
                merged[-2].extend(merged.pop())
        return merged


def chunk_text(
    text: str,
    strategy: str,
    *,
    chunk_size: int = 1000,
    overlap: int = 150,
    embed_fn: EmbedFn | None = None,
    breakpoint_percentile: float = 90.0,
    buffer_size: int = 1,
    min_chunk_chars: int = 300,
    max_chunk_chars: int = 1800,
    overlap_sentences: int = 1,
) -> list[str]:
    """Dispatch to a selected chunking strategy."""
    strategy = strategy.lower().strip()
    if strategy == "fixed":
        return fixed_size_chunks(text, chunk_size, overlap)
    if strategy == "recursive":
        return recursive_chunks(text, chunk_size, overlap)
    if strategy == "sentence":
        return sentence_chunks(text, chunk_size)
    if strategy == "semantic":
        if embed_fn is None:
            raise ValueError("Semantic chunking requires an embedding function")
        return SemanticChunker(
            embed_fn,
            breakpoint_percentile=breakpoint_percentile,
            buffer_size=buffer_size,
            min_chunk_chars=min_chunk_chars,
            max_chunk_chars=max_chunk_chars,
            overlap_sentences=overlap_sentences,
        ).split(text)
    raise ValueError(f"Unknown chunking strategy: {strategy}")
