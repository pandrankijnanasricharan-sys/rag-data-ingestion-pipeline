import hashlib
import re

import numpy as np
import pytest

from rag.chunking import (
    SemanticChunker,
    chunk_text,
    fixed_size_chunks,
    recursive_chunks,
    sentence_chunks,
)


def fake_embeddings(texts):
    """Deterministic word-hash embeddings; no API key or network required."""
    dim = 64
    vectors = np.zeros((len(texts), dim), dtype=np.float32)
    for row, text in enumerate(texts):
        for word in re.findall(r"\w+", text.lower()):
            index = int(hashlib.sha256(word.encode()).hexdigest(), 16) % dim
            vectors[row, index] += 1
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1
    return vectors / norms


SAMPLE = (
    "Cats are small mammals. Cats purr and chase toys. Kittens need food and sleep. "
    "A cat uses whiskers to sense nearby objects. "
    "Cars use engines to move. Engines burn fuel and produce power. "
    "A vehicle needs tyres, brakes, and regular maintenance. "
    "Electric cars use batteries and electric motors."
)


def test_fixed_size_returns_chunks_and_respects_limits():
    chunks = fixed_size_chunks("alpha beta gamma delta epsilon zeta eta theta", 20, 4)
    assert len(chunks) > 1
    assert all(len(chunk) <= 20 for chunk in chunks)


def test_recursive_chunker_prefers_paragraph_boundaries():
    text = "First paragraph has related details.\n\nSecond paragraph has other details.\n\nThird paragraph."
    chunks = recursive_chunks(text, chunk_size=40, overlap=0)
    assert len(chunks) >= 2
    assert all(chunk.strip() for chunk in chunks)


def test_sentence_chunker_keeps_sentence_units():
    chunks = sentence_chunks("One short sentence. Another short sentence. A final sentence.", 40)
    assert len(chunks) >= 2
    assert all(chunk.endswith((".", "!", "?")) for chunk in chunks)


def test_semantic_chunker_uses_embeddings_and_returns_text():
    chunker = SemanticChunker(
        fake_embeddings,
        breakpoint_percentile=70,
        min_chunk_chars=30,
        max_chunk_chars=180,
        overlap_sentences=0,
    )
    chunks = chunker.split(SAMPLE)
    assert len(chunks) >= 2
    assert all(isinstance(chunk, str) and chunk.strip() for chunk in chunks)


@pytest.mark.parametrize("strategy", ["fixed", "recursive", "sentence", "semantic"])
def test_chunk_text_dispatches_all_strategies(strategy):
    kwargs = {"embed_fn": fake_embeddings} if strategy == "semantic" else {}
    result = chunk_text(SAMPLE, strategy, chunk_size=180, overlap=20, **kwargs)
    assert result
    assert all(isinstance(part, str) for part in result)


def test_invalid_strategy_fails_clearly():
    with pytest.raises(ValueError, match="Unknown chunking strategy"):
        chunk_text(SAMPLE, "unknown")


def test_semantic_strategy_requires_embedding_function():
    with pytest.raises(ValueError, match="requires an embedding function"):
        chunk_text(SAMPLE, "semantic")
