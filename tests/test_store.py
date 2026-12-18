"""Persistence and input-validation tests; FAISS is required for these tests."""
from __future__ import annotations

import hashlib

import numpy as np
import pytest

faiss = pytest.importorskip("faiss")
from rag.store import VectorStore  # noqa: E402


def _payload(text="A useful test chunk."):
    pieces = [{"text": text, "page": None, "chunk_idx": 0}]
    vectors = np.asarray([[1.0, 0.0, 0.0]], dtype=np.float32)
    digest = hashlib.sha256(text.encode()).hexdigest()
    return pieces, vectors, digest


def test_add_search_delete_and_reopen(tmp_path):
    store = VectorStore(tmp_path / "index", 3)
    pieces, vectors, digest = _payload()
    store.add_document("notes.txt", digest, pieces, vectors)
    assert store.stats()["documents"] == 1
    assert store.search(np.asarray([1, 0, 0], dtype=np.float32), 1)[0][0] == 1
    store.close()

    reopened = VectorStore(tmp_path / "index", 3)
    assert reopened.stats()["chunks"] == 1
    assert reopened.delete_document("notes.txt") is True
    assert reopened.stats()["vectors"] == 0
    assert reopened.delete_document("notes.txt") is False
    reopened.close()


def test_rebuilds_missing_or_corrupt_faiss_cache(tmp_path):
    store = VectorStore(tmp_path / "index", 3)
    pieces, vectors, digest = _payload()
    store.add_document("notes.txt", digest, pieces, vectors)
    store.close()
    (tmp_path / "index" / "faiss.index").write_bytes(b"not a faiss index")

    reopened = VectorStore(tmp_path / "index", 3)
    assert reopened.stats()["vectors"] == 1
    assert reopened.search(np.asarray([1, 0, 0], dtype=np.float32), 1)
    reopened.close()


@pytest.mark.parametrize("name", ["", "..", "../secret.txt", "folder/file.txt", "folder\\file.txt", "bad\nname.txt"])
def test_rejects_unsafe_document_names(name):
    with pytest.raises(ValueError):
        VectorStore.validate_document_name(name)


def test_rejects_invalid_embedding_shape_and_digest(tmp_path):
    store = VectorStore(tmp_path / "index", 3)
    pieces, vectors, digest = _payload()
    with pytest.raises(ValueError, match="shape"):
        store.add_document("notes.txt", digest, pieces, np.ones((1, 2), dtype=np.float32))
    with pytest.raises(ValueError, match="sha256"):
        store.add_document("notes.txt", "invalid", pieces, vectors)
    assert store.stats()["documents"] == 0
    store.close()


def test_rejects_non_finite_vectors(tmp_path):
    store = VectorStore(tmp_path / "index", 3)
    pieces, _, digest = _payload()
    with pytest.raises(ValueError, match="finite"):
        store.add_document("notes.txt", digest, pieces, np.asarray([[np.nan, 0, 0]], dtype=np.float32))
    store.close()
