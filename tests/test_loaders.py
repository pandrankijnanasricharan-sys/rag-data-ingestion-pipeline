from pathlib import Path

import pytest

from rag.loaders import load_file


def test_loads_plain_text(tmp_path: Path):
    source = tmp_path / "notes.txt"
    source.write_text("A small RAG document.", encoding="utf-8")
    segments = load_file(source)
    assert len(segments) == 1
    assert segments[0].text == "A small RAG document."


def test_rejects_unsupported_file(tmp_path: Path):
    source = tmp_path / "notes.csv"
    source.write_text("a,b", encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported file type"):
        load_file(source)


def test_rejects_missing_file(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        load_file(tmp_path / "missing.txt")


def test_rejects_oversized_file(tmp_path: Path):
    source = tmp_path / "large.txt"
    # Sparse file avoids allocating a large test string in memory.
    with source.open("wb") as handle:
        handle.truncate(50 * 1024 * 1024 + 1)
    with pytest.raises(ValueError, match="50 MiB"):
        load_file(source)
