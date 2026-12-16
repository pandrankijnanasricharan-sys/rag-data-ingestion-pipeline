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
