import pytest

pytest.importorskip("rank_bm25")

from rag.retrieval import tokenize


def test_tokenize_removes_common_stop_words_and_normalizes():
    assert tokenize("The QUICK brown fox and the dog") == ["quick", "brown", "fox", "dog"]


def test_tokenize_handles_empty_and_punctuation():
    assert tokenize("... !!!") == []
    assert tokenize("RAG-based retrieval") == ["rag", "based", "retrieval"]
