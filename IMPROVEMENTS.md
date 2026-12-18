# Hardening and optimization update

This update keeps the original Gemini + FAISS + SQLite + BM25 architecture.

## Implemented

- SQLite remains the source of truth; FAISS is treated as a rebuildable cache.
- FAISS cache validation now checks the stored vector IDs, dimension, and count before reuse.
- Rebuilds validate stored embedding byte lengths and reject non-finite vectors.
- Document replacement/deletion uses SQLite transactions; FAISS is rebuilt from committed rows.
- Atomic FAISS file replacement cleans up temporary files after success or failure.
- Document names reject path components, control characters, and oversized names.
- Embedding shape, digest format, finite values, query vector shape, and retrieval arguments are validated.
- Large document inputs are capped at 50 MiB; missing/non-file inputs fail clearly.
- Streamlit escapes document names and constrains local upload deletion to the uploads directory.
- Gemini embedding responses are checked for count, dimensionality, and finite values; empty generation responses are reported clearly.
- BM25 top-k selection avoids sorting every corpus score when only a small result set is needed.
- The generation system prompt explicitly treats document excerpts as untrusted data, not instructions.
- Added persistence, retrieval-tokenization, and loader validation tests.

## Validation

`python -m compileall -q app.py ingest.py query.py rag tests` completed successfully.

`pytest -q` completed with **14 passed** in the provided execution environment.

FAISS- and rank-bm25-dependent tests are guarded with `pytest.importorskip`; those optional test modules could not execute in this environment because package installation/network access was unavailable. They will run after installing `requirements.txt` in the project virtual environment.

## Before submission

1. Activate your project virtual environment.
2. Run `pip install -r requirements.txt`.
3. Run `pytest -ra` and confirm the FAISS persistence tests execute (not skip).
4. Run the Streamlit app and test one document upload, query, delete, and restart/reload cycle with your Gemini API key.
