# Design Decisions

- The implementation uses the Gemini + FAISS + SQLite architecture from the internship reference.
- Four chunkers are exposed through one dispatcher so the UI, CLI and tests call the same implementation.
- Semantic chunking uses sentence-window embeddings and cosine-distance percentile breakpoints; the other strategies do not need an embedding call until final chunk embeddings are generated.
- SQLite stores source text, document metadata and raw vectors so the FAISS index can be rebuilt.
- Dense FAISS and sparse BM25 results can be combined with RRF or weighted fusion.
- Unit tests use deterministic fake embeddings to keep chunking tests repeatable and independent of API quotas.
- API keys are read from environment configuration and are not stored in source code.
