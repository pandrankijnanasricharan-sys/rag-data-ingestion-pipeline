# Short Project Demonstration

1. Start the app with `streamlit run app.py`.
2. Upload `data/sample/rag_overview.md`.
3. Ingest it once with Fixed-size chunking and show the successful chunk count.
4. If demonstrating a second strategy, use a different output filename or delete the first indexed document before re-ingesting, because document replacement is keyed by filename.
5. Show the document list and explain that SQLite stores source text/metadata while FAISS stores the vector-search index.
6. Ask: `How does semantic chunking differ from fixed-size chunking?`
7. Expand the source panel and show the retrieved passages and source markers.
8. Briefly explain that hybrid retrieval combines dense vector similarity with BM25 keyword matching.

Important: Gemini calls require a valid API key in `.env`. Do not display or share the key during the demonstration.
