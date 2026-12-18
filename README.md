# RAG Data Ingestion Pipeline — Multiple Chunking Strategies

A modular Retrieval-Augmented Generation (RAG) application built with **Gemini, FAISS, SQLite, BM25 and Streamlit**. It ingests documents, compares four chunking strategies, stores embeddings, retrieves relevant passages, and generates grounded answers with source citations.

## Features

- **Document ingestion:** PDF, DOCX, TXT and Markdown.
- **Preprocessing:** text extraction, whitespace cleanup and PDF page tracking.
- **Four chunking strategies:**
  - **Fixed-size:** character windows with overlap.
  - **Recursive:** prefers paragraph, line, sentence and word boundaries.
  - **Sentence-based:** groups complete sentences up to a target size.
  - **Semantic:** uses Gemini sentence-window embeddings and percentile distance breakpoints to identify topic changes.
- **Gemini embeddings:** separate task types for document retrieval, query retrieval and semantic similarity.
- **Persistent vector storage:** FAISS for vector search and SQLite for documents, chunks, metadata and embedding vectors.
- **Hybrid retrieval:** dense FAISS search + sparse BM25 search.
- **Fusion methods:** Reciprocal Rank Fusion (RRF) and weighted score fusion.
- **Grounded generation:** Gemini answers from retrieved context and uses inline source markers such as `[1]`.
- **Document management:** list and delete indexed documents, skip unchanged files using SHA-256, and replace changed files with the same name.
- **Two ways to use it:** Streamlit interface and command-line tools.
- **Offline unit tests:** chunking, document-loader, retrieval-tokenization and (when FAISS is installed) persistence tests run without a Gemini API key.
- **Storage resilience:** SQLite is the source of truth; FAISS indexes are checked against stored chunk IDs and rebuilt when missing, corrupted or out of sync.
- **Safer document management:** document names are validated against path traversal and control characters; uploaded display names are escaped rather than rendered as raw HTML.
- **Input validation:** embedding dimensions, finite vector values, hashes, search parameters and document sizes are checked before persistence or retrieval.
- **More efficient retrieval:** BM25 uses partial top-k selection rather than sorting the full corpus for every query.

## Architecture

```text
                         DOCUMENT INGESTION
 PDF / DOCX / TXT / MD
          |
          v
   Extract + clean text
          |
          v
  Select chunking strategy
  |       |        |       |
 Fixed  Recursive Sentence Semantic
                           |
                    Gemini semantic
                      embeddings
          |
          v
    Final text chunks
          |
          v
 Gemini document embeddings
          |
          +-------------------------+
          |                         |
          v                         v
     SQLite database          FAISS index
 (text, source, page,         (dense vectors)
  hash, raw vectors)                |
          |                         |
          +------------+------------+
                       |
                       v
                    QUERY
                       |
             User question
                /       \
               v         v
       Gemini query     BM25 sparse
        embedding        retrieval
               \         /
                \       /
              RRF / weighted
                  fusion
                    |
                Top-K chunks
                    |
                    v
             Gemini generation
                    |
                    v
          Answer + source citations
```

## Project structure

```text
RAG_Data_Ingestion_Pipeline/
├── app.py                    # Streamlit user interface
├── ingest.py                 # CLI document ingestion and management
├── query.py                  # CLI question answering and retrieval
├── requirements.txt
├── .env.example
├── .gitignore
├── pytest.ini
├── README.md
├── rag/
│   ├── __init__.py
│   ├── config.py              # Environment-based settings
│   ├── loaders.py             # PDF, DOCX, TXT and Markdown loaders
│   ├── chunking.py            # Four chunking strategies
│   ├── gemini_client.py       # Gemini embeddings, generation and retries
│   ├── store.py               # FAISS + SQLite persistence
│   ├── retrieval.py           # Dense, BM25 and fusion retrieval
│   └── pipeline.py            # Ingestion and RAG orchestration
├── data/
│   └── sample/
│       └── rag_overview.md    # Sample document for the demo
└── tests/
    ├── test_chunking.py
    └── test_loaders.py
```

The `data/index/` and `data/uploads/` folders are created automatically when the application runs. They are excluded from Git because they contain generated data.

## Requirements

- Python 3.10 or newer.
- A Gemini API key for actual embedding and answer generation.
- Internet connection when calling Gemini.
- Windows, macOS or Linux.

Create a Gemini API key in Google AI Studio: <https://aistudio.google.com/apikey>.

## Setup on Windows

Open Command Prompt or PowerShell in the project folder.

### 1. Create a virtual environment

```bat
py -m venv .venv
```

### 2. Activate it

Command Prompt:

```bat
.venv\Scripts\activate
```

PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bat
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Configure the Gemini API key

Command Prompt:

```bat
copy .env.example .env
```

Open `.env` and replace the placeholder:

```env
GEMINI_API_KEY=your_actual_api_key
GEMINI_EMBED_MODEL=gemini-embedding-001
GEMINI_GEN_MODEL=gemini-2.5-flash
EMBED_DIM=768
DATA_DIR=./data
```

**Keep `.env` private.** It is ignored by Git. Never commit an API key or paste it into source files.

## Run the Streamlit application

```bat
streamlit run app.py
```

Then open the local address shown in the terminal (normally `http://localhost:8501`).

### Suggested first run

1. Upload `data/sample/rag_overview.md` from the project folder.
2. Select a chunking strategy, for example **Fixed-size**.
3. Choose a target chunk size and overlap.
4. Click **Ingest**.
5. Repeat with another strategy if you want to compare chunk counts and resulting chunks.
6. Ask a question such as: `What is the difference between dense and sparse retrieval?`
7. Expand the source panel to inspect the retrieved passages and page information.

For PDF files, source page numbers are retained when the PDF text extractor can identify them. DOCX, TXT and Markdown sources are tracked by document name.

## Command-line usage

### Ingest a folder

```bat
python ingest.py data/sample --strategy semantic
```

### Ingest one or more files

```bat
python ingest.py notes.pdf handbook.docx --strategy recursive --chunk-size 1000 --overlap 150
```

### Choose a chunking strategy

```bat
python ingest.py notes.txt --strategy fixed --chunk-size 900 --overlap 120
python ingest.py notes.txt --strategy recursive --chunk-size 900 --overlap 120
python ingest.py notes.txt --strategy sentence --chunk-size 900
python ingest.py notes.txt --strategy semantic --percentile 90
```

### List or delete indexed documents

```bat
python ingest.py --list
python ingest.py --delete notes.txt
```

### Ask a question

```bat
python query.py "Explain semantic chunking."
```

### Tune retrieval

```bat
python query.py "What does BM25 do?" --top-k 5 --alpha 0.5 --fusion rrf
python query.py "What does BM25 do?" --top-k 5 --alpha 0.7 --fusion weighted
```

`alpha` controls the dense/sparse balance:

- `1.0`: dense vector retrieval only.
- `0.0`: BM25 keyword retrieval only.
- `0.5`: equal balance.

Skip answer generation and inspect retrieval only:

```bat
python query.py "Explain semantic chunking." --retrieve-only
```

## How the chunking strategies work

| Strategy | How it works | Main advantage | Trade-off |
|---|---|---|---|
| Fixed-size | Slices text into character windows with overlap | Simple and predictable | Can cut across sentence or paragraph boundaries |
| Recursive | Tries natural separators before smaller splits | Preserves structure better | Chunk lengths can vary |
| Sentence-based | Groups whole sentences up to a target size | Keeps sentence context intact | A single long sentence may need splitting |
| Semantic | Embeds sentence windows and splits at high cosine-distance breakpoints | Can follow topic changes | Uses additional embedding calls and API quota |

Semantic chunking settings:

- **Breakpoint percentile:** higher values generally create fewer boundaries and larger chunks; lower values create more boundaries.
- **Buffer size:** number of neighbouring sentences included in each sentence-window embedding.
- **Minimum / maximum chunk size:** post-processing limits for semantic chunks.
- **Sentence overlap:** optionally repeats a small number of previous sentences at the start of a new semantic chunk.

Fixed and recursive chunking use character overlap. Sentence-based chunking groups sentences without overlap.

## Retrieval and generation

1. The query is embedded with the Gemini retrieval-query task type.
2. FAISS returns dense vector matches.
3. BM25 ranks chunks by lexical relevance.
4. The selected fusion method combines the two ranked result sets.
5. The top-K passages are placed in the Gemini prompt.
6. The system prompt asks Gemini to use only the supplied context, cite supporting passages as `[1]`, `[2]`, and say when the documents do not contain the answer.

RRF combines ranks rather than raw scores. Weighted fusion normalizes the dense and BM25 scores and combines them using `alpha`.

## Persistence and duplicate handling

The default data directory is `data/`.

| File | Purpose |
|---|---|
| `data/index/chunks.db` | SQLite source of truth: documents, chunks, source metadata and embeddings |
| `data/index/faiss.index` | FAISS vector index |
| `data/uploads/` | Copies of files uploaded through the Streamlit interface |

The FAISS index can be rebuilt from the vectors stored in SQLite if its index file is missing or out of sync. Files are fingerprinted with SHA-256. An unchanged file with the same name is skipped; a changed file with the same name replaces its earlier indexed version.

Changing `EMBED_DIM` after indexing requires a fresh index. Either restore the original dimension or delete `data/index/` and ingest the documents again.

## Run tests

The unit tests cover all four chunking strategies, invalid strategy handling, semantic chunking with deterministic fake embeddings, and basic document loading. They do not call Gemini and do not require an API key.

```bat
pytest
```

If you want to run only chunking tests:

```bat
pytest tests/test_chunking.py
```

The tests are intentionally deterministic and do not depend on a live model response.

## Configuration

| Variable | Default | Description |
|---|---|---|
| `GEMINI_API_KEY` | Empty | Gemini API key |
| `GEMINI_EMBED_MODEL` | `gemini-embedding-001` | Embedding model |
| `GEMINI_GEN_MODEL` | `gemini-2.5-flash` | Text generation model |
| `EMBED_DIM` | `768` | Embedding dimension |
| `EMBED_BATCH_SIZE` | `32` | Texts per embedding request |
| `EMBED_MIN_INTERVAL` | `0.7` | Minimum delay between embedding batches |
| `DATA_DIR` | `./data` | Persistent storage directory |

Additional semantic chunking and retrieval defaults are in `rag/config.py`.

## Troubleshooting

| Problem | What to check |
|---|---|
| `GEMINI_API_KEY is missing` | Ensure `.env` exists and contains a valid key |
| `429 RESOURCE_EXHAUSTED` | API quota/rate limit may have been reached; wait before retrying or reduce document batch size |
| `404 model not found` | Check model availability in Google AI Studio and update `.env` |
| PDF produces no text | The PDF may be scanned; this text-based loader does not perform OCR |
| FAISS installation fails | Use a supported Python version (Python 3.10–3.12 is a practical choice) and retry in a fresh virtual environment |
| Existing index dimension mismatch | Restore the previous `EMBED_DIM` or remove `data/index/` and re-ingest |

## Limitations

- Gemini embedding and generation calls require a working API key and network access.
- Offline tests validate deterministic local components; they do not certify live Gemini API availability.
- Scanned PDFs need OCR before ingestion.
- Semantic chunking performs extra embedding requests, so it can consume more API quota than the other strategies.
- This is an educational project, not a production document-management or access-control system.
- Do not upload confidential or sensitive documents to an external model service unless you have permission and understand the provider's data handling terms.

## References

- Sir's internship repository: <https://github.com/list-tuple/Dec2026_Internship>
- Gemini API documentation: <https://ai.google.dev/gemini-api/docs>
- FAISS documentation: <https://github.com/facebookresearch/faiss>
- Streamlit documentation: <https://docs.streamlit.io/>
