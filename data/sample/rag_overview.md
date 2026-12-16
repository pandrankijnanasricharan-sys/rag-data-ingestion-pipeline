# Retrieval-Augmented Generation (RAG)

Retrieval-Augmented Generation combines information retrieval with a language model.
Instead of relying only on information stored in model parameters, a RAG system first
searches a knowledge collection and then supplies relevant passages to the language model.

## Ingestion pipeline

A typical ingestion pipeline loads documents, extracts text, cleans it, splits it into
chunks, creates vector embeddings, and stores the vectors with source metadata. Metadata
such as document name and page number makes it possible to cite the original source.

## Chunking strategies

Fixed-size chunking divides text into windows of a chosen character or token length.
It is easy to implement, but may split a sentence or paragraph.

Recursive chunking attempts to split at natural boundaries such as paragraphs, lines,
sentences, and words before falling back to smaller pieces.

Sentence-based chunking groups complete sentences until a target size is reached. It
preserves sentence boundaries, although a long sentence may need to be split.

Semantic chunking compares embeddings of neighbouring sentence windows. Large changes
in semantic similarity can indicate a topic boundary. This can produce chunks that better
match changes in meaning, but it requires extra embedding calls.

## Retrieval and generation

Dense retrieval compares query embeddings with stored document embeddings. Sparse retrieval
such as BM25 matches important terms. Hybrid retrieval combines both kinds of evidence.
Reciprocal Rank Fusion (RRF) combines rankings, while weighted fusion combines normalized
scores using a configurable balance.

The language model should answer from retrieved context and state when the documents do
not contain enough information. Source citations help readers verify the answer.
