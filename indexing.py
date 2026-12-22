"""
indexing.py

Embeddings + vector database (ChromaDB).

Run this file to (re)build the index from scratch:
    python indexing.py
    python indexing.py --max-chars 500 --overlap-chars 100     (experiments)

The collection is deleted and recreated at every run, so no old chunk
can remain in the database after you change the chunking settings.
"""

import argparse
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer

from chunking import (
    DEFAULT_MAX_CHARS,
    DEFAULT_OVERLAP_CHARS,
    load_documents,
    split_documents,
)

BASE_DIR = Path(__file__).resolve().parent

MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"
COLLECTION_NAME = "rag_documents"
DB_PATH = BASE_DIR / "chroma_db"

_model = None
_client = None


# ============================================================
# 1. MODEL / DATABASE ACCESS (loaded once, on first use)
# ============================================================


def get_model():
    global _model
    if _model is None:
        _model = SentenceTransformer(MODEL_NAME)
    return _model


def get_client():
    global _client
    if _client is None:
        _client = chromadb.PersistentClient(path=str(DB_PATH))
    return _client


def get_collection():
    return get_client().get_or_create_collection(
        name=COLLECTION_NAME, metadata={"hnsw:space": "cosine"}
    )


def reset_collection():
    """Delete the collection (if it exists) and create an empty one."""

    try:
        get_client().delete_collection(COLLECTION_NAME)
    except Exception:
        pass

    return get_collection()


# ============================================================
# 2. EMBEDDINGS
# ============================================================


def build_embedding_text(chunk):
    """
    Text that is embedded for a chunk.

    The document title and the section are added in front of the passage,
    so that a short chunk like "La date limite est le 15 septembre."
    still carries its topic. The stored text (shown to the user and given
    to the LLM) stays the original passage.
    """

    metadata = chunk["metadata"]

    header = " > ".join(
        part
        for part in (metadata.get("titre", ""), metadata.get("section", ""))
        if part
    )

    if header:
        return f"{header}\n{chunk['page_content']}"

    return chunk["page_content"]


def generate_embeddings(chunks):
    """Return the chunks with an added "embedding" field."""

    if not chunks:
        print("No chunks available for embedding.")
        return []

    texts = [build_embedding_text(chunk) for chunk in chunks]

    vectors = get_model().encode(texts, convert_to_numpy=True, show_progress_bar=True)

    return [
        {
            "page_content": chunk["page_content"],
            "metadata": chunk["metadata"],
            "embedding": vector,
        }
        for chunk, vector in zip(chunks, vectors)
    ]


# ============================================================
# 3. STORAGE
# ============================================================


def store_embeddings(embedded_chunks):
    """Store the chunks in a fresh, empty collection."""

    if not embedded_chunks:
        print("No chunks to store.")
        return 0

    collection = reset_collection()

    ids = []
    documents = []
    metadatas = []
    embeddings = []

    for chunk in embedded_chunks:

        metadata = chunk["metadata"]

        ids.append(f"{metadata['document_id']}_{metadata['chunk_index']}")
        documents.append(chunk["page_content"])
        metadatas.append(metadata)
        embeddings.append(chunk["embedding"].tolist())

    collection.upsert(
        ids=ids, documents=documents, metadatas=metadatas, embeddings=embeddings
    )

    print(f"Successfully stored {len(ids)} chunks.")

    return len(ids)


# ============================================================
# 4. FULL INDEXING PIPELINE
# ============================================================


def build_index(max_chars=DEFAULT_MAX_CHARS, overlap_chars=DEFAULT_OVERLAP_CHARS):

    print("\n========== DOCUMENT LOADING ==========")

    documents = load_documents()
    print("Number of loaded documents:", len(documents))

    if not documents:
        raise SystemExit("No documents found. Check corpus/metadata.csv.")

    print("\n========== CHUNKING ==========")

    chunks = split_documents(documents, max_chars, overlap_chars)
    lengths = [len(chunk["page_content"]) for chunk in chunks]

    print(f"Settings: max_chars={max_chars}, overlap_chars={overlap_chars}")
    print("Number of chunks:", len(chunks))
    print(
        f"Length min/mean/max: {min(lengths)} / "
        f"{sum(lengths) // len(lengths)} / {max(lengths)}"
    )
    print("Chunks above max_chars:", sum(1 for n in lengths if n > max_chars))

    per_document = {}
    for chunk in chunks:
        key = chunk["metadata"].get("fichier", "?")
        per_document[key] = per_document.get(key, 0) + 1

    for name, count in per_document.items():
        print(f"  {name}: {count} chunks")

    print("\nSample chunks (read them: does each one make sense alone?):")
    step = max(1, len(chunks) // 6)
    for chunk in chunks[::step][:6]:
        meta = chunk["metadata"]
        print(
            f"\n--- {meta.get('fichier')} | {meta['section']} ({len(chunk['page_content'])} chars)"
        )
        print(chunk["page_content"])

    print("\n========== EMBEDDINGS ==========")

    embedded_chunks = generate_embeddings(chunks)

    print("\n========== VECTOR DATABASE ==========")

    store_embeddings(embedded_chunks)

    print("Total chunks in database:", get_collection().count())
    print("\n========== INDEXING COMPLETED ==========")


if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Build the vector index.")
    parser.add_argument("--max-chars", type=int, default=DEFAULT_MAX_CHARS)
    parser.add_argument("--overlap-chars", type=int, default=DEFAULT_OVERLAP_CHARS)
    args = parser.parse_args()

    build_index(args.max_chars, args.overlap_chars)
