
import os
import bm25s
import json

from langchain_core.documents import Document
from typing import Callable, Any

from configs.config import PARENT_CHUNKS_PATH


def build_bm25_index(
    chunks: list[Document],
    index_path: str
) -> None:
    """
    Build and save a BM25 index.
    """

    os.makedirs(index_path, exist_ok=True)

    # Extract text from documents
    corpus = [chunk.page_content for chunk in chunks]

    # Tokenize
    corpus_tokens = bm25s.tokenize(
        corpus,
        stopwords="english",
        show_progress=True,
    )

    print("Corpus tokenized successfully.")

    # Build index
    retriever = bm25s.BM25()
    retriever.index(corpus_tokens)

    print("BM25 index built successfully.")

    # Save index
    retriever.save(index_path)

    print(f"BM25 index saved to: {index_path}")


def bm25_retrieve(
    query: str,
    top_k: int,
    bm25_retriever: Callable,
    chunk_metadata: list[dict[str, Any]]
):
    # Tokenize query
    query_tokens = bm25s.tokenize(
        [query],
        stopwords="english",
        show_progress=False
    )

    # Search
    indices, scores = bm25_retriever.retrieve(
        query_tokens,
        k=top_k
    )

    # Load parent chunks
    parent_chunks_file = os.path.join(
        PARENT_CHUNKS_PATH,
        "parent_chunks.json"
    )

    loaded_parent_chunk = {}

    if os.path.isfile(parent_chunks_file):
        with open(parent_chunks_file, "r", encoding="utf-8") as f:
            loaded_parent_chunk = json.load(f)

    # Build BM25 results
    results = []

    for rank, (doc_idx, score) in enumerate(
        zip(indices[0], scores[0])
    ):

        metadata = chunk_metadata[int(doc_idx)]

        parent_id = metadata.get("parent_id")
        parent_record = loaded_parent_chunk.get(parent_id)

        retrieved_document = (
            parent_record.get("content", metadata.get("text", ""))
            if isinstance(parent_record, dict)
            else metadata.get("text", "")
        )

        results.append({
            "document": retrieved_document,
            "bm25_score": float(score),
            "page": metadata.get("page"),
            "source": metadata.get("source"),
            "chunk_id": metadata.get("chunk_id"),
            "parent_id": parent_id,
            "rank": rank + 1,
        })

    return results
