
import os
import bm25s
import json

from langchain_core.documents import Document
from typing import Callable, Any

from configs.config import PARENT_CHUNKS_PATH_V1,PARENT_CHUNKS_PATH_V2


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
    rag_version:int,
    bm25_retriever: Callable,
    chunk_metadata: list[dict[str, Any]]
):
    # Tokenize query
    query_tokens = bm25s.tokenize(
        [query],
        stopwords="english",
        show_progress=False
    )

    # Retrieve more child chunks because duplicates
    # may be removed during parent-level deduplication.
    indices, scores = bm25_retriever.retrieve(
        query_tokens,
        k=min(len(chunk_metadata), top_k)
    )

    # Load parent chunks
    if rag_version==1:
        parent_chunk_path=f"{PARENT_CHUNKS_PATH_V1}"
    
    elif rag_version==2:
        parent_chunk_path=f"{PARENT_CHUNKS_PATH_V2}"

    parent_chunks_file = os.path.join(
        parent_chunk_path,
        "parent_chunks.json"
    )

    loaded_parent_chunk = {}

    if os.path.isfile(parent_chunks_file):
        with open(parent_chunks_file, "r", encoding="utf-8") as f:
            loaded_parent_chunk = json.load(f)

    # Deduplicate parent chunks
    unique_parents = {}

    for doc_idx, score in zip(indices[0], scores[0]):

        metadata = chunk_metadata[int(doc_idx)]
        parent_id = metadata.get("parent_id")

        # Use parent_id for hierarchical chunks.
        # Fall back to chunk_id for documents without parents.
        unique_id = parent_id or metadata.get("chunk_id")

        if unique_id is None:
            continue

        # Keep only the highest-scoring child for each parent
        if (
            unique_id not in unique_parents
            or float(score) > unique_parents[unique_id]["bm25_score"]
        ):

            parent_record = loaded_parent_chunk.get(parent_id)

            retrieved_document = (
                parent_record.get(
                    "content",
                    metadata.get("text", "")
                )
                if isinstance(parent_record, dict)
                else metadata.get("text", "")
            )

            unique_parents[unique_id] = {
                "document": retrieved_document,
                "bm25_score": float(score),
                "page": metadata.get("page"),
                "source": metadata.get("source"),
                "chunk_id": metadata.get("chunk_id"),
                "parent_id": parent_id,
            }

    # Sort by highest BM25 score
    results = sorted(
        unique_parents.values(),
        key=lambda x: x["bm25_score"],
        reverse=True
    )[:top_k]

    # Assign final ranks
    for rank, result in enumerate(results, start=1):
        result["rank"] = rank

    return results
