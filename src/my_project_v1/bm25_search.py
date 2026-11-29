import os
import bm25s

from langchain_core.documents import Document
from typing import Callable,Any


def build_bm25_index(
    chunks: list[Document],
    index_path: str
) ->None:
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
            query:str,
            top_k:int,
            bm25_retriever:Callable,
            chunk_metadata:list[dict[str,Any]]
            ):
    # Tokenize query
        query_tokens = bm25s.tokenize(
            [query],
            stopwords="english",
            show_progress=False
        )
    
        # Search
        indices, scores =bm25_retriever.retrieve(
            query_tokens,
            k=top_k
        )
    
        # BM25 results
        results = [
            {
                "document": chunk_metadata[doc_idx]["text"],
                "bm25_score": float(score),
                "page": chunk_metadata[doc_idx]["page"],
                "source": chunk_metadata[doc_idx]["source"],
                "chunk_id": chunk_metadata[doc_idx]["chunk_id"],
                "rank": rank + 1,
            }
            for rank, (doc_idx, score) in enumerate(
                zip(indices[0], scores[0])
            )
        ]

        return results