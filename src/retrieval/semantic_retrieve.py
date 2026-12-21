
from typing import Dict, Any
import os
import json

from embedder.embedding import EmbeddingManager
from retrieval.vectorstore import VectorStore
from configs.config import PARENT_CHUNKS_PATH_V1,PARENT_CHUNKS_PATH_V2


class SemanticSearchRetrieval:
    """Semantic search retrieval with parent-child chunk retrieval."""

    def __init__(
        self,
        vectorstore: VectorStore,
        embedding_model: EmbeddingManager,
        rag_version:int
    ):
        self.collection = vectorstore
        self.embedding_model = embedding_model

        # Load parent chunks once during initialization
        if rag_version==1:
            parent_chunk_path=f"{PARENT_CHUNKS_PATH_V1}"
        
        elif rag_version==2:
            parent_chunk_path=f"{PARENT_CHUNKS_PATH_V2}"

        parent_chunks_file = os.path.join(
            parent_chunk_path,
            "parent_chunks.json"
        )

        self.parent_chunks = {}

        if os.path.isfile(parent_chunks_file):
            with open(parent_chunks_file, "r", encoding="utf-8") as f:
                self.parent_chunks = json.load(f)

    def retrieve_query(
        self,
        query: str,
        top_k: int = 5,
        threshold: float = 0.2,
    ) -> list[Dict[str, Any]]:
        
        # Add the BGE query instruction prefix before encoding.
        # This helps the model understand that the input is a search query
        # and typically improves retrieval quality.

        query_for_embedding = (
            f"Represent this sentence for searching relevant passages: {query}"
            )
        
        # Generate query embedding for semantic search 
        embedding_query = self.embedding_model.generate_embedding(
            [query_for_embedding]
            ).tolist()

        # Perform semantic search
        results = self.collection.vectorstore.query(
            query_embeddings=embedding_query,
            n_results=top_k,
            include=[
                "documents",
                "metadatas",
                "distances"
            ],
        )

        if not results or not results.get("documents") or not results["documents"][0]:
            return []

        output = []
        unique_parents = set()

        ids = results["ids"][0]
        documents = results["documents"][0]
        metadatas = results["metadatas"][0]
        distances = results["distances"][0]

        for _ , (document, metadata, distance, chunk_id) in enumerate(
            zip(documents, metadatas, distances, ids),
            start=1
        ):

            # Convert cosine distance into similarity score
            similarity_score = 1 - distance

            # Apply similarity threshold
            if similarity_score < threshold:
                continue

            # Retrieve parent chunk
            parent_id = metadata.get("parent_id")

            # Prevent duplicate parent IDs
            unique_id = parent_id or chunk_id

            if unique_id in unique_parents:
                continue

            unique_parents.add(unique_id)

            parent_record = self.parent_chunks.get(parent_id)

            # Use parent content when available
            # Otherwise, fall back to the retrieved child document
            retrieved_document = (
                parent_record.get("content", document)
                if isinstance(parent_record, dict)
                else document
            )

            output.append({
                "document": retrieved_document,
                "chunk_id": chunk_id,
                "parent_id": parent_id,
                "source": metadata.get("source"),
                "page": metadata.get("page"),
                "distance": distance,
                "similarity_score": similarity_score,
                "rank": len(output) + 1,
            })

        return output
