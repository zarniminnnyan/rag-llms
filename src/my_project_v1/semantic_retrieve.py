from typing import Dict, Any

from my_project_v1.embedding import EmbeddingManager
from my_project_v1.vectorstore import VectorStore


class SemanticSearchRetrieval:
    """Semantic RAG retrieval."""

    def __init__(self, vectorstore: VectorStore, embedding_model: EmbeddingManager):
        self.collection = vectorstore
        self.embedding_model = embedding_model

    def retrieve_query(
        self,
        query: str,
        top_k: int = 5,
        threshold: float = 0.2,
    ) -> list[Dict[str, Any]]:
        embedding_query = self.embedding_model.generate_embedding([query]).tolist()
        results = self.collection.vectorstore.query(
            query_embeddings=embedding_query,
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )

        if not results or not results.get("documents"):
            return []

        output = []
        ids = results["ids"][0]
        documents = results["documents"][0]
        metadatas = results["metadatas"][0]
        distances = results["distances"][0]

        for rank, (document, metadata, distance, chunk_id) in enumerate(
            zip(documents, metadatas, distances, ids), start=1
        ):
            similarity_score = 1 - distance
            if similarity_score >= threshold:
                output.append(
                    {
                        "document": document,
                        "chunk_id": chunk_id,
                        "source": metadata["source"],
                        "page": metadata["page"],
                        "distance": distance,
                        "rank": rank,
                    }
                )

        return output
