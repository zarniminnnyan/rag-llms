from typing import Dict,Any
from my_project_v1.vectorstore import VectorStore
from my_project_v1.embedding import EmbeddingManager


class SemanticSearchRetrieval:
  """ Semantic RAG Retrieval """

  def __init__(
      self, 
      vectorstore: VectorStore, 
      embedding_model: EmbeddingManager
        ):
    self.collection = vectorstore
    self.embedding_model = embedding_model

  def retrieve_query(self, 
                     query: str, 
                     top_k: int = 5, 
                     threshold: float = 0.2
                     ) -> list[Dict[str, Any]]:
    """ Retrieve the query from the VectorStore"""

    print(f"Retrieving query: {query}\n\n")
    print(
      f"Top K: {top_k}\n"
      f"with threshold score {threshold}\n\n"
      )

    all_results = []

    try:
      # convert query to embeddings
      self.embedding_query = self.embedding_model.generate_embedding([query]).tolist()
      # Retrieve Embeddings for query
      self.results = self.collection.vectorstore.query(
          query_embeddings=self.embedding_query,
          n_results=top_k,
          include=["documents", "metadatas", "distances"]
      )

      if self.results and self.results['documents'] and self.results["ids"]:
        print(f"Retrieved {len(self.results['documents'][0])} results")
        chunk_ids=self.results["ids"][0]
        documents = self.results['documents'][0]
        metadatas = self.results['metadatas'][0]
        distances = self.results['distances'][0]

        for i, (doc, metadata, distance,chunk_id) in enumerate(zip(documents, metadatas, distances,chunk_ids)):
          similarity_score = 1 - distance

          # Output query retrieval according to the distance base
          if similarity_score >= threshold:
            result = {
                "document": doc,
                "chunk_id":chunk_id,
                "source": metadata["source"],
                "page":metadata["page"],
                "distance": distance,
                "rank": i + 1
            }
            all_results.append(result)
        
      else:
        print(f"No results found for Query# {i+1}")

      return all_results

    except Exception as e:
      print(f"Failed to retrieve due to {e}")