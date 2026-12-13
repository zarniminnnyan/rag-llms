from sentence_transformers import SentenceTransformer

class EmbeddingManager:
 
  def __init__(
      self,
      model_name:str= "BAAI/bge-base-en-v1.5"):
    
    self.model_name=model_name
    self.model=None
    self._load_model()

  def _load_model(self):
    """Load the embedding model"""
    self.model=SentenceTransformer(self.model_name)
    print(f"Model embedding shape {self.model.get_embedding_dimension()}")

  def generate_embedding(self,text:list[str]):
    """Generate Embedding """
    if not self.model:
      raise ValueError("Failed Loading the model")
    #Convert text into embedding
    self.embedding=self.model.encode(text)
    return self.embedding

  

