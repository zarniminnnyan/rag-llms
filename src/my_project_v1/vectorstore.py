from typing import Dict,Any 
import numpy as np 
import chromadb
import os 

class VectorStore:
  def __init__(
      self,vectorstore_name:str,
      persistent_directory:str
      ):
    self.vectorstore_name=vectorstore_name
    self.persistent_directory=persistent_directory
    self.vetorstore_client=None
    self.vectorstore=None
    self._initialize_vectorstore()

  def _initialize_vectorstore(self):
    """Initialize VectorStore"""
    try:
       os.makedirs(self.persistent_directory,exist_ok=True)
       self.vectorstore_client=chromadb.PersistentClient(
           path=self.persistent_directory
       )

       #Get or create vectorStore
       self.vectorstore=self.vectorstore_client.get_or_create_collection(
           name=self.vectorstore_name,
           metadata={"description": "Pdf documents embeddings"}
       )

       if self.vectorstore:
        print(f"{self.vectorstore_name} initialized ........\n\n")

    except Exception as e:
      raise ValueError(f"Failed to initialize VectorStore as {e}")

  def add_documents(
      self,
      chunked_documents:list[Dict[str,Any]],
      chunk_ids:list[str],
      embeddings:np.array
      ):

      """ Add the chunked document texts (Langchain objects before chunking), embeddings,ids and metadatas pairs into the VectorStore """
      if not chunked_documents:
        raise ValueError("No documents to add")

      if len(chunked_documents) != len(embeddings):
        raise ValueError("Number of documents and embeddings must be the same")

      try:
        documents_text=[]
        metadata_list=[]
        embedding_list=[]
        for i,(doc,embedding) in enumerate(zip(chunked_documents,embeddings)):
          #Add document text to the list
          documents_text.append(doc.page_content)

          #Add metadata
          metadata=dict(doc.metadata)
          metadata["context_len"]=len(doc.page_content)
          metadata["index"]=i+1
          metadata_list.append(metadata)
          #Add embeddings
          embedding_list.append(embedding.tolist())

        #Add the ids,documents_text,metadata_list,embedding_list to the VectorStore
        self.vectorstore.add(
            ids=chunk_ids,
            documents=documents_text,
            metadatas=metadata_list,
            embeddings=embedding_list
        )

        print(f"Added {len(chunked_documents)} to VectorStore....\n")
        print(f"Added {self.vectorstore.count()} counts in ChromaDB...\n")
      except Exception as e:
        raise ValueError(f"Failed to add data in VectorStore as {e}")
