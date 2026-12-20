
import argparse
from embedder.embedding import EmbeddingManager
from retrieval.vectorstore import VectorStore
from retrieval.bm25_search import build_bm25_index

from utils.helper_utils import (
    write_chunk_info,
    get_chunk_ids,
    documents_processor
            )

from configs.config import (
    V1_CHROMADB_PATH,
    V1_BM25_PATH,
    V1_CHUNK_IDS_PATH,

    V2_CHROMADB_PATH,
    V2_BM25_PATH,
    V2_CHUNK_IDS_PATH
    )


class DocumentIngestor:

    def __init__(
        self,
        build_search: str,
        chunk_size: int,
        overlap_size: int,
        rag_version: int,
        doc_path: str
         ):
        """ Class to Ingest the data by BM25 or Chroma DB"""
        self.build_search = build_search
        self.chunk_size = chunk_size
        self.overlap_size = overlap_size
        self.rag_version = rag_version
        self.doc_path = doc_path

    

    def build_index(self):
        """Build BM25 index """
        chunks_to_store=documents_processor(
            rag_version=self.rag_version,
            doc_path=self.doc_path,
            build_search=self.build_search,
            chunk_size=self.chunk_size,
            overlap_size=self.overlap_size
        )

        chunk_path=V1_CHUNK_IDS_PATH
        chunk_index=V1_BM25_PATH
        chromadb_path=V1_CHROMADB_PATH
        
        #Paths Compatability for V1 and V2 test
        if self.rag_version==2: 
            chunk_path=V2_CHUNK_IDS_PATH
            chunk_index=V2_BM25_PATH
            chromadb_path=V2_CHROMADB_PATH
        


        write_chunk_info(
            chunks=chunks_to_store,
            chunk_ids_path=chunk_path
            )

        print(
            f"Chunk IDs written to {chunk_path} "
            f"for RAG version {self.rag_version}"
        )

        if self.build_search == "bm25":

            print("Building BM25 Index...")
            
            build_bm25_index(
                chunks=chunks_to_store,
                index_path=chunk_index
            )

        elif self.build_search == "chromadb":
            """Build Chroma DB"""

            chunk_metadata, _ = get_chunk_ids(chunk_path)

            chunk_ids_collection = [
                chunk["chunk_id"]
                for chunk in chunk_metadata
            ]

            if len(chunk_ids_collection) != len(chunks_to_store):
                raise ValueError(
                    f"{len(chunk_ids_collection)} IDs for "
                    f"{len(chunks_to_store)} chunks"
                )

            print("Building ChromaDB Vector Store...")

            embedding_model = EmbeddingManager()

            vectorstore_db = VectorStore(
                vectorstore_name="ChromaDB_VectorStore",
                persistent_directory=chromadb_path
            )

            texts = [
                doc.page_content
                for doc in chunks_to_store
            ]
            #Apply the embedding to the text
            embeddings = embedding_model.generate_embedding(texts)

            vectorstore_db.add_documents(
                chunks_to_store,
                chunk_ids_collection,
                embeddings
            )


def configure_params():
    """ Arguments Configurations """
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--V",
        type=int,
        choices=[1, 2],
        required=True,
        help="Choose version"
    )

    parser.add_argument(
        "--doc_path",
        type=str,
        required=True,
        help="Choose document path"
    )

    parser.add_argument(
        "--build",
        type=str,
        choices=["bm25", "chromadb"],
        required=True,
        help="Build the BM25 index or ChromaDB VectorStore"
    )

    parser.add_argument(
        "--chunk_size",
        type=int,
        default=512,
        help="Chunk size for BM25 or ChromaDB VectorStore"
    )

    parser.add_argument(
        "--overlap_size",
        type=int,
        default=100,
        help="Overlap size for BM25 or ChromaDB VectorStore"
    )

    return parser.parse_args()


if __name__ == "__main__":

    args = configure_params()

    ingestor = DocumentIngestor(
        build_search=args.build,
        chunk_size=args.chunk_size,
        overlap_size=args.overlap_size,
        rag_version=args.V,
        doc_path=args.doc_path
    )

    ingestor.build_index()
