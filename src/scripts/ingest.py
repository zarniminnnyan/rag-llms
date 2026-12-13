
import argparse
import json
import os

from rag_pipeline.v1.chunker_v1 import LangchainProcessor
from rag_pipeline.v2.chunker_v2 import V2Chunker

from embedder.embedding import EmbeddingManager
from retrieval.vectorstore import VectorStore
from retrieval.bm25_search import build_bm25_index

from utils.helper_utils import (
    write_chunk_info,
    get_chunk_ids
)

from configs.config import (
    V1_CHROMADB_PATH,
    V1_BM25_PATH,
    V1_CHUNK_IDS_PATH,
    V2_SCAN_BM25_PATH,
    V2_PDF_BM25_PATH,
    V2_CHROMADB_PATH,
    V2_SCAN_CHUNK_IDS_PATH,
    V2_PDF_CHUNK_IDS_PATH,
    PARENT_CHUNKS_PATH
)


class DocumentIngestor:

    def __init__(
        self,
        build_search: str,
        chunk_size: int,
        overlap_size: int,
        rag_version: int,
        doc_path: str,
        doc_type: str
    ):
        """ Class to Ingest the data by BM25 or Chroma DB"""
        self.build_search = build_search
        self.chunk_size = chunk_size
        self.overlap_size = overlap_size
        self.rag_version = rag_version
        self.doc_path = doc_path
        self.doc_type = doc_type

        self.chunks_to_store = []
        self.parent_store = {}

    @staticmethod
    def collect_chunks(chunked_docs: dict):
        """Flatten chunks and collect parents for hierarchical docs."""

        all_chunks = []
        parent_store = {}

        for source, result in chunked_docs.items():

            if result["strategy"] == "hierarchical":
                parents, children = result["chunks"]

                all_chunks.extend(children)

                for parent in parents:
                    parent_store[parent.metadata["id"]] = {
                        "source": source,
                        "content": parent.page_content
                    }

            else:
                all_chunks.extend(result["chunks"])

        return all_chunks, parent_store

    def documents_processor(self):
        """Process documents using the selected RAG version."""
        
        if self.rag_version == 1:

            langchain_processor = LangchainProcessor(
                chunk_size=self.chunk_size,
                overlap_size=self.overlap_size
            )

            documents_list = langchain_processor.load_documents(
                doc_directory=self.doc_path,
                file_type=self.doc_type
            )

            chunked_docs = langchain_processor.split_documents(
                documents_list
            )

            self.chunks_to_store, self.parent_store = (
                self.collect_chunks(chunked_docs)
            )

            if self.parent_store and self.build_search == "chromadb":
                self._save_parent_chunks()

        elif self.rag_version == 2:

            v2_chunker = V2Chunker()

            self.chunks_to_store = v2_chunker.chunk_documents(
                self.doc_path,
                self.doc_type
                )

        else:
            raise ValueError("Unsupported RAG version")

        return self.chunks_to_store

    def _save_parent_chunks(self):
        """ Save parent chunks if hierachical chunking method"""
        os.makedirs(
            PARENT_CHUNKS_PATH,
            exist_ok=True
        )

        with open(
            os.path.join(PARENT_CHUNKS_PATH, "parent_chunks.json"),
            "w",
            encoding="utf-8"
        ) as f:

            json.dump(
                self.parent_store,
                f,
                ensure_ascii=False,
                indent=4
            )

        print(f"Parent chunks saved to {PARENT_CHUNKS_PATH}")

    def build_index(self,doc_type:str):
        """Build BM25 index """
        self.documents_processor()

        chunk_path=V1_CHUNK_IDS_PATH
        chunk_index=V1_BM25_PATH
        chromadb_path=V1_CHROMADB_PATH
        
        #Paths Compatability for V1 and V2 test
        if self.rag_version==2 and doc_type=="pdf": 
            chunk_path=V2_PDF_CHUNK_IDS_PATH
            chunk_index=V2_PDF_BM25_PATH
            chromadb_path=V2_CHROMADB_PATH

        if self.rag_version == 2 and doc_type.lower() in ("jpg", "jpeg", "png"):
            chunk_path=V2_SCAN_CHUNK_IDS_PATH
            chunk_index=V2_SCAN_BM25_PATH
            chromadb_path=V2_CHROMADB_PATH
        


        write_chunk_info(
            chunks=self.chunks_to_store,
            chunk_ids_path=chunk_path,
            doc_type=doc_type
        )

        print(
            f"Chunk IDs written to {chunk_path} "
            f"for RAG version {self.rag_version}"
        )

        if self.build_search == "bm25":

            print("Building BM25 Index...")
            
            build_bm25_index(
                chunks=self.chunks_to_store,
                index_path=chunk_index
            )

        elif self.build_search == "chromadb":
            """Build Chroma DB"""

            chunk_metadata, _ = get_chunk_ids(chunk_path)

            chunk_ids_collection = [
                chunk["chunk_id"]
                for chunk in chunk_metadata
            ]

            if len(chunk_ids_collection) != len(self.chunks_to_store):
                raise ValueError(
                    f"{len(chunk_ids_collection)} IDs for "
                    f"{len(self.chunks_to_store)} chunks"
                )

            print("Building ChromaDB Vector Store...")

            embedding_model = EmbeddingManager()

            vectorstore_db = VectorStore(
                vectorstore_name="ChromaDB_VectorStore",
                persistent_directory=chromadb_path
            )

            texts = [
                doc.page_content
                for doc in self.chunks_to_store
            ]
            #Apply the embedding to the text
            embeddings = embedding_model.generate_embedding(texts)

            vectorstore_db.add_documents(
                self.chunks_to_store,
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
        "--doc_type",
        type=str,
        choices=["pdf", "png", "jpg"],
        required=True,
        help="Choose document type"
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
        default=1000,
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
        doc_path=args.doc_path,
        doc_type=args.doc_type
    )

    ingestor.build_index(doc_type=args.doc_type)
