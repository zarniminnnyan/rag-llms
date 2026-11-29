from my_project_v1.langchain import LangchainProcessor
from my_project_v1.embedding import EmbeddingManager
from my_project_v1.vectorstore import VectorStore
from my_project_v1.bm25_search import build_bm25_index

from utils.helper_utils import write_chunk_info,get_chunk_ids
from configs.config import CHUNK_IDS_PATH,CHROMADB_PATH,INDEX_PATH

import argparse
import os 


def configure_params():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--build",
        type=str,
        choices=["bm25","chromadb"],
        help="Build the BM25 index or ChromaDB VectorStore"
        )
    
    parser.add_argument(
        "--chunk_size",
        type=int,
        help="Chunk Size for BM25 or ChromaDB VectorStore"
        )
    parser.add_argument(
            "--overlap_size",
            type=int,
            help="Overlap Size for BM25 or ChromaDB VectorStore"
            )
    
    args = parser.parse_args()

    return args 


args=configure_params()

langchain_processor = LangchainProcessor(
    chunk_size=args.chunk_size,
    overlap_size=args.overlap_size
)

embedding_model = EmbeddingManager()

vectorstore_db = VectorStore(
    vectorstore_name="ChromaDB_VectorStore",
    persistent_directory=CHROMADB_PATH
)


def documents_processor(build_search:str):

    documents_list = langchain_processor.load_documents(
        doc_directory="../docs/pdf",
        file_type="pdf"
    )

    chunked_docs = langchain_processor.split_documents(
        documents_list
    )
    #write chunk ids in json
    try:
        if not os.path.exists(CHUNK_IDS_PATH):
            write_chunk_info(
                chunks=chunked_docs,
                chunk_ids_path=CHUNK_IDS_PATH
            )
        
            print("--------Chunk ids-------------------------------------\n\n")
            print("chunk ids has been written in json\n")

        else: 
            print(f"chunk ids exists. Check it to {CHUNK_IDS_PATH}\n\n")
            print("-----------------------index and vectorstore ----------------- \n")

    except Exception as e: 
        print(f"Could not write chunk ids in json file as {e}")

    if build_search=="bm25":
              
            print("Building BM25 Index...")
            build_bm25_index(
                chunks=chunked_docs,
                index_path=INDEX_PATH
                )

    elif build_search=="chromadb":

        chunk_metadata,_=get_chunk_ids(CHUNK_IDS_PATH)
        print("extracting chunk ids in list\n")
        chunk_ids_collection=[chunk_id["chunk_id"] for chunk_id in chunk_metadata]
    
        print("Building ChromaDB Vector Store...")
        texts = [
                doc.page_content
                for doc in chunked_docs
                ]

        embeddings = embedding_model.generate_embedding(
                texts
            )

        vectorstore_db.add_documents(
                chunked_docs,
                chunk_ids_collection,
                embeddings
            )
    else: 
        print(
            "Cannot build the Index or vectorstore.It's required to use the commands.\n"
            "Please choose commands below:\n\n"
            "--build chromadb for creating Chroma DB VectorStore\n"
            "--build bm25 for building BM25 index\n\n"
            )

if __name__ == "__main__":
    documents_processor(build_search=args.build)
