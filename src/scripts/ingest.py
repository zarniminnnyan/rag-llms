import argparse
import json
import os 

from rag_pipeline.v1.chunker_v1 import LangchainProcessor
from embedder.embedding import EmbeddingManager
from retrieval.vectorstore import VectorStore
from retrieval.bm25_search import build_bm25_index

from utils.helper_utils import (
    write_chunk_info,
    get_chunk_ids
    )
from configs.config import (
    CHUNK_IDS_PATH, 
    CHROMADB_PATH, 
    INDEX_PATH, 
    PARENT_CHUNKS_PATH
)


def configure_params():
    parser = argparse.ArgumentParser()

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


def collect_chunks(chunked_docs: dict):
    """Flatten chunks for indexing and collect parents for hierarchical docs."""

    all_chunks = []
    parent_store = {}

    for source, result in chunked_docs.items():
        if result["strategy"] == "hierarchical":
            parents, children = result["chunks"]
            all_chunks.extend(children)

            # Parents are not embedded; kept so children can map back to them
            for parent in parents:
                parent_store[parent.metadata["id"]] = {
                    "source": source,
                    "content": parent.page_content,
                }
        else:
            all_chunks.extend(result["chunks"])

    return all_chunks, parent_store


def documents_processor(
        build_search: str, 
        chunk_size: int, 
        overlap_size: int
        ):

    langchain_processor = LangchainProcessor(
        chunk_size=chunk_size,
        overlap_size=overlap_size
    )

    documents_list = langchain_processor.load_documents(
        doc_directory="../docs/pdf",
        file_type="pdf"
    )

    chunked_docs = langchain_processor.split_documents(documents_list)
    all_chunks, parent_store = collect_chunks(chunked_docs)

    if parent_store and build_search=="chromadb":
        print("written the parent id ....\n")

        os.makedirs(
            PARENT_CHUNKS_PATH,
            exist_ok=True
            )
        
        with open(os.path.join(PARENT_CHUNKS_PATH,"parent_chunks.json"), "w", encoding="utf-8") as f:
            json.dump(parent_store, f, ensure_ascii=False, indent=4)
        print(f"Parent chunks saved to {PARENT_CHUNKS_PATH}\n")

    # Always rewrite so the ids match the chunks built in this run
    write_chunk_info(
        chunks=all_chunks,
        chunk_ids_path=CHUNK_IDS_PATH
        )
    print(f"Chunk ids written to {CHUNK_IDS_PATH}\n")

    if build_search == "bm25":
        print("Building BM25 Index...")
        build_bm25_index(chunks=all_chunks, index_path=INDEX_PATH)

    elif build_search == "chromadb":
        chunk_metadata, _ = get_chunk_ids(CHUNK_IDS_PATH)
        chunk_ids_collection = [chunk["chunk_id"] for chunk in chunk_metadata]

        if len(chunk_ids_collection) != len(all_chunks):
            raise ValueError(
                f"{len(chunk_ids_collection)} ids for {len(all_chunks)} chunks"
            )

        print("Building ChromaDB Vector Store...")
        embedding_model = EmbeddingManager()
        vectorstore_db = VectorStore(
            vectorstore_name="ChromaDB_VectorStore",
            persistent_directory=CHROMADB_PATH
        )

        texts = [doc.page_content for doc in all_chunks]
        embeddings = embedding_model.generate_embedding(texts)

        vectorstore_db.add_documents(
            all_chunks,
            chunk_ids_collection,
            embeddings
        )


if __name__ == "__main__":
    args = configure_params()
    documents_processor(
        build_search=args.build,
        chunk_size=args.chunk_size,
        overlap_size=args.overlap_size
    )