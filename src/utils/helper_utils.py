from langchain_core.documents import Document

from rag_pipeline.v1.chunker_v1 import LangchainProcessor
from rag_pipeline.v2.chunker_v2 import V2Chunker
from configs.config import PARENT_CHUNKS_PATH_V1,PARENT_CHUNKS_PATH_V2

import json 
import os 



def collect_chunks(chunked_docs: dict):
    """Helper function for seperating parent and child chunks in hierarchical docs and collection of chunks"""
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




def save_parent_chunks(parent_store:dict,rag_version:int):
    
    """ Helper function for saving parent chunks if hierachical chunking method"""

    if rag_version==1:
        parent_chunk_path=f"{PARENT_CHUNKS_PATH_V1}"

    elif rag_version==2:
        parent_chunk_path=f"{PARENT_CHUNKS_PATH_V2}"
 

    
    os.makedirs(
            parent_chunk_path,
            exist_ok=True
        )

    with open(
         os.path.join(
              parent_chunk_path,
              "parent_chunks.json"
              ),
         "w",
         encoding="utf-8"
         ) as f:

            json.dump(
                parent_store,
                f,
                ensure_ascii=False,
                indent=4
            )
            print(f"Parent chunks saved to {parent_chunk_path}")



def documents_processor(
    rag_version: int,
    doc_path: str,
    chunk_size: int = 512,
    overlap_size: int = 100
):
    """Process documents using the selected RAG version."""

    if rag_version not in (1, 2):
        raise ValueError("Unsupported RAG version")

    langchain_processor = LangchainProcessor(
        chunk_size=chunk_size,
        overlap_size=overlap_size
    )

    # V1: Standard PDF processing
    if rag_version == 1:
        documents_list = langchain_processor.load_documents(
            doc_directory=doc_path,
            file_type="pdf"
        )

        chunked_docs = langchain_processor.split_documents(documents_list)

        all_chunks,parent_store = collect_chunks(chunked_docs)

    # V2: Advanced document processing
    else:
        v2_chunker = V2Chunker()

        # HybridChunker: complex documents
        hybrid_chunks = v2_chunker.chunk_documents(
            doc_path
        )

        #Recursive chunker: remaining documents
        documents_list = langchain_processor.load_documents(
            doc_directory=doc_path,
            file_type="pdf"
                    )

        recursive_chunks = langchain_processor.split_documents(
            documents_list
        )

        recs_chunks,parent_store=collect_chunks(recursive_chunks)

        # Combine both
        all_chunks = hybrid_chunks + recs_chunks

    if parent_store:
        save_parent_chunks(
            parent_store,
            rag_version=rag_version
            )

    return all_chunks


def chunks_filter_for_testset(
    chunks: list[Document],
    min_words: int,
) -> list[Document]:
    """Filter low-information and duplicate chunks for RAGAS testset generation."""

    filtered_chunks = []
    seen = set()

    for chunk in chunks:
        if not isinstance(chunk, Document):
            continue

        content = chunk.page_content

        if not isinstance(content, str) or not content.strip():
            continue

        content = content.strip()
        words = content.split()

        # Skip chunks with insufficient words
        if len(words) < min_words:
            continue

        # Skip chunks without meaningful alphanumeric content
        if not any(char.isalpha() for char in content):
             continue
        
        # Skip duplicate chunks
        normalized = " ".join(content.lower().split())

        if normalized in seen:
            continue

        seen.add(normalized)

        filtered_chunks.append(chunk)

    return filtered_chunks


def write_chunk_info(
    chunks: list[Document],
    chunk_ids_path: str
) -> None:
    """
    Save chunk metadata information to JSON files
    without overwriting existing files.
    """

    os.makedirs(chunk_ids_path, exist_ok=True)

    output_file = os.path.join(
        chunk_ids_path, "chunk_ids_file.json"
    )

    hybrid_file = os.path.join(
        chunk_ids_path, "hybrid_file.json"
    )

    # Prevent overwriting existing metadata
    if os.path.exists(output_file) and os.path.exists(hybrid_file):
        print("Chunk metadata already exists. Skipping...")
        return

    hybrid_info = {
        f"chunk_{idx}": {
            "chunk_id": f"chunk_{idx}",
            "parent_id": chunk.metadata.get("parent_id"),
            "source": chunk.metadata.get("source"),
            "page": chunk.metadata.get("page"),
            "text": chunk.page_content
        }
        for idx, chunk in enumerate(chunks)
    }

    chunk_info = [
        {
            "chunk_id": f"chunk_{idx}",
            "parent_id": chunk.metadata.get("parent_id"),
            "source": chunk.metadata.get("source"),
            "page": chunk.metadata.get("page"),
            "text": chunk.page_content
        }
        for idx, chunk in enumerate(chunks)
    ]

    if not os.path.exists(output_file):
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(chunk_info, f, indent=4)

    if not os.path.exists(hybrid_file):
        with open(hybrid_file, "w", encoding="utf-8") as f:
            json.dump(hybrid_info, f, indent=4)

    print("Chunk metadata saved successfully.")




def get_chunk_ids(CHUNK_PATH:str):
     # Load Chunk ids
        try:
            if not os.path.isdir(CHUNK_PATH):
                raise FileNotFoundError("Chunk IDs directory does not exist")

            # for bm25 retrieval
            with open(
                os.path.join(CHUNK_PATH, "chunk_ids_file.json"),
                "r",
                encoding="utf-8"
            ) as f:
                chunk_metadata = json.load(f)

            #for rrf retrieval
            with open(
                  os.path.join(CHUNK_PATH, "hybrid_file.json"),
                  "r",
                  encoding="utf-8"
                  ) as f1:
                 chunk_hybrid_metadata = json.load(f1)
    
            print("loaded chunk ids successfully ...\n")
    
        except (FileNotFoundError, json.JSONDecodeError) as e:
            raise RuntimeError(
                f"file doesn't exist or corrupted. check your files: {e}"
            ) from e 

        return chunk_metadata,chunk_hybrid_metadata




def get_ground_truth(GROUND_TRUTH_PATH:str):
     # Load ground truth
        if os.path.isdir(GROUND_TRUTH_PATH):

            # for ground truth validation
            with open(
                os.path.join(GROUND_TRUTH_PATH, "ground_truth.json"),
                "r",
                encoding="utf-8"
            ) as f:
                ground_truth_metadata = json.load(f)
    
            print("loaded ground truth successfully ...\n")
            return ground_truth_metadata

        else: 
             return None 

