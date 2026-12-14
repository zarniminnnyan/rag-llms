from langchain_core.documents import Document
import json 
import os 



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

