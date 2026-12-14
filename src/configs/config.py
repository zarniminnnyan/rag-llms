import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")


def require_env(name: str) -> str:
    value = os.getenv(name)
    if not value:
        raise RuntimeError(
            f"Missing required environment variable: {name}. "
            "Set it in the environment or in the repository-root .env file."
        )
    return value


MODEL_NAME="gpt-6-luna"

#V1 PATHS
V1_CHROMADB_PATH="../VectorStore_v1.0/Chromadb"
V1_BM25_PATH="../Bm25V1/Bm25v1.0_index"
V1_CHUNK_IDS_PATH="../Chunk_IDs_v1.0/Chunk_ids"

#V2 PATHS
V2_CHROMADB_PATH="../VectorStore_v2.0/Chromadb"
V2_BM25_PATH="../Bm25V2/Bm25v2.0_index"
V2_CHUNK_IDS_PATH="../Chunk_IDs_v2.0/Chunk_ids"

# -----Parent chunks and Ground truth path ----------------

PARENT_CHUNKS_PATH="../PARENT_CHUNKS"
GROUND_TRUTH_PATH="../GROUND_TRUTH"


# ------- V1 Chunking strategies Configuration--------------------

""" Add pdf name to apply your desired chunking strategies to that specific documents"""
""" If not added in the below lists, the recursive strategy will be applied to those documents"""

FILE_TYPES={
    "book":[''], # Hierachical Chunking
    "faq": ['message.pdf','photonic program.pdf','molecular.pdf','core faq.pdf'], # Fixed-size Chunking
    "technical_post": ['Rooms.pdf'] #Semantic Chunking
    }