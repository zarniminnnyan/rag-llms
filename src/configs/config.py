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
V2_SCAN_BM25_PATH="../SCAN Bm25V2/SCAN Bm25v2.0_index"
V2_PDF_BM25_PATH="../PDF Bm25V2/PDF Bm25v2.0_index"

V2_SCAN_CHUNK_IDS_PATH="../Scan_Chunk_IDs_v2.0/Scan_Chunk_ids"
V2_PDF_CHUNK_IDS_PATH="../PDF_Chunk_IDs_v2.0/PDF_Chunk_ids"


PARENT_CHUNKS_PATH="../PARENT_CHUNKS"
GROUND_TRUTH_PATH="../GROUND_TRUTH"

#Write pdf/docs names here. Use '' to align with metadata
FILE_TYPES={
    "book":['48 laws of power.pdf'],
    "faq": ['core faq.pdf'],
    "technical_post": ['chunking strategies.pdf']
    }