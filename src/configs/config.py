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

PARENT_CHUNKS_PATH_V1="../PARENT_CHUNKS/v1"
PARENT_CHUNKS_PATH_V2="../PARENT_CHUNKS/v2"

GROUND_TRUTH_PATH="../GROUND_TRUTH"

# ---------------- Chunking Strategy Configuration ----------------
#
# IMPORTANT:
# - Do not rename the keys in STRATEGY_MAP or FILE_TYPES, as they are hardcoded.
# - Add PDF filenames to the appropriate lists to assign a chunking strategy.
# - PDFs not listed below will use recursive chunking by default.
# - The "complex_documents" category applies only to V2.


# V1: Map document types to their chunking strategies.
STRATEGY_MAP = {
    "book": "hierarchical",
    "faq": "fixed_size",
    "technical_post": "semantic"
}


# Assign PDF filenames to their corresponding document types.
FILE_TYPES = {
    "book": [
        'all three programs.pdf',
        'core faq.pdf',
        'Light & Sound therapies.pdf',
        'molecular.pdf', 
        'ozone sessions.pdf',
        'photonic program.pdf',
        'Rooms.pdf'
        ],  # Hierarchical chunking
    "faq": [
        ''
    ],  # Fixed-size chunking
    "technical_post": [''],  # Semantic chunking

    # V2 only: Scanned PDFs and PDFs containing tables.
    # Do not include standalone scanned images.
    "complex_documents": ['menu.pdf','program prices.pdf']
}