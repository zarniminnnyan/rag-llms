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
CHROMADB_PATH="../VectorStore/Chromadb"
INDEX_PATH="../BM25/BM25_INDEX"
CHUNK_IDS_PATH="../CHUNKS_ID/CHUNK_IDs"
PARENT_CHUNKS_PATH="../PARENT_CHUNKS"
GROUND_TRUTH_PATH="../GROUND_TRUTH"

#Write pdf/docs names here. Use '' to align with metadata
FILE_TYPES={
    "book":['48 laws of power.pdf'],
    "faq": ['core faq.pdf'],
    "technical_post": ['chunking strategies.pdf']
    }