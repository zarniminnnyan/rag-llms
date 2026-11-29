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


CHROMADB_PATH = os.getenv("CHROMADB_PATH", str(PROJECT_ROOT / "VectorStore" / "Chromadb"))
INDEX_PATH = os.getenv("INDEX_PATH", str(PROJECT_ROOT / "BM25" / "BM25_INDEX"))
CHUNK_IDS_PATH = os.getenv("CHUNK_IDS_PATH", str(PROJECT_ROOT / "CHUNKS_ID" / "CHUNK_IDs"))
MODEL_NAME = os.getenv("MODEL_NAME", "gpt-6-luna")
STREAM_PROMPT = os.getenv("STREAM_PROMPT", "")
CONTEXT_PROMPT = os.getenv("CONTEXT_PROMPT", "")
