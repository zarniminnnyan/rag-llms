import os
import bm25s

from observe import setup_tracing
# Initialize Phoenix tracing before importing RAG components
tracer_provider = setup_tracing()

# ---------------- Imports ----------------

from contextlib import asynccontextmanager
from fastapi import FastAPI

from configs.config import (
    V1_CHROMADB_PATH,
    V1_BM25_PATH,
    V1_CHUNK_IDS_PATH,

    V2_CHROMADB_PATH,
    V2_CHUNK_IDS_PATH,
    V2_BM25_PATH,

    GROUND_TRUTH_PATH,
)

from embedder.embedding import EmbeddingManager

from retrieval.semantic_retrieve import SemanticSearchRetrieval
from retrieval.vectorstore import VectorStore

from utils.helper_utils import (
    get_chunk_ids,
    get_ground_truth,
)

from routers import search


# ---------------- Application Lifespan ----------------

@asynccontextmanager
async def lifespan(app: FastAPI):

    # Validate directories
    required_paths = [
        V1_CHROMADB_PATH,
        V1_BM25_PATH,

        V2_CHROMADB_PATH,
        V2_BM25_PATH,
    ]

    for path in required_paths:
        if not os.path.isdir(path):
            raise RuntimeError(f"Required directory does not exist: {path}")

    # Initialize embedding model
    app.state.embedding_model = EmbeddingManager()

    # ---------------- V1 ----------------

    app.state.vectorstore_db_v1 = VectorStore(
        vectorstore_name="ChromaDB_VectorStore",
        persistent_directory=V1_CHROMADB_PATH,
    )

    app.state.query_retrieve_v1 = SemanticSearchRetrieval(
        vectorstore=app.state.vectorstore_db_v1,
        embedding_model=app.state.embedding_model,
        rag_version=1,
    )

    app.state.bm25_retriever_v1 = bm25s.BM25.load(
        V1_BM25_PATH
    )

    app.state.chunk_metadata_v1, _ = get_chunk_ids(
        V1_CHUNK_IDS_PATH
    )

    # ---------------- V2 ----------------

    app.state.vectorstore_db_v2 = VectorStore(
        vectorstore_name="ChromaDB_VectorStore",
        persistent_directory=V2_CHROMADB_PATH,
    )

    app.state.query_retrieve_v2 = SemanticSearchRetrieval(
        vectorstore=app.state.vectorstore_db_v2,
        embedding_model=app.state.embedding_model,
        rag_version=2,
    )

    app.state.bm25_retriever_v2 = bm25s.BM25.load(
        V2_BM25_PATH
    )

    app.state.chunk_metadata_v2, _ = get_chunk_ids(
        V2_CHUNK_IDS_PATH
    )

    # ---------------- Shared Resources ----------------

    app.state.ground_truth = get_ground_truth(
        GROUND_TRUTH_PATH
    )

    if not app.state.ground_truth:
        print(
            "[WARNING] Ground truth dataset is required "
            "for the evaluation API endpoint."
        )

    print("V1 and V2 retrieval systems initialized successfully.")

    yield

    # ---------------- Cleanup ----------------

    app.state.embedding_model = None
    app.state.vectorstore_db_v1 = None
    app.state.vectorstore_db_v2 = None
    app.state.query_retrieve_v1 = None
    app.state.query_retrieve_v2 = None

    print("Application resources released.")


# ---------------- FastAPI Application ----------------

app = FastAPI(lifespan=lifespan)

app.include_router(
    search.router,
    prefix="/search-system",
    tags=["RAG Search System V1 vs V2"],
)