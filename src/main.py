import os
import bm25s

from contextlib import asynccontextmanager
from fastapi import FastAPI

from configs.config import (
    CHROMADB_PATH,
    CHUNK_IDS_PATH, 
    INDEX_PATH,
    GROUND_TRUTH_PATH
    )
from embedder.embedding import EmbeddingManager

from retrieval.semantic_retrieve import SemanticSearchRetrieval
from retrieval.vectorstore import VectorStore
from utils.helper_utils import (
    get_chunk_ids,
    get_ground_truth
    )

from routers import search


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not os.path.isdir(CHROMADB_PATH):
        raise RuntimeError("ChromaDB vectorstore does not exist.")

    if not os.path.isdir(INDEX_PATH):
        raise RuntimeError("BM25 index directory does not exist.")

    app.state.embedding_model = EmbeddingManager()
    app.state.vectorstore_db = VectorStore(
        vectorstore_name="ChromaDB_VectorStore",
        persistent_directory=CHROMADB_PATH,
    )

    app.state.chunk_metadata, _ = get_chunk_ids(CHUNK_IDS_PATH)

    
    app.state.ground_truth = get_ground_truth(GROUND_TRUTH_PATH)

    if not app.state.ground_truth: 
        print("[WARNING] Ground truth json dataset will be needed to run evaluation API endpoint")
    

    app.state.query_retrieve = SemanticSearchRetrieval(
        vectorstore=app.state.vectorstore_db,
        embedding_model=app.state.embedding_model,
    )
    app.state.bm25_retriever = bm25s.BM25.load(INDEX_PATH)

    print("Application initialized successfully.")

    yield

    app.state.embedding_model = None
    app.state.vectorstore_db = None
    app.state.query_retrieve = None
    app.state.bm25_retriever = None
    app.state.chunk_metadata = None
    app.state.ground_truth = None


app = FastAPI(lifespan=lifespan)

app.include_router(
    search.router,
    prefix="/search system", 
    tags=["RAG search system V1 vs V2"]
    )

