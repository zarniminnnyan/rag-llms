# RAG Search System

A FastAPI-based retrieval-augmented generation project for comparing two document RAG pipelines:

- **V1:** LangChain chunking strategies selected by document type
- **V2:** Docling OCR and hybrid document chunking

The API supports semantic, BM25, reciprocal-rank-fusion, reranked, and LLM-generated answers, plus retrieval and RAGAS evaluation.

## Architecture

```mermaid
flowchart LR
    D[PDF / Image documents] --> V1[V1: LangChain chunking]
    D --> V2[V2: Docling OCR + hybrid chunking]

    V1 --> C1[Chunk metadata]
    V2 --> C2[Chunk metadata]

    C1 --> E1[BGE embeddings]
    C2 --> E2[BGE embeddings]

    E1 --> DB1[(ChromaDB + BM25)]
    E2 --> DB2[(ChromaDB + BM25)]

    Q[User query] --> QR[OpenAI query rewriting]
    QR --> S[Semantic retrieval]
    QR --> B[BM25 retrieval]
    DB1 --> S
    DB1 --> B
    DB2 --> S
    DB2 --> B

    S --> RRF[RRF merge]
    B --> RRF
    RRF --> RR[Cohere reranking]
    RR --> G[OpenAI answer generation]
    G --> A[FastAPI response]

    Q --> EV[Retrieval metrics / RAGAS]
```

## Retrieval Versions

| Version | Ingestion | Chunking |
| --- | --- | --- |
| `v1` | PDF loader | Recursive, fixed-size, semantic, or hierarchical by file type |
| `v2` | Docling OCR | OCR-aware hybrid chunking with table and document context |

Both versions use BGE embeddings, persistent ChromaDB indexes, BM25 indexes, and parent-chunk deduplication where applicable.

## API

Start the server and open Swagger UI at `http://localhost:8000/docs`.

| Endpoint | Purpose |
| --- | --- |
| `POST /search-system/semantic search` | Vector similarity retrieval |
| `POST /search-system/bm25 search` | Sparse keyword retrieval |
| `POST /search-system/rrf-hybrid search` | Merge BM25 and semantic rankings |
| `POST /search-system/rerank search` | Hybrid retrieval followed by Cohere reranking |
| `POST /search-system/llm/generate` | Reranked RAG answer generation |
| `POST /search-system/metrics evaluation` | Hit, precision, recall, F1, MRR, MAP, and NDCG |
| `POST /search-system/llm-as-judge ragas evaluation` | RAGAS faithfulness and answer relevancy |

Example request:

```bash
curl -X POST "http://localhost:8000/search-system/rrf-hybrid search" \
  -H "Content-Type: application/json" \
  -d '{"query":"What time is breakfast?","version":"v2","top_k":5}'
```

Request bodies use Pydantic models in `src/schemas/validator.py`. Reranking and RAGAS endpoints add `rerank_top_k`.

## Setup

1. Create a virtual environment and install the required packages:

```bash
python -m venv .venv
source .venv/bin/activate
pip install fastapi uvicorn python-dotenv bm25s chromadb sentence-transformers openai cohere \
  langchain-core langchain-openai langchain-text-splitters langchain-experimental langchain-opendataloader-pdf ragas \
  docling docling-core transformers imagehash
```

The repository does not currently include a pinned dependency or lock file.

2. Create `.env` in the repository root:

```dotenv
OPENAI_API_KEY=your-openai-key
COHERE_API_KEY=your-cohere-key
```

3. Place source documents in a local directory and build one or both indexes.

```bash
cd src

# BM25 index
python scripts/ingest.py --V 1 --build bm25 --doc_path /path/to/documents

# ChromaDB index
python scripts/ingest.py --V 1 --build chromadb --doc_path /path/to/documents

# V2 can be selected with --V 2
```

4. Run the API:

```bash
cd src
uvicorn main:app --reload
```

The application expects the generated ChromaDB, BM25, chunk metadata, and optional ground-truth directories alongside the repository root, as configured in `src/configs/config.py`.

## Evaluation

Place a `ground_truth.json` file in the directory configured by `GROUND_TRUTH_PATH`. Each entry should provide:

```json
{
  "query": "Example question",
  "relevant_chunks": ["chunk_1", "chunk_2"]
}
```

Use the metrics and RAGAS endpoints to compare V1 and V2 with the same query and reranking settings.
