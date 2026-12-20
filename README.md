# RAG LLMs

<div align="center">

**A production-oriented document retrieval and RAG API for comparing two modern retrieval pipelines.**

</div>

## Overview

**RAG LLMs** is a FastAPI application that compares two document retrieval pipelines:

- **V1** — LangChain document loading and configurable chunking strategies.
- **V2** — Docling OCR, table structure extraction, document hierarchy, and Hybrid Chunking.

Both versions provide semantic search, BM25 keyword search, reciprocal rank fusion, Cohere reranking, grounded answer generation, and retrieval evaluation through one API.

## Key Features

- Two-version architecture for controlled V1 versus V2 retrieval experiments
- Adaptive V1 chunking:
  - Recursive character chunking
  - Fixed-size character chunking
  - Semantic chunking
  - Hierarchical parent/child chunking
- Docling-powered V2 processing for PDFs, PNG, JPG, and JPEG files
- RapidOCR support with table structure extraction and document-context preservation
- BGE Base English embeddings for dense vector retrieval
- Persistent ChromaDB vector stores
- BM25 sparse retrieval
- Reciprocal Rank Fusion for hybrid candidate merging
- Cohere reranking for final result relevance
- OpenAI-powered query rewriting and context-grounded answer generation
- Retrieval metrics: Hit Rate, Precision, Recall, F1, MRR, MAP, and NDCG
- RAGAS evaluation for faithfulness and answer relevancy

## 🛠️ Tech Stack

[![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![LangChain](https://img.shields.io/badge/LangChain-1C3C3C?style=for-the-badge&logo=langchain&logoColor=white)](https://www.langchain.com/)
[![Docling](https://img.shields.io/badge/Docling-0B5FFF?style=for-the-badge&logo=docling&logoColor=white)](https://docling-project.github.io/docling/)
[![Sentence_Transformers](https://img.shields.io/badge/Sentence_Transformers-4B8BBE?style=for-the-badge&logo=huggingface&logoColor=white)](https://www.sbert.net/)
[![ChromaDB](https://img.shields.io/badge/ChromaDB-FF6F00?style=for-the-badge&logo=database&logoColor=white)](https://www.trychroma.com/)
[![BM25S](https://img.shields.io/badge/BM25S-333333?style=for-the-badge&logo=search&logoColor=white)](https://github.com/xhluca/bm25s)
[![OpenAI](https://img.shields.io/badge/OpenAI-412991?style=for-the-badge&logo=openai&logoColor=white)](https://platform.openai.com/)
[![Cohere](https://img.shields.io/badge/Cohere-39594D?style=for-the-badge&logo=cohere&logoColor=white)](https://cohere.com/)
[![RAGAS](https://img.shields.io/badge/RAGAS-7C3AED?style=for-the-badge&logo=databricks&logoColor=white)](https://docs.ragas.io/)

| Category | Technology |
| --- | --- |
| API | FastAPI, Uvicorn, Pydantic |
| Document Loading | LangChain OpenDataLoader PDF Loader |
| Chunking | LangChain Text Splitters, LangChain Experimental Semantic Chunker, Docling Hybrid Chunker |
| OCR and Tables | Docling, RapidOCR, ONNX Runtime |
| Embeddings | Sentence Transformers, `BAAI/bge-base-en-v1.5` |
| Dense Retrieval | ChromaDB |
| Sparse Retrieval | BM25S |
| Fusion | Reciprocal Rank Fusion |
| Reranking | Cohere `rerank-v4.0-fast` |
| Generation | OpenAI Responses API |
| Evaluation | RAGAS, custom retrieval metrics |

## System Architecture

```text
Documents
   |
   +-- V1: LangChain loading -> adaptive chunking
   |                         -> BGE embeddings -> ChromaDB
   |                         -> BM25 index
   |
   +-- V2: Docling OCR + V1 -> hierarchy-aware hybrid chunking for scanned pdfs, images and tables 
                              + V1 chunking strategies for wall of text
                              
                             -> BGE embeddings -> ChromaDB
                             -> BM25 index

Query -> OpenAI query rewrite
             |
             +-> Semantic retrieval -+
             +-> BM25 retrieval ----+
                                       |
                                       v
                              Reciprocal Rank Fusion
                                       |
                                       v
                                  Cohere rerank
                                       |
                         +-------------+-------------+
                         v                           v
                  Grounded LLM answer       Retrieval / RAGAS metrics
                         |
                         v
                     API response
```

## Retrieval Pipelines

### V1: LangChain Pipeline

V1 loads PDF files and applies a strategy based on the file name classification configured in `src/configs/config.py`.

| Category | Strategy | Behavior |
| --- | --- | --- |
| `book` | Hierarchical | Creates parent chunks and smaller child chunks, preserving parent-child relationships |
| `faq` | Fixed-size | Splits text into fixed-size character chunks |
| `technical_post` | Semantic | Uses embedding similarity to detect semantic boundaries |
| Unclassified PDF | Recursive | Uses recursive separators with configurable size and overlap |

Hierarchical retrieval is deduplicated by `parent_id`, so multiple matching child chunks can resolve to the same parent context.

### V2: Docling Pipeline

V2 uses Docling to convert selected scanned PDFs and images into structured documents. It enables:

- Forced full-page OCR
- Table structure recognition
- Markdown table serialization
- Document hierarchy and heading context
- Contextual Hybrid Chunking
- Page-number metadata
- Picture extraction utilities

In `FILE_TYPES["complex_documents"]`, add PDF filenames that should use the V2 hybrid pipeline. Standalone PNG, JPG, and JPEG files are supported by the image converter.

## API Endpoints

The API is served under `/search-system`.

| Method | Endpoint | Description |
| --- | --- | --- |
| `POST` | `/search-system/semantic search` | Dense semantic retrieval |
| `POST` | `/search-system/bm25 search` | Sparse BM25 retrieval |
| `POST` | `/search-system/rrf-hybrid search` | Semantic + BM25 Reciprocal Rank Fusion |
| `POST` | `/search-system/rerank search` | Hybrid retrieval followed by Cohere reranking |
| `POST` | `/search-system/llm/generate` | Reranked retrieval with a grounded LLM answer |
| `POST` | `/search-system/metrics evaluation` | Batch retrieval metric evaluation |
| `POST` | `/search-system/llm-as-judge ragas evaluation` | Grounded answer generation with RAGAS scoring |

### Request Models

**Semantic, BM25, and RRF**

```json
{
  "query": "What time is breakfast?",
  "version": "v2",
  "top_k": 5
}
```

**Reranking and Generation**

```json
{
  "query": "What time is breakfast?",
  "version": "v2",
  "top_k": 10,
  "rerank_top_k": 5
}
```

`version` must be exactly `v1` or `v2`.

### Example Request

```bash
curl -X POST "http://localhost:8000/search-system/rrf-hybrid search" \
  -H "Content-Type: application/json" \
  -d '{
    "query": "What time is breakfast?",
    "version": "v2",
    "top_k": 5
  }'
```

Interactive API documentation is available at:

- Swagger UI: `http://localhost:8000/docs`
- ReDoc: `http://localhost:8000/redoc`

## Project Structure

```text
rag-llms/
├── src/
│   ├── configs/
│   │   └── config.py
│   ├── embedder/
│   │   └── embedding.py
│   ├── evaluation/
│   │   ├── ragas_metrics.py
│   │   └── retrieval_metrics.py
│   ├── generation/
│   │   └── llms.py
│   ├── rag_pipeline/
│   │   ├── v1/
│   │   │   └── chunker_v1.py
│   │   └── v2/
│   │       ├── chunker_v2.py
│   │       └── docling_ocr.py
│   ├── retrieval/
│   │   ├── bm25_search.py
│   │   ├── reranker.py
│   │   ├── rrf_hybrid.py
│   │   ├── semantic_retrieve.py
│   │   └── vectorstore.py
│   ├── routers/
│   │   └── search.py
│   ├── schemas/
│   │   └── validator.py
│   ├── scripts/
│   │   ├── extract_images.py
│   │   ├── generate_testset.py
│   │   └── ingest.py
│   └── main.py
└── README.md
```

## Installation

### 1. Create a Virtual Environment

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

### 2. Install Dependencies

The repository does not currently include a dependency manifest or lock file. Install the packages used by the application:

```bash
pip install \
  fastapi uvicorn python-dotenv pydantic \
  bm25s chromadb sentence-transformers \
  openai cohere ragas \
  langchain-core langchain-openai langchain-text-splitters \
  langchain-experimental langchain-opendataloader-pdf \
  docling docling-core transformers imagehash
```

### 3. Configure API Keys

Create `.env` in the repository root:

```dotenv
OPENAI_API_KEY=your-openai-api-key
COHERE_API_KEY=your-cohere-api-key
```

Both environment variables are required during module initialization. OpenAI is used for rewriting, answer generation, RAGAS, and testset generation. Cohere is used for reranking.

## Data and Index Configuration

The default relative storage paths are configured in `src/configs/config.py`.

```text
../VectorStore_v1.0/Chromadb
../Bm25V1/Bm25v1.0_index
../Chunk_IDs_v1.0/Chunk_ids

../VectorStore_v2.0/Chromadb
../Bm25V2/Bm25v2.0_index
../Chunk_IDs_v2.0/Chunk_ids

../PARENT_CHUNKS
../GROUND_TRUTH
```

The FastAPI startup process requires the V1 and V2 ChromaDB directories and BM25 indexes to exist before the server is ready. The application also loads chunk metadata for both versions and optional ground-truth data for evaluation.

## Document Ingestion

Place source documents in a local directory, then run the ingestion script from the `src` directory.

### Build a V1 BM25 Index

```bash
cd src
python scripts/ingest.py \
  --V 1 \
  --build bm25 \
  --doc_path /absolute/path/to/documents
```

### Build a V1 ChromaDB Index

```bash
python scripts/ingest.py \
  --V 1 \
  --build chromadb \
  --doc_path /absolute/path/to/documents
```

### Build a V2 BM25 Index

```bash
python scripts/ingest.py \
  --V 2 \
  --build bm25 \
  --doc_path /absolute/path/to/documents
```

### Build a V2 ChromaDB Index

```bash
python scripts/ingest.py \
  --V 2 \
  --build chromadb \
  --doc_path /absolute/path/to/documents
```

Optional chunking arguments:

```bash
--chunk_size 512
--overlap_size 100
```

For V1, chunking behavior is controlled by the `FILE_TYPES` and `STRATEGY_MAP` mappings in `src/configs/config.py`. For V2, PDF files listed under `complex_documents` use OCR and Hybrid Chunking.

## Run the API

Start the server from the `src` directory:

```bash
cd src
uvicorn main:app --reload
```

The application listens on `http://localhost:8000` by default.

## Evaluation

Create `ground_truth.json` under the configured `GROUND_TRUTH_PATH`, for example `../GROUND_TRUTH/ground_truth.json`.

```json
[
  {
    "query": "What time is breakfast?",
    "relevant_chunks": ["chunk_1", "chunk_2"]
  }
]
```

Call the metrics endpoint with a reranking depth:

```bash
curl -X POST "http://localhost:8000/search-system/metrics evaluation" \
  -H "Content-Type: application/json" \
  -d '{
    "version": "v2",
    "top_k": 10,
    "rerank_top_k": 5
  }'
```

The metrics endpoint evaluates every ground-truth query and reports:

- Hit Rate
- Precision
- Recall
- F1
- MRR
- MAP
- NDCG

Use the RAGAS endpoint to evaluate one generated answer for:

- Faithfulness
- Answer Relevancy

## RAGAS Testset Generation

Generate synthetic test data from processed document chunks:

```bash
cd src
python scripts/generate_testset.py \
  --V 2 \
  --doc_path /absolute/path/to/documents \
  --testset_path /absolute/path/to/output \
  --testset_size 10 \
  --chunk_size 512 \
  --overlap_size 100 \
  --min_words 50
```

The generator creates `knowledge_graph.json` and `testset.jsonl` in the selected output directory.

## Extract Embedded Images

The V2 processor can extract and save deduplicated document images:

```bash
cd src
python -c "
from rag_pipeline.v2.docling_ocr import V2DocumentProcessor

processor = V2DocumentProcessor()
processor.save_extracted_images(
    docs_path='/absolute/path/to/documents',
    image_saved_path='/absolute/path/to/output',
)
"
```
