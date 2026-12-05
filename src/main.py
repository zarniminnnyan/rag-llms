import asyncio
import json
import os
from contextlib import asynccontextmanager
from typing import Any

import bm25s
from fastapi import FastAPI, Request

from configs.config import CHROMADB_PATH, CHUNK_IDS_PATH, INDEX_PATH, MODEL_NAME,GROUND_TRUTH_PATH
from my_project_v1.bm25_search import bm25_retrieve
from my_project_v1.embedding import EmbeddingManager
from my_project_v1.evaluate import (
    AP_at_k,
    f1_at_k,
    hit_rate_at_k,
    mrr_at_k,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)
from my_project_v1.llms import generate
from my_project_v1.pydantic import (
    EvaluationRequest,
    QueryRequest,
    QueryResponse,
    ReRankRequest,
)
from my_project_v1.ragas_eval import ragas_answer_relevancy, ragas_faithfulness
from my_project_v1.reranker import rerank_with_cohere
from my_project_v1.rrf_hybrid import reciprocal_rank_fusion
from my_project_v1.semantic_retrieve import SemanticSearchRetrieval
from my_project_v1.vectorstore import VectorStore
from utils.helper_utils import get_chunk_ids, get_ground_truth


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


async def retrieve_hybrid_candidates(
    request: Request,
    query: str,
    top_k: int,
) -> list[list[dict[str, Any]]]:
    bm25_results = bm25_retrieve(
        query=query,
        top_k=top_k,
        bm25_retriever=request.app.state.bm25_retriever,
        chunk_metadata=request.app.state.chunk_metadata,
    )

    semantic_results = request.app.state.query_retrieve.retrieve_query(
        query,
        top_k=top_k,
    )

    return [bm25_results, semantic_results]


async def retrieve_reranked_results(
    request: Request,
    query: str,
    top_k: int,
    rerank_top_k: int,
):
    rankings = await retrieve_hybrid_candidates(
        request=request,
        query=query,
        top_k=top_k,
    )

    return await rerank_with_cohere(
        query=query,
        rankings=rankings,
        k=rerank_top_k,
    )


async def generate_ndcg_relevance(
    results: list[dict[str, Any]],
    query: str,
    k: int,
):
    prompt = f"""
Rate each document's relevance to the query.

Documents: {results}

Scores:
3 = Highly relevant
2 = Relevant
1 = Partially relevant
0 = Irrelevant

Judge semantic relevance, not keywords or retrieval rank.
Preserve document order and return exactly {k} scores.

Return ONLY JSON:
{{"relevance_scores": [0, 3, 1, 2]}}
"""

    relevance_scores = await generate(
        model_name=MODEL_NAME,
        prompt=prompt,
        query=query,
    )

    if isinstance(relevance_scores, str):
        relevance_scores = json.loads(relevance_scores)

    return relevance_scores


def build_context_prompt(context: list[dict[str, Any]]) -> str:
    return f"""
You are an AI smart assistant which answers the query of user based on the returned context below.
Answer the query by relying on the provided context precisely.
Don't provide external knowledge outside the context.
If you don't know the answer, you say so. 
The conversation flow must be friendly.
Use 200 words of answer for one query.
Use different output each time for the same query.

Context:
{context}
"""

async def query_processor(query:str) -> str:
    query_prompt= f""" 
        Rewrite the user's query for retrieval.

        Instructions:
        - Correct spelling and grammar mistakes.
        - Preserve the exact meaning, intent, and scope of the original query.
        - Keep important keywords from the original query.
        - Do not infer missing context or assume what the user might be referring to.
        - Add a small number of highly relevant synonyms, alternative terms, abbreviations, or domain-specific terminology.
        - Favor terms likely to appear in documents.
        - Avoid adding unrelated concepts or excessive wording.
        - Produce a single retrieval-optimized query.
        - Return only the rewritten query.

        Examples:

        Query: what is attension in transformers
        Output: attention mechanism in transformers, self-attention, transformer neural networks

        Query: dont outshine the master
        Output: never outshine the master, Law 1 from The 48 Laws of Power, authority and power dynamics

        Query: heart attack symptoms
        Output: heart attack symptoms, myocardial infarction signs, chest pain, cardiac emergency symptoms

        Query: funny space movie
        Output: funny space movie, comedy science fiction film, humorous space adventure
    """

    processed_query=await generate(MODEL_NAME,prompt=query_prompt,query=query)
    return processed_query



async def generate_context_answer(
        query: str, 
        context: list[dict[str, Any]]
        ):
    return await generate(
        model_name=MODEL_NAME,
        prompt=build_context_prompt(context),
        query=query,
    )

@app.post("/retrieve/semantic", response_model=QueryResponse)
async def semantic_retrieve(
    request: Request,
    query_request: QueryRequest
    ):
    
    rewritten_query=await query_processor(query=query_request.query)
    results = request.app.state.query_retrieve.retrieve_query(
        rewritten_query,
        top_k=query_request.top_k,
    )

    return QueryResponse(
        query=query_request.query, 
        results={
            "rewritten-query":rewritten_query,
            "results":results
            }
            )


@app.post("/retrieve/bm25", response_model=QueryResponse)
async def bm25_query_retrieval(
    request: Request,
    query_request: QueryRequest
      ):
    rewritten_query=await query_processor(query=query_request.query)
    results = bm25_retrieve(
        query=rewritten_query,
        top_k=query_request.top_k,
        bm25_retriever=request.app.state.bm25_retriever,
        chunk_metadata=request.app.state.chunk_metadata,
    )

    return QueryResponse(
        query=query_request.query, 
        results={
            "rewritten-query":rewritten_query,
            "results":results
            }
            )


@app.post("/retrieve/rrf-hybrid", response_model=QueryResponse)
async def rrf_hybrid_search(request: Request, query_request: QueryRequest):

    rewritten_query=await query_processor(query=query_request.query)
    rankings = await retrieve_hybrid_candidates(
        request=request,
        query=rewritten_query,
        top_k=query_request.top_k,
    )
    results = reciprocal_rank_fusion(rankings=rankings)

    return QueryResponse(
        query=query_request.query, 
        results={
            "rewritten-query":rewritten_query,
            "results":results
            }
            )


@app.post("/retrieve/rerank", response_model=QueryResponse)
async def rerank_search(request: Request, query_request: ReRankRequest):

    rewritten_query=await query_processor(query=query_request.query)
    results = await retrieve_reranked_results(
        request=request,
        query=rewritten_query,
        top_k=query_request.top_k,
        rerank_top_k=query_request.rerank_top_k,
    )

    return QueryResponse(
        query=query_request.query, 
        results={
            "rewritten-query":rewritten_query,
            "results":results
            }
              )


@app.post("/reranker/evaluation", response_model=QueryResponse)
async def evaluate(request: Request, query_request: EvaluationRequest):
    metrics = []
    average_precisions = []
    total_reciprocal_rank = 0.0

    ground_truth = request.app.state.ground_truth
    query_count = len(ground_truth)
    k = query_request.rerank_top_k

    for doc in ground_truth:
        query = doc["query"]
        relevant_chunks = doc["relevant_chunks"]

        results = await retrieve_reranked_results(
            request=request,
            query=query,
            top_k=query_request.top_k,
            rerank_top_k=k,
        )

        retrieved_ids = [result["chunk_id"] for result in results]

        hit = hit_rate_at_k(retrieved_ids, relevant_chunks)
        precision = precision_at_k(retrieved_ids, relevant_chunks)
        recall = recall_at_k(retrieved_ids, relevant_chunks)
        f1 = f1_at_k(precision, recall)

        total_reciprocal_rank += mrr_at_k(retrieved_ids, relevant_chunks)

        average_precisions.append(
            AP_at_k(
                retrieved_docs_ids=retrieved_ids,
                relevant_chunks=relevant_chunks,
                top_k=k,
            )
        )

        relevance_scores = await generate_ndcg_relevance(
            results=results,
            query=query,
            k=k,
        )
        ndcg = ndcg_at_k(relevance_scores, retrieved_ids)

        metrics.append(
            {
                "query": query,
                f"hit@{k}": hit,
                f"precision@{k}": precision,
                f"recall@{k}": recall,
                f"F1@{k}": f1,
                f"NDCG@{k}": ndcg,
            }
        )

        await asyncio.sleep(5)

    mrr = total_reciprocal_rank / query_count
    mean_average_precision = sum(average_precisions) / query_count

    return QueryResponse(
        query="Retrieval evaluation",
        results={
            "Metrics": metrics,
            "MRR": mrr,
            "MAP": mean_average_precision,
        },
    )


@app.post("/reranker/generate", response_model=QueryResponse)
async def generate_response(request: Request, query_request: ReRankRequest):

    rewritten_query=await query_processor(query=query_request.query)
    context = await retrieve_reranked_results(
        request=request,
        query=rewritten_query,
        top_k=query_request.top_k,
        rerank_top_k=query_request.rerank_top_k,
    )

    response = await generate_context_answer(
        query=rewritten_query,
        context=context,
    )

    return QueryResponse(
        query=query_request.query,
        results={
            "rewritten-query":rewritten_query,
            "response": response
            },
    )


@app.post("/metrics/llms_response_eval", response_model=QueryResponse)
async def llms_response_eval(request: Request, query_request: ReRankRequest):

    rewritten_query=await query_processor(query=query_request.query)
    print(type(rewritten_query))
    context = await retrieve_reranked_results(
        request=request,
        query=rewritten_query,
        top_k=query_request.top_k,
        rerank_top_k=query_request.rerank_top_k,
    )

    response = await generate_context_answer(
        query=rewritten_query,
        context=context,
    )

    faithfulness = await ragas_faithfulness(
        query=rewritten_query,
        response=response,
        context=context,
    )
    relevancy = await ragas_answer_relevancy(
        query=rewritten_query,
        response=response,
    )

    return QueryResponse(
        query=query_request.query,
        results={
            "Rewritten-query":rewritten_query,
            "LLM response": response,
            "Faithfulness": faithfulness,
            "Relevancy": relevancy,
        },
    )

