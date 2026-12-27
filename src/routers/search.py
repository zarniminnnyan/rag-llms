
from observe import setup_tracing
# Initialize Phoenix tracing before importing RAG components
tracer_provider = setup_tracing()
tracer=tracer_provider.get_tracer(__name__)
# ---------------- Imports ----------------

from fastapi import APIRouter, Request, HTTPException

from typing import Any

from evaluation.ragas_metrics import (
    ragas_answer_relevancy,
    ragas_faithfulness,
)

from evaluation.retrieval_metrics import (
    AP_at_k,
    f1_at_k,
    hit_rate_at_k,
    mrr_at_k,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)

from retrieval.rrf_hybrid import reciprocal_rank_fusion
from retrieval.bm25_search import bm25_retrieve
from retrieval.reranker import rerank_with_cohere

from generation.llms import (
    query_processor,
    generate_ndcg_relevance,
    generate_context_answer,
)

from schemas.validator import (
    EvaluationRequest,
    QueryRequest,
    QueryResponse,
    ReRankRequest,
)


router = APIRouter()



# ---------------- Version selection ----------------

def get_retrieval_resources(request: Request, version: str):

    if version == "v1":
        return (
            request.app.state.query_retrieve_v1,
            [request.app.state.bm25_retriever_v1],
            [request.app.state.chunk_metadata_v1],
            1,
        )

    elif version == "v2":
        return (
            request.app.state.query_retrieve_v2,
            [request.app.state.bm25_retriever_v2],
            [request.app.state.chunk_metadata_v2],
            2,
        )

    else:
        raise HTTPException(
            status_code=400,
            detail="Invalid version. Choose 'v1' or 'v2'.",
        )


# ---------------- Retrieval functions ----------------
@tracer.chain
async def retrieve_hybrid_candidates(
    request: Request,
    query: str,
    top_k: int,
    version: str,
) -> list[list[dict[str, Any]]]:

    query_retrieve, bm25_retrievers, chunk_metadata, rag_version = (
        get_retrieval_resources(request, version)
    )

    bm25_rankings = []

    for retriever, metadata in zip(bm25_retrievers, chunk_metadata):

        results = bm25_retrieve(
            query=query,
            top_k=top_k,
            rag_version=rag_version,
            bm25_retriever=retriever,
            chunk_metadata=metadata,
        )

        bm25_rankings.append(results)

    semantic_results = query_retrieve.retrieve_query(
        query,
        top_k=top_k,
    )

    return bm25_rankings + [semantic_results]


@tracer.chain
async def retrieve_reranked_results(
    request: Request,
    query: str,
    top_k: int,
    rerank_top_k: int,
    version: str,
):

    rankings = await retrieve_hybrid_candidates(
        request=request,
        query=query,
        top_k=top_k,
        version=version,
    )

    return await rerank_with_cohere(
        query=query,
        rankings=rankings,
        k=rerank_top_k,
    )


# ---------------- Semantic search ----------------

@router.post(
    "/semantic search",
    response_model=QueryResponse,
)
async def semantic_retrieve(
    request: Request,
    query_request: QueryRequest,
):

    rewritten_query = await query_processor(
        query=query_request.query
    )

    query_retrieve, _, _, _ = get_retrieval_resources(
        request,
        query_request.version,
    )

    results = query_retrieve.retrieve_query(
        rewritten_query,
        top_k=query_request.top_k,
    )

    return QueryResponse(
        query=query_request.query,
        results={
            "version": query_request.version,
            "rewritten-query": rewritten_query,
            "results": results,
        },
    )


# ---------------- BM25 search ----------------

@tracer.chain
@router.post(
    "/bm25 search",
    response_model=QueryResponse,
)
async def bm25_query_retrieval(
    request: Request,
    query_request: QueryRequest,
):

    rewritten_query = await query_processor(
        query=query_request.query
    )

    _, bm25_retrievers, chunk_metadata, rag_version = get_retrieval_resources(
        request,
        query_request.version,
    )

    bm25_rankings = []

    for retriever, metadata in zip(bm25_retrievers, chunk_metadata):

        results = bm25_retrieve(
            query=rewritten_query,
            top_k=query_request.top_k,
            rag_version=rag_version,
            bm25_retriever=retriever,
            chunk_metadata=metadata,
        )

        bm25_rankings.append(results)

    if len(bm25_rankings) == 1:
        results = bm25_rankings[0]
    else:
        results = reciprocal_rank_fusion(
            rankings=bm25_rankings
        )

    return QueryResponse(
        query=query_request.query,
        results={
            "version": query_request.version,
            "rewritten-query": rewritten_query,
            "results": results,
        },
    )


# ---------------- RRF hybrid search ----------------
@tracer.chain
@router.post(
    "/rrf-hybrid search",
    response_model=QueryResponse,
)
async def rrf_hybrid_search(
    request: Request,
    query_request: QueryRequest,
):

    rewritten_query = await query_processor(
        query=query_request.query
    )

    rankings = await retrieve_hybrid_candidates(
        request=request,
        query=rewritten_query,
        top_k=query_request.top_k,
        version=query_request.version,
    )

    results = reciprocal_rank_fusion(
        rankings=rankings
    )

    return QueryResponse(
        query=query_request.query,
        results={
            "version": query_request.version,
            "rewritten-query": rewritten_query,
            "results": results,
        },
    )


# ---------------- Rerank search ----------------
@tracer.chain
@router.post(
    "/rerank search",
    response_model=QueryResponse,
)
async def rerank_search(
    request: Request,
    query_request: ReRankRequest,
):

    rewritten_query = await query_processor(
        query=query_request.query
    )

    results = await retrieve_reranked_results(
        request=request,
        query=rewritten_query,
        top_k=query_request.top_k,
        rerank_top_k=query_request.rerank_top_k,
        version=query_request.version,
    )

    return QueryResponse(
        query=query_request.query,
        results={
            "version": query_request.version,
            "rewritten-query": rewritten_query,
            "results": results,
        },
    )


# ---------------- Retrieval metrics evaluation ----------------

@router.post(
    "/metrics evaluation",
    response_model=QueryResponse,
)
async def evaluate(
    request: Request,
    query_request: EvaluationRequest,
):

    import asyncio

    # Validate version
    get_retrieval_resources(
        request,
        query_request.version,
    )

    metrics = []
    average_precisions = []
    total_reciprocal_rank = 0.0

    ground_truth = request.app.state.ground_truth
    query_count = len(ground_truth)
    k = query_request.rerank_top_k

    if query_count == 0:
        raise HTTPException(
            status_code=400,
            detail="Ground truth dataset is empty.",
        )

    for doc in ground_truth:

        query = doc["query"]
        relevant_chunks = doc["relevant_chunks"]

        results = await retrieve_reranked_results(
            request=request,
            query=query,
            top_k=query_request.top_k,
            rerank_top_k=k,
            version=query_request.version,
        )

        retrieved_ids = [
            result["chunk_id"] for result in results
        ]

        hit = hit_rate_at_k(
            retrieved_ids,
            relevant_chunks,
        )

        precision = precision_at_k(
            retrieved_ids,
            relevant_chunks,
        )

        recall = recall_at_k(
            retrieved_ids,
            relevant_chunks,
        )

        f1 = f1_at_k(precision, recall)

        total_reciprocal_rank += mrr_at_k(
            retrieved_ids,
            relevant_chunks,
        )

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

        ndcg = ndcg_at_k(
            relevance_scores,
            retrieved_ids,
        )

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

    mean_average_precision = (
        sum(average_precisions) / query_count
    )

    return QueryResponse(
        query="Retrieval evaluation",
        results={
            "version": query_request.version,
            "Metrics": metrics,
            "MRR": mrr,
            "MAP": mean_average_precision,
        },
    )


# ---------------- RAGAS evaluation ----------------

@router.post(
    "/llm-as-judge ragas evaluation",
    response_model=QueryResponse,
)
async def rag_llm_eval(
    request: Request,
    query_request: ReRankRequest,
):

    rewritten_query = await query_processor(
        query=query_request.query
    )

    context = await retrieve_reranked_results(
        request=request,
        query=rewritten_query,
        top_k=query_request.top_k,
        rerank_top_k=query_request.rerank_top_k,
        version=query_request.version,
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
            "version": query_request.version,
            "Rewritten-query": rewritten_query,
            "LLM response": response,
            "Faithfulness": faithfulness,
            "Relevancy": relevancy,
        },
    )


# ---------------- LLM generation ----------------
@tracer.chain
@router.post(
    "/llm/generate",
    response_model=QueryResponse,
)
async def generate_response(
    request: Request,
    query_request: ReRankRequest,
):

    rewritten_query = await query_processor(
        query=query_request.query
    )

    context = await retrieve_reranked_results(
        request=request,
        query=rewritten_query,
        top_k=query_request.top_k,
        rerank_top_k=query_request.rerank_top_k,
        version=query_request.version,
    )

    response = await generate_context_answer(
        query=rewritten_query,
        context=context,
    )

    return QueryResponse(
        query=query_request.query,
        results={
            "version": query_request.version,
            "rewritten-query": rewritten_query,
            "response": response,
        },
    )
