import cohere

from configs.config import require_env
from retrieval.rrf_hybrid import reciprocal_rank_fusion

co = cohere.AsyncClientV2(
    api_key=require_env("COHERE_API_KEY")
    )
RERANK_MODEL = "rerank-v4.0-fast"


async def rerank_with_cohere(
    query: str,
    rankings: list[list[dict]], 
    k: int = 10
    ):
    candidates = reciprocal_rank_fusion(
        rankings=rankings, 
        k=k
        )
    if not candidates:
        return []

    documents = [ f"""
    Title: {doc["document"]["metadata"]}

    Content:
    {doc["document"]["document"]}
    """
    for doc in candidates
    ]

    response = await co.rerank(
        model=RERANK_MODEL,
        query=query,
        documents=documents,
        top_n=k,
    )

    return [
        {
            "rank": rank + 1,
            "document": documents[result.index],
            "relevant_score": result.relevance_score,
            "chunk_id": candidates[result.index]["chunk_id"],
        }
        for rank, result in enumerate(response.results)
    ]
