import cohere
import os 
from dotenv import load_dotenv
from my_project_v1.rrf_hybrid import reciprocal_rank_fusion

from typing import Any

load_dotenv()

co = cohere.AsyncClientV2(api_key="")
RERANK_MODEL = "rerank-v4.0-fast"


async def rerank_with_cohere(
    query: str,
    rankings: list[list[dict[str, Any]]],
    k: int = 10
    ):
    candidates = reciprocal_rank_fusion(rankings=rankings,k=k)

    if not candidates:
        return []
    
    documents=[
        doc["document"] 
        for doc in candidates
        ]
    response = await co.rerank(
        model=RERANK_MODEL,
          query=query,
          documents=documents,
          top_n=k
          )
    return [
        {   
            "rank":rank+1,
            "document": documents[r.index], 
            "relevant_score":r.relevance_score,
            "chunk_id": candidates[r.index]["chunk_id"]
        }

        for rank,r in enumerate(response.results)
          ]

