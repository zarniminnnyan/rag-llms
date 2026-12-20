
from pydantic import BaseModel
from typing import Any, Literal


class QueryRequest(BaseModel):
    query: str
    version: Literal["v1", "v2"]
    top_k: int


class QueryResponse(BaseModel):
    query: str
    results: Any


class ReRankRequest(BaseModel):
    query: str
    version: Literal["v1", "v2"]
    top_k: int
    rerank_top_k: int


class EvaluationRequest(BaseModel):
    top_k: int
    version: Literal["v1", "v2"]
    rerank_top_k: int
