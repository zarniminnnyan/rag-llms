from pydantic import BaseModel 
from typing import Any

class QueryRequest(BaseModel): 
    query:str 
    top_k:int 

class QueryResponse(BaseModel): 
    query:str 
    results:Any


class ReRankRequest(BaseModel): 
    query:str
    top_k:int
    rerank_top_k:int

class EvaluationRequest(BaseModel):
     top_k:int
     rerank_top_k:int
    

    