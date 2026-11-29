from collections import defaultdict
from typing import Any
from collections import defaultdict
from typing import Any
from utils.helper_utils import get_chunk_ids

from configs.config import CHUNK_IDS_PATH

def reciprocal_rank_fusion(
    rankings: list[list[dict[str, Any]]],
    k: int = 60
) -> dict[str, float]:

    _,chunk_metadata_hybrid=get_chunk_ids(CHUNK_IDS_PATH)
    rrf_results=[]
    scores = defaultdict(float)

    for ranking in rankings:
        for doc in ranking:
            scores[doc["chunk_id"]] += (
                1 / (k + doc["rank"])
            )

    result=sorted(
         scores.items(),
         key=lambda item: item[1],
         reverse=True
         )
    
    for key,score in result:
        rrf_chunk_key=str(key)

        rrf_results.append({
            "score":score,
            "chunk_id":rrf_chunk_key,
            "document":chunk_metadata_hybrid[rrf_chunk_key]["text"]
        })
    return rrf_results
            

        
    