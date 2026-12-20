from collections import defaultdict
from typing import Any


def reciprocal_rank_fusion(
    rankings: list[list[dict[str, Any]]],
    k: int = 60,
    chunk_metadata_hybrid: dict[str, dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    scores = defaultdict(float)

    for ranking in rankings:
        for doc in ranking:
            scores[doc["chunk_id"]] += 1 / (k + doc["rank"])

    return [
        {
            "score": score,
            "chunk_id": str(chunk_id),
            "document": (
                {
                    "document":chunk_metadata_hybrid[str(chunk_id)]["text"],
                    "metadata":chunk_metadata_hybrid[str(chunk_id)]["source"]
                }
                if chunk_metadata_hybrid
                else next(
                    ({
                        "document":doc["document"],
                        "metadata":doc["source"]
                        } for ranking in rankings for doc in ranking
                     if doc["chunk_id"] == chunk_id),
                    "",
                )
            ),
        }
        for chunk_id, score in sorted(scores.items(), key=lambda item: item[1], reverse=True)
    ]
