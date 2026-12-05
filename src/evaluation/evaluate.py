def hit_rate_at_k(
        retrieved_docs_ids: list[str],
        relevant_chunks: list[str]
        ):
    return int(
        any(
            doc_id in relevant_chunks
            for doc_id in retrieved_docs_ids
            )
            )


def precision_at_k(
        retrieved_docs_ids: list[str],
        relevant_chunks: list[str]
        ):
    
    if not retrieved_docs_ids:
        return 0.0
    hits = sum(
        doc_id in relevant_chunks 
        for doc_id in retrieved_docs_ids
        )
    
    return hits / len(retrieved_docs_ids)


def recall_at_k(
        retrieved_docs_ids: list[str],
        relevant_chunks: list[str]
        ):
    if not relevant_chunks:
        return 0.0
    hits = len(
        set(retrieved_docs_ids) 
        & set(relevant_chunks)
        )
    
    return hits / len(set(relevant_chunks))


def f1_at_k(
        precision: float,
        recall: float
        ):
    if precision + recall == 0:
        return 0.0
    
    return 2 * precision * recall / (precision + recall)


def mrr_at_k(
        retrieved_docs_ids: list[str],
        relevant_chunks: list[str]
        ):
    for rank, retrieved_id in enumerate(
        retrieved_docs_ids,
        start=1
        ):

        if retrieved_id in relevant_chunks:
            return 1 / rank
    return 0.0


def AP_at_k(
        retrieved_docs_ids: list[str],
        relevant_chunks: list[str],
        top_k: int
        ):
    if not relevant_chunks:
        return 0.0

    ap_num = 0.0
    hits = 0
    cutoffs = retrieved_docs_ids[:top_k]

    for rank, doc_id in enumerate(cutoffs, start=1):
        if doc_id in relevant_chunks:
            hits += 1
            ap_num += hits / rank

    return ap_num / len(set(relevant_chunks))


def ndcg_at_k(
        relevant_scores: dict, 
        retrieved_docs_ids: list[str]
        ) -> float:
    import math

    dcg_rels = relevant_scores["relevance_scores"]
    if not dcg_rels:
        return 0.0

    dcg_rels = dcg_rels[:len(retrieved_docs_ids)]
    ideal_rels = sorted(dcg_rels, reverse=True)

    dcg = sum(
        score / math.log2(rank + 1)
        for rank, score in enumerate(dcg_rels, start=1)
    )
    idcg = sum(
        score / math.log2(rank + 1)
        for rank, score in enumerate(ideal_rels, start=1)
    )
    return dcg / idcg if idcg > 0 else 0.0
