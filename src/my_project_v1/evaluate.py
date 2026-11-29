def hit_rate_at_k(
    retrieved_docs_ids: list[str],
    relevant_chunks: list[str]
):
    """Hit Rate@K"""
    return int(
        any(doc_id in relevant_chunks for doc_id in retrieved_docs_ids)
    )


def precision_at_k(
    retrieved_docs_ids: list[str],
    relevant_chunks: list[str]
):
    """Precision@K"""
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
    """Recall@K"""
    if not relevant_chunks:
        return 0.0

    hits = len(set(retrieved_docs_ids) & set(relevant_chunks))

    return hits / len(set(relevant_chunks))


def f1_at_k(precision: float, recall: float):
    """F1@K"""
    if precision + recall == 0:
        return 0.0

    return 2 * precision * recall / (precision + recall)

def mrr_at_k(
        retrieved_docs_ids:list[str],
        relevant_chunks:list[str]
        ):

     for rank, retrieved_id in enumerate(retrieved_docs_ids, start=1):
        if retrieved_id in relevant_chunks:
            print(f"Rank: {rank}")
            return 1 / rank

     return 0.0


def AP_at_k(
        retrieved_docs_ids:list[str],
        relevant_chunks:list[str],
        top_k:int
             ):
    
    ap_num=0.0
    # loop through k values
    for k in range(top_k):
        
        # calculate precision@k
        act_set = set(relevant_chunks)                                                                                                                                   
        pred_set = set(retrieved_docs_ids[:k+1])
        precision_at_k = len(act_set & pred_set) / (k+1)

        # calculate rel_k values
        if retrieved_docs_ids[k] in relevant_chunks:
            rel_k = 1
        else:
            rel_k = 0
        # calculate numerator value for ap
        ap_num += precision_at_k * rel_k
    # now we calculate the AP value as the average of AP
    # numerator values
    ap_q = ap_num / len(relevant_chunks)
    print(f"AP@{k} = {round(ap_q,2)}")
    return ap_q


def ndcg_at_k(
    relevant_scores,
    retrieved_docs_ids: list[str]
) -> float:

    import math

    dcg = 0.0
    idcg = 0.0

    dcg_rels = relevant_scores["relevance_scores"]
    ideal_rels = sorted(dcg_rels, reverse=True)

    for rank, _ in enumerate(retrieved_docs_ids, start=1):
        dcg += dcg_rels[rank - 1] / math.log2(1 + rank)
        idcg += ideal_rels[rank - 1] / math.log2(1 + rank)

    return dcg / idcg if idcg > 0 else 0.0

