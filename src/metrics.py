import math


def ndcg_at_k(preds: list[int], relevant: set[int], k: int = 10) -> float:
    if not relevant:
        return 0.0

    dcg = 0.0
    for i, item_id in enumerate(preds[:k], start=1):
        if item_id in relevant:
            dcg += 1.0 / math.log2(i + 1)

    # все релевантные стоят подряд с 1-й позиции
    ideal_hits = min(k, len(relevant))
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, ideal_hits + 1))

    return dcg / idcg


def recall_at_k(preds: list[int], relevant: set[int], k: int = 100) -> float:
    if not relevant:
        return 0.0
    hits = sum(1 for item_id in preds[:k] if item_id in relevant)
    return hits / len(relevant)


def evaluate_predictions(
        preds_by_req: dict[str, list[int]],
        targets_by_req: dict[str, set[int]],
        k_ndcg: int = 10,
        k_recall: int = 100,
) -> dict[str, float]:
    ndcgs = []
    recalls = []

    for req_id, relevant in targets_by_req.items():
        if not relevant:
            continue
        preds = preds_by_req.get(req_id, [])
        ndcgs.append(ndcg_at_k(preds, relevant, k=k_ndcg))
        recalls.append(recall_at_k(preds, relevant, k=k_recall))

    return {
        f"NDCG@{k_ndcg}": round(sum(ndcgs) / len(ndcgs), 5),
        f"Recall@{k_recall}": round(sum(recalls) / len(recalls), 5),
        "n_requests": len(ndcgs),
    }