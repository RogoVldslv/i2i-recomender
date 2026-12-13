import polars as pl
from src.candidates import build_candidates
from src.features import build_features
from src.ranker import predict_top_k


def make_submission(
        model,
        catalog: pl.LazyFrame,
        history: pl.LazyFrame,
        requests: pl.LazyFrame,
        output_path: str = "answer.csv",
) -> None:
    # подтягиваем из catalog недостающие поля
    test_req = (
        requests.join(
            catalog.select(["item_id", "microcat_id", "region_id", "location_id"]),
            left_on="anchor_item_id",
            right_on="item_id",
            how="left",
        )
        .collect()
    )

    test_cands = build_candidates(history, catalog, test_req, cutoff_hours=0, top_k=100)
    test_df = build_features(test_req, test_cands, history, catalog, cutoff_hours=0)
    preds = predict_top_k(model, test_df, k=10)

    lines = ["request_id,item_ids\n"]
    for req_id in test_req["request_id"].to_list():
        items = preds.get(req_id, [])
        items_str = " ".join(str(x) for x in items[:10])
        lines.append(f"{req_id},{items_str}\n")

    with open(output_path, "w", encoding="utf-8") as f:
        f.writelines(lines)

    print(f"Сохранено {len(lines) - 1} строк в {output_path}")