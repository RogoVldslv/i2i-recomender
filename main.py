import polars as pl
from src.validation import build_time_split
from src.candidates import build_candidates, candidates_to_dict
from src.features import build_features, FEATURE_COLS
from src.ranker import train_ranker, predict_top_k
from src.metrics import evaluate_predictions
from src.submission import make_submission

DATA_DIR = "data"

catalog = pl.scan_parquet(f"{DATA_DIR}/catalog.parquet")
history = pl.scan_parquet(f"{DATA_DIR}/history.parquet")
requests = pl.scan_parquet(f"{DATA_DIR}/requests.parquet")

# собираем train из двух временных окон, чтобы у бустинга было больше примеров
train_parts = []
for h in (-48, -72):
    tr_hist, tr_req, tr_targets = build_time_split(history, catalog, cutoff_hours=h)
    tr_cands = build_candidates(tr_hist, catalog, tr_req, cutoff_hours=h, top_k=100)
    tr_df = build_features(tr_req, tr_cands, tr_hist, catalog, cutoff_hours=h, targets_by_req=tr_targets)
    # префикс нужен, чтобы request_id из разных дней случайно не склеились в одну группу
    tr_df = tr_df.with_columns(pl.concat_str([pl.lit(f"c{h}_"), pl.col("request_id")]).alias("request_id"))
    train_parts.append(tr_df)

train_df = pl.concat(train_parts)

val_hist, val_req, val_targets = build_time_split(history, catalog, cutoff_hours=-24)
val_cands = build_candidates(val_hist, catalog, val_req, cutoff_hours=-24, top_k=100)
print("1-й этап топ 100:", evaluate_predictions(candidates_to_dict(val_cands), val_targets))

val_df = build_features(val_req, val_cands, val_hist, catalog, cutoff_hours=-24, targets_by_req=val_targets)

model = train_ranker(train_df, val_df)
ranked_preds = predict_top_k(model, val_df, k=10)
print("2-й этап топ 10:", evaluate_predictions(ranked_preds, val_targets))

for col, imp in sorted(zip(FEATURE_COLS, model.feature_importances_), key=lambda x: x[1], reverse=True):
    print(f"  {col:28s}: {imp}")

make_submission(model, catalog, history, requests, output_path="answer.csv")