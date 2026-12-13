import lightgbm as lgb
import numpy as np
import polars as pl
from src.features import FEATURE_COLS


def _prepare_groups(df: pl.DataFrame) -> tuple[pl.DataFrame, np.ndarray]:
    df = df.sort("request_id")
    groups = df.group_by("request_id", maintain_order=True).len()["len"].to_numpy()
    return df, groups


def train_ranker(train_df: pl.DataFrame, val_df: pl.DataFrame) -> lgb.LGBMRanker:
    # выкидываем из train запросы, где среди 100 кандидатов нет ни одного позитива
    pos_reqs = (
        train_df.group_by("request_id")
        .agg(pl.col("target").sum().alias("pos"))
        .filter(pl.col("pos") > 0)
        .select(["request_id"])
    )
    train_df = train_df.join(pos_reqs, on="request_id", how="semi")

    train_df, train_groups = _prepare_groups(train_df)
    val_df, val_groups = _prepare_groups(val_df)

    X_train = train_df.select(FEATURE_COLS).to_numpy()
    y_train = train_df["target"].to_numpy()

    X_val = val_df.select(FEATURE_COLS).to_numpy()
    y_val = val_df["target"].to_numpy()

    model = lgb.LGBMRanker(
        objective="lambdarank",
        metric="ndcg",
        eval_at=[10],
        n_estimators=500,
        learning_rate=0.05,
        num_leaves=31,
        subsample_for_bin=50000,
        random_state=42,
        n_jobs=-1,
    )

    model.fit(
        X_train,
        y_train,
        group=train_groups,
        eval_set=[(X_val, y_val)],
        eval_group=[val_groups],
        callbacks=[lgb.early_stopping(50, verbose=False)],
    )

    return model


def predict_top_k(
        model: lgb.LGBMRanker,
        df: pl.DataFrame,
        k: int = 10,
) -> dict[str, list[int]]:
    scores = model.predict(df.select(FEATURE_COLS).to_numpy())
    ranked = (
        df.select(["request_id", "item_id"])
        .with_columns(pl.Series("score", scores))
        .sort(["request_id", "score"], descending=[False, True])
        .group_by("request_id")
        .agg(pl.col("item_id").head(k))
    )
    return {row[0]: row[1] for row in ranked.iter_rows()}