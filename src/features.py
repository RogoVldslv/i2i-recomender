import polars as pl

HOUR_US = 3_600 * 1_000_000

FEATURE_COLS = [
    "cand_rank",
    "user_hist_rank",
    "i2i_rank",
    "i2i_score",
    "pop_loc_rank",
    "pop_reg_rank",
    "n_sources",
    "same_location",
    "user_views",
    "user_favs",
    "hours_since_user_event",
    "item_views_7d",
    "item_favs_7d",
    "item_msgs_7d",
    "item_views_1d",
    "item_msgs_1d",
    "item_msg_rate",
    "item_age_hours",
    "hours_since_item_last_event",
]


def build_features(
        requests_df: pl.DataFrame,
        cand_df: pl.DataFrame,
        train_history: pl.LazyFrame,
        catalog: pl.LazyFrame,
        cutoff_hours: int,
        targets_by_req: dict[str, set[int]] | None = None,
) -> pl.DataFrame:
    df = cand_df.join(
        requests_df.select([
            "request_id",
            "user_id",
            "anchor_view_offset_us",
            pl.col("location_id").alias("anchor_location_id"),
        ]),
        on="request_id",
        how="left",
    )

    cand_items_lazy = df.select(["item_id"]).unique().lazy()
    cand_loc = (
        catalog.select(["item_id", "location_id"])
        .join(cand_items_lazy, on="item_id", how="semi")
        .collect()
    )
    df = df.join(cand_loc, on="item_id", how="left").with_columns(
        (pl.col("location_id") == pl.col("anchor_location_id")).fill_null(False).cast(pl.Int8).alias("same_location")
    )

    ui_keys_lazy = df.select(["user_id", "item_id"]).unique().lazy()
    ui_feats = (
        train_history.join(ui_keys_lazy, on=["user_id", "item_id"], how="semi")
        .group_by(["user_id", "item_id"])
        .agg([
            (pl.col("event_type") == "view").sum().alias("user_views"),
            (pl.col("event_type") == "favorite").sum().alias("user_favs"),
            pl.col("event_time_offset_us").max().alias("user_last_ts"),
        ])
        .collect()
    )
    df = df.join(ui_feats, on=["user_id", "item_id"], how="left").with_columns([
        pl.col("user_views").fill_null(0),
        pl.col("user_favs").fill_null(0),
        ((pl.col("anchor_view_offset_us") - pl.col("user_last_ts")) / HOUR_US)
        .fill_null(9999.0)
        .alias("hours_since_user_event"),
    ])

    cutoff_us = cutoff_hours * HOUR_US
    min_ts_7d = (cutoff_hours - 7 * 24) * HOUR_US
    min_ts_1d = (cutoff_hours - 24) * HOUR_US

    # считаем 7д, 1д статистику и свежесть объявления за один проход
    item_feats = (
        train_history.join(cand_items_lazy, on="item_id", how="semi")
        .group_by("item_id")
        .agg([
            ((pl.col("event_time_offset_us") >= min_ts_7d) & (pl.col("event_type") == "view")).sum().alias("item_views_7d"),
            ((pl.col("event_time_offset_us") >= min_ts_7d) & (pl.col("event_type") == "favorite")).sum().alias("item_favs_7d"),
            ((pl.col("event_time_offset_us") >= min_ts_7d) & (pl.col("event_type") == "first_text_message")).sum().alias("item_msgs_7d"),
            ((pl.col("event_time_offset_us") >= min_ts_1d) & (pl.col("event_type") == "view")).sum().alias("item_views_1d"),
            ((pl.col("event_time_offset_us") >= min_ts_1d) & (pl.col("event_type") == "first_text_message")).sum().alias("item_msgs_1d"),
            pl.col("event_time_offset_us").min().alias("item_first_ts"),
            pl.col("event_time_offset_us").max().alias("item_last_ts"),
        ])
        .collect()
    )
    df = df.join(item_feats, on="item_id", how="left").with_columns([
        pl.col("item_views_7d").fill_null(0),
        pl.col("item_favs_7d").fill_null(0),
        pl.col("item_msgs_7d").fill_null(0),
        pl.col("item_views_1d").fill_null(0),
        pl.col("item_msgs_1d").fill_null(0),
        ((cutoff_us - pl.col("item_first_ts")) / HOUR_US).fill_null(9999.0).alias("item_age_hours"),
        ((cutoff_us - pl.col("item_last_ts")) / HOUR_US).fill_null(9999.0).alias("hours_since_item_last_event"),
    ]).with_columns(
        # +5 в знаменателе сглаживает конверсию у айтемов с парой просмотров
        (pl.col("item_msgs_7d") / (pl.col("item_views_7d") + 5.0)).alias("item_msg_rate")
    )

    if targets_by_req is not None:
        targets = [
            1 if item_id in targets_by_req.get(req_id, set()) else 0
            for req_id, item_id in df.select(["request_id", "item_id"]).iter_rows()
        ]
        df = df.with_columns(pl.Series("target", targets, dtype=pl.Int8))

    return df