import polars as pl
from config import HOUR_US

def build_time_split(
        history: pl.LazyFrame,
        catalog: pl.LazyFrame,
        cutoff_hours: int = -24,
        req_window_hours: int = 6,
        target_window_hours: int = 24,
) -> tuple[pl.LazyFrame, pl.DataFrame, dict[str, set[int]]]:
    cutoff_us = cutoff_hours * HOUR_US
    req_start_us = (cutoff_hours - req_window_hours) * HOUR_US
    target_end_us = (cutoff_hours + target_window_hours) * HOUR_US

    train_history = history.filter(pl.col("event_time_offset_us") < cutoff_us)

    # запросы с последним просмотром юзера в 6-часовом окне до отсечки по активному объявлению
    val_requests = (
        history.filter(
            (pl.col("event_time_offset_us") >= req_start_us)
            & (pl.col("event_time_offset_us") < cutoff_us)
            & (pl.col("event_type") == "view")
        )
        .join(catalog.select(["item_id"]), on="item_id", how="semi")
        .sort("event_time_offset_us")
        .group_by("user_id")
        .last()
        .select([
            pl.concat_str([pl.lit("val_"), pl.col("user_id"), pl.lit("_"), pl.col("item_id")]).alias("request_id"),
            pl.col("user_id"),
            pl.col("item_id").alias("anchor_item_id"),
            pl.col("event_time_offset_us").alias("anchor_view_offset_us"),
            pl.col("microcat_id"),
            pl.col("region_id"),
            pl.col("location_id"),
        ])
        .collect()
    )

    # объявления, по которым юзер уже писал до раньше, их уберём
    prior_msgs = (
        train_history.filter(pl.col("event_type") == "first_text_message")
        .select(["user_id", "item_id"])
        .unique()
    )

    future_targets_df = (
        history.filter(
            (pl.col("event_time_offset_us") >= cutoff_us)
            & (pl.col("event_time_offset_us") < target_end_us)
            & (pl.col("event_type") == "first_text_message")
        )
        .join(catalog.select(["item_id"]), on="item_id", how="semi")
        .join(prior_msgs, on=["user_id", "item_id"], how="anti")
        .select(["user_id", "item_id", "microcat_id", "region_id"])
        .unique()
        .collect()
    )

    matched = (
        val_requests.select(["request_id", "user_id", "anchor_item_id", "microcat_id", "region_id"])
        .join(future_targets_df, on=["user_id", "microcat_id", "region_id"], how="inner")
        .filter(pl.col("item_id") != pl.col("anchor_item_id"))
    )

    targets_by_req: dict[str, set[int]] = {}
    for row in matched.group_by("request_id").agg(pl.col("item_id")).iter_rows():
        targets_by_req[row[0]] = set(row[1])

    # оставляем только запросы с хотя бы 1 релевантным объявлением (иначе NDCG/Recall не определены)
    val_requests = val_requests.filter(pl.col("request_id").is_in(list(targets_by_req.keys())))

    return train_history, val_requests, targets_by_req