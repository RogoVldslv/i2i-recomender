import polars as pl
from config import HOUR_US

def get_messaged_by_user(
        train_history: pl.LazyFrame,
        requests_df: pl.DataFrame,
) -> dict[int, set[int]]:
    users_lazy = requests_df.select(["user_id"]).unique().lazy()
    df = (
        train_history.filter(pl.col("event_type") == "first_text_message")
        .join(users_lazy, on="user_id", how="semi")
        .group_by("user_id")
        .agg(pl.col("item_id").unique())
        .collect()
    )
    return {row[0]: set(row[1]) for row in df.iter_rows()}


def get_user_history_candidates(
        train_history: pl.LazyFrame,
        catalog: pl.LazyFrame,
        requests_df: pl.DataFrame,
        top_k: int = 50,
) -> dict[tuple[int, int, int], list[int]]:
    users_lazy = requests_df.select(["user_id"]).unique().lazy()
    df = (
        train_history.filter(pl.col("event_type").is_in(["view", "favorite"]))
        .join(users_lazy, on="user_id", how="semi")
        .join(catalog.select(["item_id"]), on="item_id", how="semi")
        .group_by(["user_id", "microcat_id", "region_id", "item_id"])
        .agg([
            (pl.col("event_type") == "favorite").any().alias("has_fav"),
            pl.col("event_time_offset_us").max().alias("last_ts"),
        ])
        .sort(["has_fav", "last_ts"], descending=True)
        .group_by(["user_id", "microcat_id", "region_id"])
        .agg(pl.col("item_id").head(top_k))
        .collect()
    )
    return {(row[0], row[1], row[2]): row[3] for row in df.iter_rows()}


def get_i2i_candidates(
        train_history: pl.LazyFrame,
        catalog: pl.LazyFrame,
        requests_df: pl.DataFrame,
        cutoff_hours: int,
        days: int = 28,
        top_k: int = 80,
) -> dict[int, list[tuple[int, float]]]:
    min_ts = (cutoff_hours - days * 24) * HOUR_US
    recent_hist = train_history.filter(pl.col("event_time_offset_us") >= min_ts)
    anchors_lazy = requests_df.select(["anchor_item_id", "microcat_id", "region_id"]).unique().lazy()

    anchor_users = (
        recent_hist.join(
            anchors_lazy,
            left_on=["item_id", "microcat_id", "region_id"],
            right_on=["anchor_item_id", "microcat_id", "region_id"],
            how="inner",
        )
        .select([
            pl.col("user_id"),
            pl.col("item_id").alias("anchor_item_id"),
            pl.col("microcat_id"),
            pl.col("region_id"),
        ])
        .unique()
    )

    user_buckets = anchor_users.select(["user_id", "microcat_id", "region_id"]).unique()

    co_events = (
        recent_hist.join(user_buckets, on=["user_id", "microcat_id", "region_id"], how="semi")
        .join(catalog.select(["item_id"]), on="item_id", how="semi")
        # веса по силе сигнала, а head(30) ниже режет слишком активных юзеров, чтобы join не раздуло
        .with_columns(
            pl.when(pl.col("event_type") == "first_text_message").then(5.0)
            .when(pl.col("event_type") == "favorite").then(3.0)
            .otherwise(1.0)
            .alias("weight")
        )
        .group_by(["user_id", "microcat_id", "region_id", "item_id"])
        .agg([
            pl.col("weight").max().alias("weight"),
            pl.col("event_time_offset_us").max().alias("last_ts"),
        ])
        .sort(["weight", "last_ts"], descending=True)
        .group_by(["user_id", "microcat_id", "region_id"])
        .head(30)
    )

    # популярность кандидата нужна, чтобы приглушить суперпопулярные товары в i2i
    item_pop = (
        co_events.group_by("item_id")
        .agg(pl.col("user_id").n_unique().alias("item_pop"))
    )

    i2i_df = (
        anchor_users.join(co_events, on=["user_id", "microcat_id", "region_id"], how="inner")
        .filter(pl.col("item_id") != pl.col("anchor_item_id"))
        .group_by(["anchor_item_id", "item_id"])
        .agg(pl.col("weight").sum().alias("raw_score"))
        .join(item_pop, on="item_id", how="left")
        # +10 сглаживает чтобы случайные айтемы с 1 совпадением не вылетали в топ
        .with_columns(
            (pl.col("raw_score") / (pl.col("item_pop") + 10.0).sqrt()).alias("i2i_score")
        )
        .sort("i2i_score", descending=True)
        .group_by("anchor_item_id")
        .agg([
            pl.col("item_id").head(top_k),
            pl.col("i2i_score").head(top_k),
        ])
        .collect()
    )

    return {
        row[0]: list(zip(row[1], row[2]))
        for row in i2i_df.iter_rows()
    }


def get_popular_candidates(
        train_history: pl.LazyFrame,
        catalog: pl.LazyFrame,
        requests_df: pl.DataFrame,
        cutoff_hours: int,
        days: int = 7,
) -> tuple[dict[tuple[int, int], list[int]], dict[tuple[int, int], list[int]]]:
    min_ts = (cutoff_hours - days * 24) * HOUR_US
    buckets_lazy = requests_df.select(["microcat_id", "region_id"]).unique().lazy()

    weighted = (
        train_history.filter(pl.col("event_time_offset_us") >= min_ts)
        .join(buckets_lazy, on=["microcat_id", "region_id"], how="semi")
        .join(catalog.select(["item_id"]), on="item_id", how="semi")
        .with_columns(
            pl.when(pl.col("event_type") == "first_text_message").then(5.0)
            .when(pl.col("event_type") == "favorite").then(3.0)
            .otherwise(1.0)
            .alias("weight")
        )
    )

    pop_loc_df = (
        weighted.group_by(["microcat_id", "location_id", "item_id"])
        .agg(pl.col("weight").sum().alias("score"))
        .sort("score", descending=True)
        .group_by(["microcat_id", "location_id"])
        .agg(pl.col("item_id").head(50))
        .collect()
    )

    pop_reg_df = (
        weighted.group_by(["microcat_id", "region_id", "item_id"])
        .agg(pl.col("weight").sum().alias("score"))
        .sort("score", descending=True)
        .group_by(["microcat_id", "region_id"])
        .agg(pl.col("item_id").head(100))
        .collect()
    )

    pop_loc = {(r[0], r[1]): r[2] for r in pop_loc_df.iter_rows()}
    pop_reg = {(r[0], r[1]): r[2] for r in pop_reg_df.iter_rows()}
    return pop_loc, pop_reg


def build_candidates(
        train_history: pl.LazyFrame,
        catalog: pl.LazyFrame,
        requests_df: pl.DataFrame,
        cutoff_hours: int,
        top_k: int = 100,
) -> pl.DataFrame:
    messaged = get_messaged_by_user(train_history, requests_df)
    user_hist = get_user_history_candidates(train_history, catalog, requests_df)
    i2i = get_i2i_candidates(train_history, catalog, requests_df, cutoff_hours)
    pop_loc, pop_reg = get_popular_candidates(train_history, catalog, requests_df, cutoff_hours)

    rows = []
    cols = ["request_id", "user_id", "anchor_item_id", "microcat_id", "region_id", "location_id"]

    for req_id, user_id, anchor_id, mc_id, reg_id, loc_id in requests_df.select(cols).iter_rows():
        forbidden = messaged.get(user_id, set()) | {anchor_id}

        uh_list = user_hist.get((user_id, mc_id, reg_id), [])
        i2i_pairs = i2i.get(anchor_id, [])
        ploc_list = pop_loc.get((mc_id, loc_id), [])
        preg_list = pop_reg.get((mc_id, reg_id), [])

        uh_map = {item: r for r, item in enumerate(uh_list)}
        i2i_map = {item: (r, score) for r, (item, score) in enumerate(i2i_pairs)}
        ploc_map = {item: r for r, item in enumerate(ploc_list)}
        preg_map = {item: r for r, item in enumerate(preg_list)}

        seen = set()
        rank = 0
        # собираем по приоритетам сначала личной истории, потом i2i и популярности
        for src in (uh_list, [x[0] for x in i2i_pairs], ploc_list, preg_list):
            for item_id in src:
                if item_id in forbidden or item_id in seen:
                    continue
                seen.add(item_id)

                # 999 - заглушка, если кандидат не попал в конкретный источник
                i2i_rank, i2i_score = i2i_map.get(item_id, (999, 0.0))
                uh_rank = uh_map.get(item_id, 999)
                ploc_rank = ploc_map.get(item_id, 999)
                preg_rank = preg_map.get(item_id, 999)
                n_sources = int(uh_rank < 999) + int(i2i_rank < 999) + int(ploc_rank < 999) + int(preg_rank < 999)

                rows.append((req_id, item_id, rank, uh_rank, i2i_rank, i2i_score, ploc_rank, preg_rank, n_sources))
                rank += 1
                if rank == top_k:
                    break
            if rank == top_k:
                break

    item_dtype = requests_df.schema["anchor_item_id"]
    return pl.DataFrame(
        rows,
        schema={
            "request_id": pl.String,
            "item_id": item_dtype,
            "cand_rank": pl.Int32,
            "user_hist_rank": pl.Int32,
            "i2i_rank": pl.Int32,
            "i2i_score": pl.Float32,
            "pop_loc_rank": pl.Int32,
            "pop_reg_rank": pl.Int32,
            "n_sources": pl.Int8,
        },
        orient="row",
    )


def candidates_to_dict(cand_df: pl.DataFrame) -> dict[str, list[int]]:
    grouped = cand_df.sort(["request_id", "cand_rank"]).group_by("request_id").agg(pl.col("item_id"))
    return {row[0]: row[1] for row in grouped.iter_rows()}