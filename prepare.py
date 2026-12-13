"""Translate the four Parquet tables to compact little-endian int32 records."""

import sys
import os
from pathlib import Path

os.environ.setdefault("POLARS_MAX_THREADS", "5")

import polars as pl
import pyarrow.parquet as pq

KEY = ["microcat_id", "region_id"]
US = 1_000_000


def dump(frame, dest):
    frame.cast(pl.Int32).to_numpy(order="c").tofile(dest)


def prepare(data: Path, cache: Path):
    cache.mkdir(parents=True, exist_ok=True)
    catalog = pl.read_parquet(data / "catalog.parquet")
    assert catalog["item_id"].n_unique() == catalog.height
    # Dense codes have no ordinal meaning. Code zero is reserved for missing locations.
    segments = (
        catalog.select(KEY)
        .drop_nulls()
        .unique()
        .sort(KEY)
        .with_row_index("segment")
        .with_columns(pl.col("microcat_id").rank("dense").alias("category"))
    )
    locations = (
        catalog.select("location_id")
        .drop_nulls()
        .unique()
        .sort("location_id")
        .with_row_index("loc", offset=1)
    )
    dump(segments.select("category"), cache / "categories.bin")
    catalog = catalog.join(segments, on=KEY).join(locations, on="location_id")
    catalog = catalog.select("segment", "item_id", "loc").sort(["segment", "item_id"])
    dump(catalog, cache / "items.bin")
    extra = pl.read_parquet(data / "requests_extra.parquet").with_row_index("idx")
    main = pl.read_parquet(data / "requests.parquet")
    assert main.join(extra, on=main.columns, how="anti").is_empty()
    assert extra["request_id"].n_unique() == extra.height
    query = extra.join(catalog, left_on="anchor_item_id", right_on="item_id")
    assert query.height == extra.height
    assert query.n_unique(["segment", "user_id"]) == extra.height
    dump(
        query.select(
            "segment", "idx", "user_id", "anchor_item_id", pl.col("anchor_view_offset_us") // US
        ).sort(["segment", "user_id"]),
        cache / "queries.bin",
    )
    print(
        f"{catalog.height:,} items with a region, {extra.height:,} queries, "
        f"{segments.height} segments",
        flush=True,
    )
    del catalog, extra, query, main

    parquet = pq.ParquetFile(data / "history.parquet")
    n = 0
    with (cache / "history.bin").open("wb") as target:
        for batch in parquet.iter_batches(batch_size=1_000_000):
            df = pl.from_arrow(batch)
            assert df["event_time_offset_us"].max() < 0
            assert (df["event_time_offset_us"] % US).max() == 0
            # Include out-of-catalog clicks so that dwell times span the entire session.
            df = (
                df.join(segments, on=KEY, how="left")
                .join(locations, on="location_id", how="left")
                .select(
                    "user_id",
                    "item_id",
                    pl.col("event_time_offset_us") // US,
                    pl.col("segment").cast(pl.Int32).fill_null(-1),
                    (
                        pl.col("loc").fill_null(0) * 4
                        + pl.col("event_type").replace_strict(
                            {"view": 0, "favorite": 1, "first_text_message": 2},
                            return_dtype=pl.UInt32,
                        )
                    ).alias("action"),
                )
            )
            dump(df, target)
            n += df.height
            if n % 20_000_000 == 0:
                print(f"{n:,} events", flush=True)
    assert n == parquet.metadata.num_rows
    print(f"{n:,} events written", flush=True)


if __name__ == "__main__":
    prepare(Path(sys.argv[1]), Path(sys.argv[2]))
