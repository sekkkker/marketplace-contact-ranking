"""Audit the submitted text against the source tables, independently of retrieval."""

import argparse
import hashlib
from pathlib import Path

import polars as pl

KEY = ["microcat_id", "region_id"]


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def read_csv(path, requests):
    blob = path.read_bytes()
    require(blob.startswith(b"request_id,item_ids\n"), f"Header error: {path.name}")
    require(blob.count(b"\n") == requests.height + 1, "Wrong number of lines")
    digest = hashlib.sha256(blob).hexdigest()
    df = pl.read_csv(path, missing_utf8_is_empty_string=True, infer_schema=False)
    require(df["request_id"].equals(requests["request_id"]), "Request IDs or order differ")
    require(df["request_id"].n_unique() == df.height, "Duplicate query")
    require(df["item_ids"].str.contains(r"^(?:-?\d+(?: -?\d+){0,9})?$").all(), "Bad IDs")
    print(f"{path.name}: {df.height:,} requests, {len(blob):,} bytes, SHA-256 {digest}")
    return df


def audit(data, main, extra):
    require(main.stat().st_size <= 5_000_000, "Stepik file exceeds 5 MB")
    requests = pl.read_parquet(data / "requests.parquet")
    all_requests = pl.read_parquet(data / "requests_extra.parquet")
    small = read_csv(main, requests)
    full = read_csv(extra, all_requests)
    require(
        requests.join(all_requests, on=requests.columns, how="anti").is_empty(),
        "Main requests are not a subset of full requests",
    )
    require(
        small.join(full, on=small.columns, how="anti").is_empty(),
        "The same query has different answers in the two files",
    )
    catalog = pl.read_parquet(data / "catalog.parquet", columns=["item_id", *KEY])
    require(catalog["item_id"].n_unique() == catalog.height, "Duplicate catalog item")
    contacts = (
        pl.scan_parquet(data / "history.parquet")
        .filter(pl.col("event_type") == "first_text_message")
        .select("user_id", "item_id")
        .unique()
        .collect(engine="streaming")
    )
    frame = (
        all_requests.with_columns(full["item_ids"])
        .with_row_index("q")
        .join(catalog, left_on="anchor_item_id", right_on="item_id")
    )
    require(frame.height == full.height, "Anchor missing from catalog")
    recs = (
        frame.filter(pl.col("item_ids") != "")
        .with_columns(pl.col("item_ids").str.split(" ").alias("item_id"))
        .drop("item_ids", "request_id", "anchor_view_offset_us")
        .explode("item_id")
        .with_columns(pl.col("item_id").cast(pl.Int32))
    )
    require(recs.n_unique(["q", "item_id"]) == recs.height, "Duplicate within top 10")
    require((recs["item_id"] != recs["anchor_item_id"]).all(), "Anchor recommended")
    require(
        recs.join(contacts, on=["user_id", "item_id"], how="semi").is_empty(),
        "Recommendation with an existing contact",
    )
    require(
        recs.join(catalog, on=["item_id", *KEY], how="anti").is_empty(),
        "Inactive item, wrong category or wrong region",
    )

    # Short lists must exhaust the legal alternatives. Count the union of the
    # anchor and prior contacts, so an already contacted anchor counts once.
    short = frame.with_columns(
        pl.col("item_ids").str.count_matches(r"-?\d+").alias("length")
    ).filter(pl.col("length") < 10)
    if short.height:
        eligible = (
            short.join(catalog, on=KEY)
            .filter(pl.col("item_id") != pl.col("anchor_item_id"))
            .join(contacts, on=["user_id", "item_id"], how="anti")
            .group_by("q")
            .len(name="legal")
        )
        checked = short.join(eligible, on="q", how="left")
        require(
            (checked["length"] == checked["legal"].fill_null(0)).all(),
            "Short list despite remaining eligible listings",
        )
    main_short = short.join(small.select("request_id"), on="request_id")
    print(
        f"Checked {recs.height:,} pairs. Short lists: {main_short.height} main, "
        f"{short.height} full, including {(short['length'] == 0).sum()} empty."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("main", type=Path)
    parser.add_argument("extra", type=Path)
    opts = parser.parse_args()
    audit(opts.data, opts.main, opts.extra)
