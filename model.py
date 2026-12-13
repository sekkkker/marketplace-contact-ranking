"""Fit on historical cutoffs, measure ranking quality, score the two request sets."""

import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path

import numpy as np
import polars as pl
from catboost import CatBoostClassifier, Pool

ROOT = Path(__file__).resolve().parent
FEATURES = re.findall(r"^FEATURE\((\w+),", (ROOT / "features.inc").read_text(), re.M)
DAY, GROUP, QUERY, ITEM, LABEL, NREL, RANK = range(7)
WIDTH = 7 + len(FEATURES)
DISCOUNT = 1 / np.log2(np.arange(2, 12))
IDEAL = np.cumsum(DISCOUNT)
SEED = 2756242
THREADS = 5


def features(rows):
    return rows[:, 7:].view("<f4")


def from_file(path):
    records = np.memmap(path, dtype="<i4", mode="r").reshape(-1, WIDTH)
    # Parallel workers finish in an arbitrary order. Fix it before fitting.
    order = np.lexsort(tuple(records[:, i] for i in [RANK, QUERY, GROUP, DAY]))
    return records[order]


def make_model(train, iterations=320, seed=SEED, depth=7):
    weights = 1 / IDEAL[np.minimum(10, train[:, NREL]) - 1]
    pool = Pool(
        np.ascontiguousarray(features(train)),
        train[:, LABEL],
        weight=weights,
        feature_names=FEATURES,
        thread_count=THREADS,
    )
    clf = CatBoostClassifier(
        loss_function="Logloss",
        depth=depth,
        iterations=iterations,
        learning_rate=0.085,
        l2_leaf_reg=3.0,
        random_seed=seed,
        border_count=96,
        task_type="CPU",
        thread_count=THREADS,
        allow_writing_files=False,
        verbose=80,
    )
    clf.fit(pool)
    return clf


def evaluate(rows, scores):
    """Macro metrics. All eligible targets count, including retrieval misses."""
    starts = np.flatnonzero(rows[:, RANK] == 1)
    sizes = np.diff(np.append(starts, len(rows)))
    groups = np.repeat(np.arange(len(starts)), sizes)
    order = np.lexsort((rows[:, RANK], -np.asarray(scores), groups))
    rank = np.arange(len(order)) - starts[groups]
    gain = rows[order, LABEL]
    relevant = rows[starts, NREL]
    idcg = IDEAL[np.minimum(10, relevant) - 1]
    discounts = np.append(DISCOUNT, 0)
    ndcg = np.add.reduceat(discounts[np.minimum(rank, 10)] * gain, starts) / idcg
    recall = np.add.reduceat(gain, starts) / relevant
    at10 = np.add.reduceat(gain * (rank < 10), starts) / relevant
    return ndcg, recall, at10


def summarize(vectors):
    return {
        k: round(float(np.mean(x)), 8)
        for k, x in zip(["NDCG@10", "Recall@100", "Recall@10"], vectors)
    }


def validation(cache):
    train = from_file(cache / "train.bin")
    valid = from_file(cache / "valid.bin")
    assert train[:, DAY].min() >= 2 and np.all(valid[:, DAY] == 1)
    print("Train, validation:", train.shape, valid.shape, flush=True)
    locs = np.flatnonzero(valid[:, RANK] == 1)
    report = {
        "fit_rows": len(train),
        "validation_queries": len(locs),
        "validation_users": len(np.unique(valid[locs, QUERY])),
        "eligible_contacts": int(valid[locs, NREL].sum()),
        "retrieved_contacts": int(valid[:, LABEL].sum()),
    }
    x = features(valid)
    base = evaluate(valid, -x[:, FEATURES.index("pop_rank")])
    retrieval = evaluate(valid, -valid[:, RANK])
    report["popularity"] = summarize(base)
    del report["popularity"]["Recall@100"]
    report["retrieval"] = summarize(retrieval)
    print(report, flush=True)
    clf = make_model(train)
    clf.save_model(str(cache / "validation.cbm"))
    val_pool = Pool(np.ascontiguousarray(x), feature_names=FEATURES, thread_count=THREADS)
    for step, scores in enumerate(
        clf.staged_predict(
            val_pool, prediction_type="RawFormulaVal", eval_period=80, thread_count=THREADS
        ),
        1,
    ):
        result = evaluate(valid, scores)
        print(80 * step, summarize(result), flush=True)
    report["catboost"] = summarize(result)
    # Paired cluster bootstrap. One buyer may issue several correlated queries.
    _, cluster = np.unique(valid[locs, QUERY], return_inverse=True)
    changes = np.bincount(cluster, weights=result[0] - retrieval[0])
    sizes = np.bincount(cluster)
    rng = np.random.default_rng(SEED)
    draws = []
    for _ in range(20):
        idx = rng.integers(len(sizes), size=(100, len(sizes)))
        draws.extend(changes[idx].sum(1) / sizes[idx].sum(1))
    report["ndcg_lift_vs_retrieval"] = {
        "point": round(float((result[0] - retrieval[0]).mean()), 8),
        "cluster_bootstrap_95pct": np.quantile(draws, [0.025, 0.975]).round(8).tolist(),
    }
    importance = sorted(zip(FEATURES, clf.feature_importances_.tolist()), key=lambda x: -x[1])
    report["importance_top_12"] = {k: round(v, 4) for k, v in importance[:12]}
    print(json.dumps(report, indent=2), flush=True)
    (cache / "validation.json").write_text(json.dumps(report, indent=2) + "\n")


def final_fit(cache, output):
    train = from_file(cache / "train.bin")
    valid = from_file(cache / "valid.bin")
    # Repeat the C++ rule for selecting a fifth of the day -1 negatives.
    h = valid[:, QUERY].astype("uint32") * np.uint32(2654435761)
    h += valid[:, ITEM].astype("uint32") * np.uint32(2246822519)
    h = (h ^ (h >> 16)) * np.uint32(0x7FEB352D)
    keep = ((h ^ (h >> 15)) % 5 == 0) | (valid[:, LABEL] == 1)
    all_rows = np.concatenate((valid[keep], train))
    del valid, train
    print("Final training rows", len(all_rows), flush=True)
    clf = make_model(all_rows)
    clf.save_model(str(output))


def candidate_batches(executable, cache, workers):
    """Score the stream in bounded memory, splitting only between queries."""
    cmd = [str(executable), str(cache), str(workers), "0"]
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as proc:
        rest = b""
        while True:
            chunk = proc.stdout.read(4 * WIDTH * 100_000)
            block = rest + chunk
            if not block:
                break
            rows = np.frombuffer(block, dtype="<i4").reshape(-1, WIDTH)
            if not chunk:
                yield rows
                break
            boundary = np.flatnonzero(rows[:, RANK] == 1)[-1]
            rest = block[4 * WIDTH * boundary :]
            if boundary:
                yield rows[:boundary]
        if proc.wait():
            raise RuntimeError("Candidate generation failed")


def top_ten(rows, clf):
    scores = clf.predict(
        np.ascontiguousarray(features(rows)), prediction_type="RawFormulaVal", thread_count=THREADS
    )
    # Stable tie break by the initial retrieval order. Raw IDs may be negative.
    starts = np.flatnonzero(rows[:, RANK] == 1)
    group = np.cumsum(rows[:, RANK] == 1)
    order = np.lexsort((rows[:, RANK], -scores, group))
    positions = np.arange(len(rows)) - starts[group - 1]
    sel = positions < 10
    return rows[order[sel], QUERY], positions[sel], rows[order[sel], ITEM]


def predict(cache, data, dest, checkpoint, workers=4):
    dest.mkdir(parents=True, exist_ok=True)
    clf = CatBoostClassifier().load_model(str(checkpoint))
    assert clf.feature_names_ == FEATURES
    extra = pl.read_parquet(data / "requests_extra.parquet", columns=["request_id"])
    main = pl.read_parquet(data / "requests.parquet", columns=["request_id"]).with_row_index(
        "order"
    )
    matrix = np.zeros((extra.height, 10), dtype=np.int32)
    present = np.zeros_like(matrix, dtype=bool)
    for count, rows in enumerate(candidate_batches(cache / "candidates", cache, workers)):
        q, k, ids = top_ten(rows, clf)
        assert not present[q, k].any()
        matrix[q, k] = ids
        present[q, k] = True
        if count % 100 == 0:
            print("Ranked queries", int(present[:, 0].sum()), flush=True)
    columns = [
        pl.Series(f"id_{i}", matrix[:, i]).set(pl.Series(~present[:, i]), None) for i in range(10)
    ]
    ids = pl.DataFrame(columns).select(
        pl.concat_str(pl.all(), separator=" ", ignore_nulls=True).alias("item_ids")
    )
    full = extra.hstack(ids)
    short = main.join(full, on="request_id").sort("order").drop("order")
    assert short.height == main.height
    for name, df in [("answer.csv", short), ("answer_extra.csv", full)]:
        path = dest / name
        df.write_csv(path, quote_style="never")
        print(name, df.height, path.stat().st_size, hashlib.sha256(path.read_bytes()).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["validate", "fit", "predict"])
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--dest", type=Path)
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "ranker.cbm")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.action == "validate":
        validation(args.cache)
    elif args.action == "fit":
        final_fit(args.cache, args.checkpoint)
    else:
        predict(args.cache, args.data, args.dest, args.checkpoint, args.workers)
