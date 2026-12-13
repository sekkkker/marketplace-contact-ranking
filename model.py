"""Fit on historical cutoffs, measure ranking quality, score the two request sets."""

import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path

import numpy as np
import polars as pl
from catboost import CatBoost, CatBoostClassifier, CatBoostRanker, Pool, sum_models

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


# The second classifier additionally sees pair-level and chronological features.
CORE = FEATURES.index("peak_pair")
COMMON = dict(task_type="CPU", thread_count=THREADS, allow_writing_files=False, verbose=60)


def fit_member(train, member):
    y = train[:, LABEL]
    weights = 1 / IDEAL[np.minimum(10, train[:, NREL]) - 1]
    cols = FEATURES if member == "extended" else FEATURES[:CORE]
    x = features(train)[:, : len(cols)]
    if member == "listwise":
        # Rows are sorted by cutoff, segment, user and candidate rank. Negatives
        # are subsampled, so the first retained rank can be larger than one.
        start = np.r_[True, np.any(train[1:, :3] != train[:-1, :3], axis=1)]
        group = np.cumsum(start) - 1
        # QuerySoftMax has zero signal in groups without a retrieved target.
        # This filter never applies to either validation day or inference.
        keep = (np.bincount(group, weights=y) > 0)[group]
        pool = Pool(
            np.ascontiguousarray(x[keep]),
            y[keep],
            group_id=group[keep],
            group_weight=weights[keep],
            feature_names=cols,
            thread_count=THREADS,
        )
        model = CatBoostRanker(
            loss_function="QuerySoftMax",
            depth=6,
            iterations=240,
            learning_rate=0.13,
            border_count=80,
            l2_leaf_reg=1.5,
            random_seed=8315,
            **COMMON,
        )
    else:
        pool = Pool(
            np.ascontiguousarray(x), y, weight=weights, feature_names=cols, thread_count=THREADS
        )
        if member == "core":
            model = CatBoostClassifier(
                loss_function="Logloss",
                depth=7,
                iterations=320,
                learning_rate=0.107,
                border_count=96,
                l2_leaf_reg=2.7,
                random_seed=SEED,
                **COMMON,
            )
        elif member == "extended":
            model = CatBoostClassifier(
                loss_function="Logloss",
                depth=6,
                iterations=360,
                learning_rate=0.121,
                border_count=80,
                l2_leaf_reg=2.2,
                random_seed=703,
                **COMMON,
            )
        else:
            raise ValueError(member)
    model.fit(pool)
    return model


def train_ensemble(cache, checkpoint):
    train = from_file(cache / "train.bin")
    assert train[:, DAY].min() >= 3
    members = [fit_member(train, member) for member in ("core", "extended", "listwise")]
    # Average raw scores. This is equivalent to one CatBoost model at inference.
    model = sum_models(members, weights=[1 / 3] * 3)
    assert model.feature_names_ == FEATURES
    model.save_model(str(checkpoint))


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


def score_day(rows, model):
    starts = np.flatnonzero(rows[:, RANK] == 1)
    pred = model.predict(
        np.ascontiguousarray(features(rows)), prediction_type="RawFormulaVal", thread_count=THREADS
    )
    result = evaluate(rows, pred)
    report = {
        "queries": len(starts),
        "buyers": len(np.unique(rows[starts, QUERY])),
        "eligible_contacts": int(rows[starts, NREL].sum()),
        "retrieved_contacts": int(rows[:, LABEL].sum()),
        "retrieval": summarize(evaluate(rows, -rows[:, RANK])),
        "ensemble": summarize(result),
    }
    return report, rows[starts, :3], result


def validation(cache, checkpoint, dest):
    model = CatBoost().load_model(str(checkpoint))
    report = {}
    totals = []
    for day in (2, 1):
        rows = from_file(cache / f"d{day}.bin")
        assert np.all(rows[:, DAY] == day)
        summary, _, metrics = score_day(rows, model)
        report[f"day_minus_{day}"] = summary
        totals.append(np.stack(metrics))
        del rows
    report["pooled"] = summarize(np.concatenate(totals, axis=1))
    print(json.dumps(report, indent=2), flush=True)
    (dest / "validation.json").write_text(json.dumps(report, indent=2) + "\n")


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
    clf = CatBoost().load_model(str(checkpoint))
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
        validation(args.cache, args.checkpoint, args.dest)
    elif args.action == "fit":
        train_ensemble(args.cache, args.checkpoint)
    else:
        predict(args.cache, args.data, args.dest, args.checkpoint, args.workers)
