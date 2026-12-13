"""One-command entry point. The default uses the bundled CatBoost model."""

import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TRAIN_DAYS = (2, 3, 4, 5, 7, 9, 12)


def call(*cmd, stdout=None):
    print("+", *cmd, flush=True)
    subprocess.run([str(x) for x in cmd], stdout=stdout, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data", required=True, type=Path, help="directory with four parquet files"
    )
    parser.add_argument("--out", type=Path, default=Path("result"))
    parser.add_argument(
        "--retrain", action="store_true", help="evaluate and refit on historical cutoffs"
    )
    parser.add_argument("--workers", type=int, default=4, choices=range(1, 9))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if sys.byteorder != "little":
        parser.error("Use a little-endian CPU")
    os.environ.setdefault("POLARS_MAX_THREADS", "5")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    py = sys.executable
    with tempfile.TemporaryDirectory(dir=args.out) as temp:
        cache = Path(temp).resolve()
        for name in ("index", "candidates"):
            call(
                os.environ.get("CXX", "c++"),
                "-std=c++17",
                "-O3",
                "-ffp-contract=off",
                "-pthread",
                ROOT / f"{name}.cpp",
                "-o",
                cache / name,
            )
        call(py, ROOT / "prepare.py", args.data, cache)
        call(cache / "index", cache)
        (cache / "history.bin").unlink()
        model = [py, ROOT / "model.py"]
        checkpoint = ROOT / "ranker.cbm"
        if args.retrain:
            for name, days in [("valid", (1,)), ("train", TRAIN_DAYS)]:
                with (cache / f"{name}.bin").open("wb") as file:
                    call(cache / "candidates", cache, args.workers, *days, stdout=file)
            call(*model, "validate", "--cache", cache)
            (cache / "validation.json").replace(args.out / "validation.json")
            checkpoint = args.out / "refit.cbm"
            call(*model, "fit", "--cache", cache, "--checkpoint", checkpoint)
        call(
            *model,
            "predict",
            "--cache",
            cache,
            "--data",
            args.data,
            "--dest",
            args.out,
            "--checkpoint",
            checkpoint,
            "--workers",
            args.workers,
        )
        call(
            py, ROOT / "check.py", args.data, args.out / "answer.csv", args.out / "answer_extra.csv"
        )


if __name__ == "__main__":
    main()
