"""Small tests that do not need the public Parquet files."""

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import polars as pl

from model import ITEM, LABEL, NREL, RANK, ROOT, WIDTH, evaluate


class MetricTests(unittest.TestCase):
    def test_missed_positives_and_ties(self):
        rows = np.zeros((5, WIDTH), dtype=np.int32)
        rows[:, RANK] = [1, 2, 3, 1, 2]
        rows[:, LABEL] = [0, 1, 0, 0, 0]
        rows[:, NREL] = [2, 2, 2, 1, 1]
        ndcg, recall, at10 = evaluate(rows, np.array([3, 3, 1, 1, 4]))
        discount = 1 / np.log2(3)
        np.testing.assert_allclose(ndcg, [discount / (1 + discount), 0])
        np.testing.assert_allclose(recall, [0.5, 0])
        np.testing.assert_allclose(at10, [0.5, 0])

    def test_eleventh_item_only_counts_for_retrieval(self):
        rows = np.zeros((11, WIDTH), dtype=np.int32)
        rows[:, RANK] = np.arange(1, 12)
        rows[:, NREL] = 1
        rows[-1, LABEL] = 1
        ndcg, recall, at10 = evaluate(rows, -rows[:, RANK])
        self.assertEqual((ndcg[0], recall[0], at10[0]), (0, 1, 0))


class EndToEndTests(unittest.TestCase):
    def test_future_changes_labels_only(self):
        """Changing activity at or after T may not change scores or retrieval."""
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp)
            compiler = os.environ.get("CXX", "c++")
            subprocess.run(
                [
                    compiler,
                    "-std=c++17",
                    "-pthread",
                    ROOT / "candidates.cpp",
                    "-o",
                    cache / "candidates",
                ],
                check=True,
            )
            np.array([1], dtype="<i4").tofile(cache / "categories.bin")
            np.array([(0, i, 1) for i in [1, 2, 3, 4]], dtype="<i4").tofile(cache / "items.bin")
            (cache / "queries.bin").touch()
            cutoff = -86400

            def snapshot(target, delay):
                # Event records: buyer, listing, timestamp, 4*location+action, next view.
                future = cutoff + delay
                events = [
                    (1, 4, cutoff - 1000, 6, cutoff - 80),
                    (1, 2, cutoff - 80, 4, cutoff - 60),
                    (1, 1, cutoff - 60, 4, future),
                    (1, target, future, 4, 0),
                    (1, target, future + 10, 6, 0),
                    (2, 1, cutoff - 180, 4, future),
                    (2, target, future, 4, 0),
                ]
                np.array([0, len(events)], dtype="<i4").tofile(cache / "offsets.bin")
                np.array(events, dtype="<i4").tofile(cache / "events.bin")
                data = subprocess.check_output([cache / "candidates", cache, "1", "1"])
                return np.frombuffer(data, dtype="<i4").reshape(-1, WIDTH)

            a, b = snapshot(2, 0), snapshot(3, 3600)
            self.assertEqual(set(a[:, ITEM]), {2, 3})
            self.assertEqual(a[a[:, LABEL] == 1, ITEM].tolist(), [2])
            self.assertEqual(b[b[:, LABEL] == 1, ITEM].tolist(), [3])
            np.testing.assert_array_equal(np.delete(a, LABEL, axis=1), np.delete(b, LABEL, axis=1))

    def test_tiny_catalog(self):
        # Listing 3 changed region. A message on its previous region still blocks it.
        # Listing 4 has only a view and remains eligible. Query b has no alternatives.
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp)
            catalog = pl.DataFrame(
                {
                    "item_id": [-2, 3, 4, 5, 6, 7],
                    "microcat_id": [1, 1, 1, 1, 2, 1],
                    "region_id": [10, 10, 10, 10, 10, 20],
                    "location_id": [8, 8, 8, 8, 8, 9],
                }
            )
            events = pl.DataFrame(
                {
                    "user_id": [42, 42, 42, 42, 51],
                    "item_id": [3, 4, 90, -2, 7],
                    "event_type": ["first_text_message", "view", "favorite", "view", "view"],
                    "event_time_offset_us": [-5000000, -4000000, -3000000, -2000000, -1000000],
                    "microcat_id": [1, 1, 1, 1, 1],
                    "region_id": [20, 10, 10, 10, 20],
                    "location_id": [9, 8, 8, 8, 9],
                }
            )
            requests = pl.DataFrame(
                {
                    "request_id": ["b", "a"],
                    "user_id": [51, 42],
                    "anchor_item_id": [7, -2],
                    "anchor_view_offset_us": [-1000000, -2000000],
                }
            )
            for name, frame in [
                ("catalog", catalog),
                ("history", events),
                ("requests", requests.tail(1)),
                ("requests_extra", requests),
            ]:
                frame.write_parquet(data / f"{name}.parquet")
            subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "run.py"),
                    "--data",
                    tmp,
                    "--out",
                    tmp,
                    "--workers",
                    "2",
                ],
                check=True,
            )
            small = (data / "answer.csv").read_text().splitlines()
            full = (data / "answer_extra.csv").read_text().splitlines()
            self.assertEqual(full[0], "request_id,item_ids")
            self.assertEqual(full[1], "b,")
            self.assertEqual(small[1], full[2])
            self.assertEqual(set(small[1].split(",")[1].split()), {"4", "5"})


if __name__ == "__main__":
    unittest.main()
