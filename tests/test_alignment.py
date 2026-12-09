"""Регрессии на границе таблицы показов и признаков истории."""

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.tabular import load_split


class HistoryAlignmentTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.history = self.root / "history"
        self.history.mkdir()
        self.config = {"categorical": ["category"],
                       "numeric": ["history_count", "seller_rating", "seller_reviews"], "log1p": []}
        self.rows = pd.DataFrame({
            "row_id": ["a", "b"], "category": ["bags", "chairs"], "hour": [0, 3],
            "history_count": [1, 0], "seller_reviews": [0, None], "seller_rating": [None, 5],
        })
        self.rows.to_parquet(self.root / "test.parquet", index=False)

    def test_alignment_of_unlabeled_rows(self):
        pd.DataFrame({"row_id": ["b", "a"], "hist_text_cos_mean": [None, 0.8]}).to_parquet(
            self.history / "test.parquet", index=False)
        x, target = load_split(self.root, self.history, "test", self.config, ["hist_text_cos_mean"])
        self.assertIsNone(target)
        self.assertEqual(list(x.index), ["a", "b"])
        self.assertEqual(x.loc["a", "hist_text_cos_mean"], 0.8)
        self.assertTrue(pd.isna(x.loc["b", "hist_text_cos_mean"]))

    def test_validation_features_can_be_read_without_labels(self):
        self.rows.to_parquet(self.root / "val.parquet", index=False)
        x, target = load_split(self.root, self.history, "val", self.config, [], read_target=False)
        self.assertIsNone(target)
        self.assertEqual(list(x.index), ["a", "b"])

    def test_rejects_replaced_or_repeated_row(self):
        for ids in (["a", "c"], ["a", "a"]):
            with self.subTest(ids=ids):
                pd.DataFrame({"row_id": ids, "hist_text_cos_mean": [0.1, 0.2]}).to_parquet(
                    self.history / "test.parquet", index=False)
                with self.assertRaises(ValueError):
                    load_split(self.root, self.history, "test", self.config, ["hist_text_cos_mean"])


if __name__ == "__main__":
    unittest.main()
