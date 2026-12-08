import tempfile
import unittest
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from src.history_features import FEATURE_COLUMNS, verify_keys, write_features


class HistoryFeaturesTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.data = Path(temp.name)
        self.output = self.data / "artifacts"
        vector_type = pa.list_(pa.float16(), 2)
        pq.write_table(pa.table({
            "item_id": ["a", "b", "c", "zero"],
            "text_embedding": pa.array([[1, 0], [0, 2], [-3, 0], [0, 0]], type=vector_type),
            "image_embedding": pa.array([[1, 0], [0, 0], [0, 2], [0, 0]], type=vector_type),
        }), self.data / "item_embeddings.parquet")
        viewed = [["a", "a", "b", "c", "missing", "zero"], ["a"], ["a"], [], None]
        histories = [[{"item_id": item} for item in ids] if ids is not None else None for ids in viewed]
        self.source = self.data / "train.parquet"
        self.table = pa.table({
            "row_id": pa.array([4, 2, 1, 3, 5], type=pa.int32()),
            "item_id": ["a", "b", "missing", "c", "a"],
            "history": histories,
        })
        pq.write_table(self.table, self.source)

    def test_artifact_keeps_order_and_excludes_invalid_pairs(self):
        path = write_features(self.data, self.output, "train", batch_size=2)
        features = pq.read_table(path)
        self.assertEqual(features.column_names, ["row_id", *FEATURE_COLUMNS])
        self.assertTrue(features["row_id"].equals(self.table["row_id"]))
        text, image = (features[name].to_numpy() for name in FEATURE_COLUMNS)
        np.testing.assert_allclose(text, [0.25, 0, np.nan, np.nan, np.nan])
        np.testing.assert_allclose(image, [2 / 3, np.nan, np.nan, np.nan, np.nan])

    def test_check_rejects_repeated_source_key(self):
        duplicate = self.table.take([0, 0])
        pq.write_table(duplicate, self.source)
        with self.assertRaisesRegex(ValueError, "уникальные row_id"):
            verify_keys(self.source, self.source)


if __name__ == "__main__":
    unittest.main()
