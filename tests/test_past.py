import unittest

import numpy as np
import pandas as pd

from src.past import PastRates


class PastRatesTest(unittest.TestCase):
    def setUp(self):
        # Вторая сессия проходит через два блока; третья начинается в её последнем.
        self.keys = pd.DataFrame({
            "day_index": [0] * 5, "hour": [0, 1, 3, 3, 6],
            "session_id": ["s0", "s1", "s1", "s2", "s3"],
            "request_id": ["r0", "r1", "r2", "r3", "r4"],
            "item_id": ["a", "a", "a", "a", "b"], "user_id": ["u"] * 5,
        }, index=list("ABCDE"))
        self.y = pd.Series([0, 1, 1, 0, 1], index=self.keys.index)

    def test_only_closed_earlier_blocks(self):
        values = PastRates(20).fit_transform(self.keys, self.y, block_hours=3)
        self.assertTrue((values.loc[["A", "B"]] == 0).all().all())
        expected = PastRates(20).fit(self.keys.iloc[:1], self.y.iloc[:1])
        pd.testing.assert_frame_equal(values.loc[["C", "D"]], expected.transform(self.keys.loc[["C", "D"]]))
        changed = self.y.copy()
        changed.loc[["B", "C", "D", "E"]] = 1 - changed.loc[["B", "C", "D", "E"]]
        other = PastRates(20).fit_transform(self.keys, changed, 3)
        pd.testing.assert_frame_equal(values.iloc[:4], other.iloc[:4])

    def test_repeated_pair_and_recency(self):
        keys = self.keys.assign(category=["x"] * 5)
        encoder = PastRates(20, interactions=True, recency="event")
        encoded = encoder.fit_transform(keys, self.y, block_hours=3)
        self.assertAlmostEqual(encoded.loc["C", "user_id_item_id_log_shows"], np.log1p(1))
        self.assertAlmostEqual(encoded.loc["C", "user_id_item_id_log_hours_since"], np.log1p(3))
        self.assertEqual(encoded.loc["E", "user_id_item_id_log_hours_since"], -1)
        future = keys.iloc[[0]].assign(day_index=1, hour=0)
        scored = encoder.transform(future)
        self.assertAlmostEqual(scored.iloc[0]["user_id_item_id_log_hours_since"], np.log1p(21))

    def test_snapshot_age_does_not_depend_on_scoring_time(self):
        keys = self.keys.assign(category="x")
        encoder = PastRates(20, interactions=True, recency="snapshot").fit(keys, self.y)
        a = encoder.transform(keys.iloc[:1].assign(day_index=1))
        b = encoder.transform(keys.iloc[:1].assign(day_index=3))
        pd.testing.assert_frame_equal(a, b)
        self.assertAlmostEqual(a.iloc[0]["item_id_log_hours_since"], np.log1p(4))

    def test_request_crossing_block(self):
        keys = self.keys.copy()
        keys["session_id"] = keys.index
        keys.loc[["B", "C"], "request_id"] = "shared"
        values = PastRates(20).fit_transform(keys, self.y, 3)
        self.assertAlmostEqual(values.loc["D", "item_id_log_shows"], np.log1p(1))

    def test_inference_uses_frozen_fit(self):
        encoder = PastRates(20)
        encoder.fit_transform(self.keys, self.y, 3)
        test_keys = pd.DataFrame({"item_id": ["a", "z"], "user_id": ["u", "new"]})
        result = encoder.transform(test_keys)
        self.assertAlmostEqual(result.loc[0, "item_id_log_shows"], np.log1p(4), places=6)
        self.assertTrue((result.loc[1] == 0).all())
        pd.testing.assert_frame_equal(result.iloc[:1], encoder.transform(test_keys.iloc[:1]))


if __name__ == "__main__":
    unittest.main()
