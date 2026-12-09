import unittest

import numpy as np
import pandas as pd

from src.past import PastRates


class PastRatesTest(unittest.TestCase):
    def setUp(self):
        # Вторая сессия проходит через два блока; третья начинается в её последнем.
        self.keys = pd.DataFrame({
            "day_index": [0] * 5, "hour": [0, 1, 3, 3, 6], "minute": [59, 59, 0, 0, 10],
            "session_id": ["s0", "s1", "s1", "s2", "s3"],
            "request_id": ["r0", "r1", "r2", "r3", "r4"],
            "item_id": ["a", "a", "a", "a", "b"], "user_id": ["u"] * 5,
        }, index=list("ABCDE"))
        self.y = pd.Series([0, 1, 1, 0, 1], index=self.keys.index)

    def test_strict_minute_prefix_is_invariant(self):
        # C и D в одну минуту. E продолжает старые запрос и сессию в будущем.
        keys = self.keys.assign(category="x")
        keys.loc["E", ["session_id", "request_id"]] = ["s0", "r0"]
        minute = (keys.day_index * 24 + keys.hour) * 60 + keys.minute
        for mode in (None, "event", "snapshot"):
            def encode(k, y):
                return PastRates(20, interactions=True, recency=mode).fit_transform(k, y, 3)

            full = encode(keys, self.y)
            for row in keys.index:
                with self.subTest(row=row, mode=mode):
                    # Только более ранние показы и текущая строка без её настоящей метки.
                    prefix = keys.loc[minute.lt(minute[row]) | (keys.index == row)]
                    labels = self.y.loc[prefix.index].copy()
                    labels.loc[row] = 1 - labels.loc[row]
                    pd.testing.assert_series_equal(full.loc[row], encode(prefix, labels).loc[row])
            shuffled = keys.sample(frac=1, random_state=23)
            pd.testing.assert_frame_equal(full, encode(shuffled, self.y.loc[shuffled.index]).loc[keys.index])

    def test_repeated_pair_and_recency(self):
        keys = self.keys.assign(category=["x"] * 5)
        encoder = PastRates(20, interactions=True, recency="event")
        encoded = encoder.fit_transform(keys, self.y, block_hours=3)
        self.assertAlmostEqual(encoded.loc["C", "user_id_item_id_log_shows"], np.log1p(2))
        self.assertAlmostEqual(encoded.loc["C", "user_id_item_id_log_hours_since"], np.log1p(2))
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

    def test_frozen_snapshot_rejects_same_minute_and_past(self):
        encoder = PastRates(20).fit(self.keys, self.y)
        last = self.keys.iloc[[-1]]
        for minute in [9, 10]:
            with self.subTest(minute=minute), self.assertRaises(ValueError):
                encoder.transform(last.assign(minute=minute))
        encoder.transform(last.assign(minute=11))

    def test_inference_uses_frozen_fit(self):
        encoder = PastRates(20)
        encoder.fit_transform(self.keys, self.y, 3)
        test_keys = pd.DataFrame({"item_id": ["a", "z"], "user_id": ["u", "new"],
                                  "day_index": [1, 1], "hour": [0, 0], "minute": [0, 0]})
        result = encoder.transform(test_keys)
        self.assertAlmostEqual(result.loc[0, "item_id_log_shows"], np.log1p(4), places=6)
        self.assertTrue((result.loc[1] == 0).all())
        pd.testing.assert_frame_equal(result.iloc[:1], encoder.transform(test_keys.iloc[:1]))

    def test_delay_applies_to_clicks_only(self):
        def encode(labels):
            return PastRates(20, lag_minutes=90).fit_transform(self.keys, labels, 3)

        full = encode(self.y)
        changed = self.y.copy()
        changed.loc["B"] = 0
        columns = ["item_id_log_shows", "item_id_click_lift"]
        pd.testing.assert_series_equal(full.loc["C", columns], encode(changed).loc["C", columns])
        self.assertAlmostEqual(full.loc["C", "item_id_log_shows"], np.log1p(2))
        self.assertNotEqual(full.loc["E", "user_id_click_lift"], encode(changed).loc["E", "user_id_click_lift"])

    def test_counts_do_not_depend_on_labels(self):
        def encode(labels):
            return PastRates(20, clicks=False).fit_transform(self.keys, labels, 3)

        counts = encode(self.y)
        self.assertListEqual(list(counts), ["item_id_log_shows", "user_id_log_shows"])
        pd.testing.assert_frame_equal(counts, encode(1 - self.y))


if __name__ == "__main__":
    unittest.main()
