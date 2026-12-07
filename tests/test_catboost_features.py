import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from src.tabular import build_model


class CatBoostFeaturesTest(unittest.TestCase):
    def test_categories_do_not_create_ctr_splits(self):
        # Больше 32 значений — в прежнем варианте CatBoost мог создавать CTR.
        x = pd.DataFrame({"brand": [f"b{i}" for i in range(48)] * 4, "price": [1.0] * 192})
        y = np.tile(np.arange(48) % 2, 4)
        config = {"categorical": ["brand"], "seed": 42, "catboost": {"iterations": 8, "depth": 3}}
        model = build_model("catboost", config, x.columns).fit(x, y)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.json"
            model[-1].save_model(str(path), format="json")
            tree_model = json.loads(path.read_text())
        self.assertFalse(tree_model["features_info"].get("ctrs"))
        self.assertFalse(tree_model["features_info"].get("categorical_features"))
        self.assertEqual(model[-1].get_cat_feature_indices(), [])
        changed = x.iloc[:5].copy()
        changed.iloc[1:, 0] = "unseen"
        self.assertEqual(model.predict_proba(x.iloc[:1])[0, 1], model.predict_proba(changed)[0, 1])


if __name__ == "__main__":
    unittest.main()
