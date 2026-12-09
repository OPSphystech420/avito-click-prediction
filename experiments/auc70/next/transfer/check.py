"""Проверка времени для счетчиков и CTR похожих объявлений."""

import numpy as np
import pandas as pd
import torch

from peers import exposures, historical_rates
from shared_head import SharedHead


def main():
    rows = pd.DataFrame({
        "minute": [0, 130, 179, 180, 360, 360, 540], "text": [1] * 7, "image": [1] * 7,
        "category": ["x"] * 7, "cohort": [1] * 7, "daypart": [0] * 7,
        "item_id": ["a", "a", "b", "b", "a", "b", "b"], "user_id": ["u"] * 7, "session_id": ["s"] * 7,
    }, index=list("ABCDEFG"))
    labels = pd.Series([1, 0, 0, 1, 0, 1, 0], index=rows.index)
    valid = rows.index[rows.minute.lt(360) | rows.index.isin(["E"])]
    picked = pd.Index(["E"])
    pd.testing.assert_frame_equal(exposures(rows).loc[picked], exposures(rows.loc[valid[::-1]]).loc[picked])
    p = historical_rates(rows, labels, rows.index)
    other = labels.copy()
    other.loc["D"] = 0
    q = historical_rates(rows, other, rows.index)
    pd.testing.assert_series_equal(p.loc["E"], q.loc["E"])
    assert p.loc["G", "item_cohort_click_lift"] != q.loc["G", "item_cohort_click_lift"]
    np.testing.assert_allclose(p.loc["E", "text_log_support"], np.log1p(3))
    output = SharedHead(10).eval()(torch.ones(6, 10))
    assert output.shape == (6, 4) and torch.isfinite(output).all()
    print("Временные границы и форма прогноза совпали.")


if __name__ == "__main__":
    main()
