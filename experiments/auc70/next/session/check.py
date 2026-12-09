"""Проверка префикса истории и заполнения пустых токенов."""

import numpy as np
import pandas as pd
import torch

from next.session.appeal import FIELDS, appeal_features
from next.session.models import ExpertScorer, SequenceScorer, SplineScorer, sample_prefix
from prepare import recent_sequences


def check_history():
    ids = np.array([[7, 6, 5, 4, 0], [3, 2, 0, 0, 0]], dtype=np.int32)
    ages = np.array([[1, 2, 3, 4, 0], [1, 2, 0, 0, 0]], dtype=np.float32)
    lengths = np.array([4, 2])
    rng = np.random.default_rng(42)
    for _ in range(12):
        visits, gap, target = sample_prefix(ids, ages, lengths, rng)
        for i in range(len(ids)):
            rank = np.flatnonzero(ids[i] == target[i]).item()
            earlier = slice(rank + 1, lengths[i])
            np.testing.assert_array_equal(visits[i, visits[i] > 0], ids[i, earlier])
            np.testing.assert_array_equal(gap[i, gap[i] > 0], ages[i, earlier])

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    torch.manual_seed(42)
    catalog = torch.randn((8, 10), device=device)
    item = torch.tensor([7, 3, 1], device=device)
    sequence = torch.tensor([[4, 5, 0], [3, 0, 0], [0, 0, 0]], device=device)
    time = torch.tensor([[1., 2., 0.], [1., 0., 0.], [0., 0., 0.]], device=device)
    dense = torch.rand((3, 2), device=device)
    category = torch.zeros((3, 1), dtype=torch.long, device=device)
    attention = SequenceScorer(2, [2], 10).to(device)
    columns = pd.Index(["price", "seller_rating"])
    spline = SplineScorer(dense.cpu().numpy(), columns, [2], 10).to(device)
    expert = ExpertScorer(dense.cpu().numpy(), columns, [2], 10).to(device)
    for model in (attention, spline, expert):
        args = (dense, category, item, sequence, time, sequence, time, torch.zeros_like(time), catalog)
        model(*args).mean().backward()
        assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
        model.eval()
        with torch.inference_mode():
            changed = time.masked_fill(sequence.eq(0), 100.)
            actual = model(dense, category, item, sequence, changed, sequence, changed, args[-2], catalog)
            torch.testing.assert_close(actual, model(*args))
    print(f"Префиксы, пустые токены и градиенты проверены на {device}.")


def check_shows():
    keys = pd.DataFrame({"day_index": 0, "hour": 0, "minute": [0, 1, 1, 2],
                         "user_id": [1, 1, 1, 1], "session_id": 1, "item_id": [1, 2, 3, 4]})
    item_ids = pd.Index([1, 2, 3, 4])
    current = pd.Index([1])
    result = recent_sequences(keys, current, item_ids)
    assert result[0][0, 0] == 1 and np.count_nonzero(result[0]) == 1
    for before, after in zip(result, recent_sequences(keys.iloc[:2], current, item_ids)):
        np.testing.assert_array_equal(before, after)


def check_appeal():
    keys = pd.DataFrame({"day_index": 0, "hour": [0, 0, 1, 3, 6, 9], "minute": 0,
                         "item_id": [1, 1, 2, 2, 2, 2], "category": "bags"})
    fields = pd.DataFrame(1., index=keys.index, columns=FIELDS)
    y = pd.Series([0, 0, 1, 0, 0, 0])
    baseline = appeal_features(keys, fields, y)
    changed = y.copy()
    changed.iloc[3:] = 1
    result = appeal_features(keys, fields, changed)
    pd.testing.assert_frame_equal(baseline.iloc[:5], result.iloc[:5])
    assert not np.isclose(baseline.appeal_item_lift.iloc[5], result.appeal_item_lift.iloc[5])
    assert np.isclose(baseline.appeal_item_support.iloc[4], np.log1p(1))
    assert np.isclose(baseline.appeal_peer_support.iloc[4], np.log1p(2))
    held_out = appeal_features(keys, fields, y.iloc[:4])
    pd.testing.assert_frame_equal(held_out, baseline)
    print("Та же минута, будущие показы и недоступные метки исключены.")


if __name__ == "__main__":
    check_history()
    check_shows()
    check_appeal()
