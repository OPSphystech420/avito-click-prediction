"""Сравнение с похожими товарами из более ранних показов этого устройства."""

import argparse

import numpy as np
import pandas as pd

from cold.history_profile import maximum, mean
from feed.feed_position import earlier_rows
from neighbors import inputs
from prepare import ROOT
from src.history_features import BATCH_SIZE
from src.past import absolute_minute
from src.stream_features import SPLITS


NAMES = ("log_alternatives", "best_cosine", "price_delta", "cheaper_share", "mean_log_age",
         "same_session_share", "log_weight", "recent_price_delta", "past_price_delta")


def compare(keys, ids, item_ids, modalities):
    minute = absolute_minute(keys).to_numpy()
    stride = int(minute.max()) + 1
    _, lower, upper, packed = earlier_rows(keys, minute, stride, ["user_id", "category", "subcategory"])
    item = item_ids.get_indexer(keys.item_id) + 1
    order = np.lexsort((keys.session_id.to_numpy(), item, packed))
    price = np.log1p(keys.price.to_numpy(dtype=np.float64))
    session, _ = pd.factorize(keys.session_id, use_na_sentinel=False)
    target = keys.index.get_indexer(ids)
    output = np.full((len(ids), len(NAMES)), np.nan, np.float32)
    for start in range(0, len(ids), BATCH_SIZE):
        end = min(start + BATCH_SIZE, len(ids))
        pick = target[start:end]
        at = upper[pick, None] - np.arange(1, 33)
        old = order[at.clip(0)]
        valid = (at >= lower[pick, None]) & (item[pick, None] != item[old]) & (item[old] > 0) & (item[pick, None] > 0)
        rows, slot = np.nonzero(valid)
        source = old[rows, slot]
        _, unique = np.unique(rows * (len(item_ids) + 1) + item[source], return_index=True)
        rows, source = rows[unique], source[unique]
        left, right = item[pick[rows]] - 1, item[source] - 1
        numerator = np.zeros(len(rows), np.float32)
        weights = np.zeros(len(rows), np.float32)
        for weight, (vector, available) in zip((.65, .35), modalities.values()):
            ok = available[left] & available[right]
            numerator[ok] += weight * np.einsum("ij,ij->i", vector[left[ok]], vector[right[ok]])
            weights[ok] += weight
        ok = (weights > 0) & np.isfinite(price[source]) & np.isfinite(price[pick[rows]])
        cosine = numerator[ok] / weights[ok]
        rows, source = rows[ok], source[ok]
        target_rows = pick[rows]
        gap = minute[target_rows] - minute[source]
        assert (gap > 0).all()
        mass = np.exp((cosine - 1) / .07) * (cosine >= .65)
        delta = price[target_rows] - price[source]
        same = session[target_rows] == session[source]
        recent = gap <= 60
        size = len(pick)
        output[start:end] = np.column_stack((
            np.log1p(np.bincount(rows, minlength=size)), maximum(rows, cosine, size),
            mean(rows, delta, size, mass), mean(rows, delta > 0, size, mass),
            mean(rows, np.log1p(gap), size, mass), mean(rows, same, size, mass),
            np.log1p(np.bincount(rows, mass, minlength=size)),
            mean(rows[recent], delta[recent], size, mass[recent]),
            mean(rows[~recent], delta[~recent], size, mass[~recent]),
        ))
    return pd.DataFrame(output, index=ids, columns=[f"alternatives_{name}" for name in NAMES])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=SPLITS, required=True)
    args = parser.parse_args()
    keys, ids, item_ids, _, modalities = inputs(args.split)
    values = compare(keys, ids, item_ids, modalities)
    for base, output in (
        ("cold_market_tree", "errors_alternatives"), ("errors_neighbors", "errors_both"),
        ("errors_neighbors_net", "errors_both_net"),
    ):
        original = pd.read_parquet(ROOT / f"{base}-{args.split}.parquet")
        assert original.index.equals(values.index)
        original.join(values).to_parquet(ROOT / f"{output}-{args.split}.parquet")
    print(args.split, len(ids), int(values["alternatives_best_cosine"].notna().sum()), flush=True)


if __name__ == "__main__":
    main()
