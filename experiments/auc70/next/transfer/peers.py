"""Посещаемость и CTR похожих объявлений по доступному прошлому."""

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import MiniBatchKMeans

from feed.feed_position import earlier_rows
from prepare import ROOT
from src.past import absolute_minute
from src.stream_features import SPLITS, read_stream

ACTIVITY = ["history_count", "stream_user_log_shows", "stream_session_log_request_distinct"]
LAG = 180
WINDOWS = (30, 360, 1440)
RATE_GROUPS = {
    "text": ["category", "text"],
    "image": ["category", "image"],
    "text_cohort": ["category", "text", "cohort"],
    "item_cohort": ["item_id", "cohort"],
    "item_hours": ["item_id", "daypart"],
}


def catalog_groups(data):
    items = pd.Index(pd.read_parquet(data / "item_embeddings.parquet", columns=["item_id"]).item_id)
    vectors = np.load(ROOT / "catalog.npy")
    assert len(vectors) == len(items) + 1
    groups = {}
    for name, block in zip(("text", "image"), np.hsplit(vectors, 2)):
        present = block[:, -1] > 0
        points = block[present, :24]
        model = MiniBatchKMeans(n_clusters=96, batch_size=4096, random_state=42, n_init=3)
        values = np.zeros(len(block), np.int16)
        values[present] = model.fit_predict(points) + 1
        groups[name] = values
    return items, groups


def exposures(rows):
    minute = rows["minute"].to_numpy() + max(WINDOWS)
    stride = int(minute.max()) + 1
    values = {}
    for name in ("text", "image"):
        market = [name, "category"]
        for scope, fields, windows in (
            ("market", market, WINDOWS), ("user", [name, "user_id"], WINDOWS[1:]),
            ("session", [name, "session_id"], WINDOWS[:2]), ("cohort", market + ["cohort"], WINDOWS[1:]),
        ):
            order, _, end, packed = earlier_rows(rows, minute, stride, fields)
            observed = packed[order]
            for window in windows:
                count = end - np.searchsorted(observed, packed - window)
                values[f"{name}_{scope}_shows_{window}"] = np.log1p(count)
    return pd.DataFrame(values, index=rows.index, dtype=np.float32)


def historical_rates(rows, y, targets):
    selected = rows.index.get_indexer(targets)
    fit = rows.index.get_indexer(y.index)
    assert (selected >= 0).all() and (fit >= 0).all()
    time = rows.minute.to_numpy()
    cutoff = np.maximum(0, time[selected] // 180 * 180 - LAG)
    stride = int(time.max()) + 1
    outcome = y.to_numpy(np.int64)
    order = np.argsort(time[fit], kind="stable")
    available = np.searchsorted(time[fit][order], cutoff)
    clicked = np.r_[0, np.cumsum(outcome[order])]
    prior = (clicked[available] + 1.) / (available + 2.)
    result = {}
    for name, fields in RATE_GROUPS.items():
        code = rows.groupby(fields, sort=False, dropna=False, observed=True).ngroup().to_numpy(np.int64)
        packed = code[fit] * stride + time[fit]
        order = np.argsort(packed, kind="stable")
        observed = packed[order]
        origin = code[selected] * stride
        end = np.searchsorted(observed, origin + cutoff)
        start = np.searchsorted(observed, origin)
        clicked = np.r_[0, np.cumsum(outcome[order])]
        count = end - start
        rate = (clicked[end] - clicked[start] + 30. * prior) / (count + 30.)
        result[f"{name}_log_support"] = np.log1p(count)
        result[f"{name}_click_lift"] = np.log(rate / (1 - rate)) - np.log(prior / (1 - prior))
    return pd.DataFrame(result, index=targets, dtype=np.float32)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=SPLITS, required=True)
    split = parser.parse_args().split
    data = Path(os.environ.get("AVITO_DATA_DIR", "data")).expanduser()
    keys, ids = read_stream(data, split)
    items, groups = catalog_groups(data)
    activity = pd.concat([
        pd.read_parquet(ROOT / f"base-{name}.parquet", columns=ACTIVITY)
        for name in SPLITS[:SPLITS.index(split) + 1]
    ]).loc[keys.index]
    positions = items.get_indexer(keys.item_id) + 1
    cohort = (activity.history_count.gt(0).astype("uint8")
              + 2 * activity.stream_user_log_shows.gt(0).astype("uint8")
              + 4 * activity.stream_session_log_request_distinct.gt(0).astype("uint8"))
    rows = keys[["item_id", "user_id", "session_id", "category"]].assign(
        minute=absolute_minute(keys), daypart=keys.hour // 6, cohort=cohort,
        **{name: values[positions] for name, values in groups.items()},
    )
    exposures(rows).loc[ids].to_parquet(ROOT / f"peer-exposures-{split}.parquet")
    rows.loc[ids].to_parquet(ROOT / f"peer-context-{split}.parquet")
    print(split, len(ids), "показов с контекстом похожих товаров", flush=True)


if __name__ == "__main__":
    main()
