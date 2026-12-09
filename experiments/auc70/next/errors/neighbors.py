"""Оценка предложения по похожим объявлениям, известным к началу блока."""

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from prepare import ROOT
from src.history_features import load_embeddings
from src.past import absolute_minute
from src.stream_features import read_stream


BLOCK = 360
FEATURES = (
    "similar_best_cos", "similar_log_weight", "similar_price_delta", "similar_price_spread",
    "similar_cheaper_share", "similar_log_demand", "similar_demand_delta", "similar_recent_mean",
)


def offer_snapshot(packed, time, price, device, before):
    rows = (time < before) & np.isfinite(price)
    if not rows.any():
        return pd.DataFrame(columns=["price", "devices", "last"],
                            index=pd.Index([], dtype=np.int64))
    frame = pd.DataFrame({"offer": packed[rows], "price": price[rows],
                          "device": device[rows], "last": time[rows]})
    return frame.groupby("offer", sort=True).agg(price=("price", "mean"),
                                                devices=("device", "nunique"), last=("last", "max"))


def candidate_vectors(catalog):
    width = catalog.shape[1] // 2
    fields = []
    for i, weight in enumerate((.65, .35)):
        values = catalog[:, i * width:i * width + 32]
        norm = np.linalg.norm(values, axis=1)
        fields.append(np.sqrt(weight) * (values / np.maximum(norm[:, None], 1e-8)))
    return np.column_stack(fields).astype(np.float32)


def nearest(offers, reference, codes, raw, device):
    indices = torch.as_tensor(reference, device=device)
    searchable = codes[indices]
    take = min(64, len(reference))
    similarities, positions = [], []
    for start in range(0, len(offers), 384):
        query = torch.as_tensor(offers[start:start+384], device=device)
        coarse = codes[query] @ searchable.T
        coarse = coarse.masked_fill(query[:, None] == indices[None, :], -2.)
        _, k = coarse.topk(take, dim=1)
        selected = indices[k]
        values = []
        valid = []
        for weight, vectors in zip((.65, .35), raw):
            left = vectors[query]
            right = vectors[selected]
            present = (left.abs().sum(1) > 0)[:, None] & (right.abs().sum(2) > 0)
            values.append(weight * (left[:, None] * right).sum(2) * present)
            valid.append(weight * present)
        denominator = sum(valid)
        similarity = sum(values) / denominator.clamp_min(1e-6)
        similarity = similarity.masked_fill((selected == query[:, None]) | (denominator == 0), -2.)
        top, order = similarity.topk(min(24, take), dim=1)
        similarities.append(top.cpu().numpy())
        positions.append(k.gather(1, order).cpu().numpy())
    return np.concatenate(similarities), np.concatenate(positions)


def summarize(sim, positions, refs, own, price, inverse, block):
    weights = np.exp((sim - 1.) / .07) * (sim >= .65)
    totals = weights.sum(axis=1)
    valid = totals > 0
    ratio = np.divide(weights, totals[:, None], out=np.zeros_like(weights), where=valid[:, None])
    ref_price = refs["price"].to_numpy()[positions]
    mean_price = (ratio * ref_price).sum(axis=1)
    spread = np.sqrt((ratio * (ref_price - mean_price[:, None]) ** 2).sum(axis=1))
    demand = (ratio * np.log1p(refs["devices"].to_numpy()[positions])).sum(axis=1)
    recency = (ratio * np.log1p(block - refs["last"].to_numpy()[positions])).sum(axis=1)
    cheap = (ratio[inverse] * (ref_price[inverse] < price[:, None])).sum(axis=1)
    columns = [
        sim.max(axis=1)[inverse], np.log1p(totals)[inverse], price - mean_price[inverse],
        spread[inverse], cheap, demand[inverse], np.log1p(own)[inverse] - demand[inverse], recency[inverse],
    ]
    values = np.column_stack(columns)
    values[~valid[inverse]] = np.nan
    values[~np.isfinite(price), 4] = np.nan
    return values.astype(np.float32)


def features(keys, ids, item_ids, catalog, modalities, device):
    time = absolute_minute(keys).to_numpy()
    item = item_ids.get_indexer(keys.item_id) + 1
    market = keys.groupby(["category", "subcategory"], sort=False, dropna=False).ngroup().to_numpy(np.int64)
    width = len(catalog)
    packed = market * width + item
    user, _ = pd.factorize(keys.user_id, use_na_sentinel=False)
    price = np.log1p(keys.price.to_numpy(dtype=np.float64))
    target = keys.index.get_indexer(ids)
    blocks = time[target] // BLOCK * BLOCK
    codes = torch.as_tensor(candidate_vectors(catalog), device=device)
    raw = [torch.as_tensor(np.vstack((np.zeros((1, vectors.shape[1]), np.float32), vectors)), device=device)
           for vectors, _ in modalities.values()]
    values = np.full((len(ids), len(FEATURES)), np.nan, np.float32)
    for begin in np.unique(blocks):
        refs = offer_snapshot(packed, time, price, user, begin)
        by_market = {name: ref[ref.index % width > 0] for name, ref in refs.groupby(refs.index // width)}
        block_rows = np.flatnonzero(blocks == begin)
        for name in np.unique(market[target[block_rows]]):
            reference = by_market.get(name)
            if reference is None or len(reference) < 2:
                continue
            mask = (market[target[block_rows]] == name) & (item[target[block_rows]] > 0)
            q = block_rows[mask]
            if not len(q):
                continue
            row = target[q]
            query, inverse = np.unique(packed[row], return_inverse=True)
            sim, positions = nearest(query % width, reference.index.to_numpy(np.int64) % width, codes, raw, device)
            own = reference["devices"].reindex(query).fillna(0).to_numpy()
            values[q] = summarize(sim, positions, reference, own, price[row], inverse, begin)
        print(int(begin), len(block_rows), len(refs), int(np.isfinite(values[block_rows, 0]).sum()), flush=True)
    return pd.DataFrame(values, index=ids, columns=FEATURES)


def inputs(split):
    data = Path(os.environ.get("AVITO_DATA_DIR", "data"))
    keys, ids = read_stream(data, split)
    item_ids, modalities = load_embeddings(data)
    catalog = np.load(ROOT / "catalog.npy")
    assert len(catalog) == len(item_ids) + 1
    return keys, ids, item_ids, catalog, modalities


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("train", "val"), required=True)
    args = parser.parse_args()
    values = features(*inputs(args.split), "mps" if torch.backends.mps.is_available() else "cpu")
    for base, output in (("cold_market_tree", "errors_neighbors"), ("cold_market", "errors_neighbors_net")):
        original = pd.read_parquet(ROOT / f"{base}-{args.split}.parquet")
        assert original.index.equals(values.index)
        original.join(values).to_parquet(ROOT / f"{output}-{args.split}.parquet")


if __name__ == "__main__":
    main()
