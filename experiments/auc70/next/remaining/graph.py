"""LightGCN на просмотрах и доступных кликах предыдущих блоков."""

import argparse
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from choose import CUTS
from experiment import datasets
from next.collaborative import affinity
from prepare import ROOT
from src.past import absolute_minute

BLOCK = 360
LAG = 180
WIDTH = 24
SEQUENCE_FIELDS = ("items", "visits", "visit_age", "recent", "recent_age")


def sparse_graph(user, item, user_count, item_count):
    u_degree = np.bincount(user, minlength=user_count).astype(np.float32)
    i_degree = np.bincount(item, minlength=item_count).astype(np.float32)
    weights = (u_degree[user] * i_degree[item]) ** -.5
    right = item + user_count
    a = np.stack((np.r_[user, right], np.r_[right, user]))
    size = user_count + item_count
    adj = torch.sparse_coo_tensor(torch.from_numpy(a), torch.from_numpy(np.tile(weights, 2)),
                                  (size, size), check_invariants=True).coalesce()
    return adj, u_degree, i_degree


def propagate(adj, embedding):
    first = torch.sparse.mm(adj, embedding)
    second = torch.sparse.mm(adj, first)
    return (embedding + first + second) / 3.


def view_edges(time, user, items, views, first, clicked, before, available):
    seen = first[time[first] < before]
    known = views[seen, :8]
    row, slot = np.nonzero(known)
    mature = (time < available) & (items != 0)
    yes, no = mature & (clicked == 1), mature & (clicked == 0)
    positive = np.column_stack((np.r_[user[seen[row]], user[yes]], np.r_[known[row, slot], items[yes]]))
    negative = np.column_stack((user[no], items[no]))
    return positive, negative


def train_graph(positive, negative, catalog, steps, seed=42):
    rng = np.random.default_rng(seed)
    users, origin = np.unique(positive[:, 0], return_inverse=True)
    negative = negative[np.isin(negative[:, 0], users)]
    items = np.unique(np.r_[positive[:, 1], negative[:, 1]])
    pos_item = np.searchsorted(items, positive[:, 1])
    item_count = len(items)
    if item_count <= 1:
        raise ValueError("В графе нужно хотя бы два объявления")
    pairs = np.unique(origin * item_count + pos_item)
    u, i = np.divmod(pairs, item_count)
    adj, user_degree, item_degree = sparse_graph(u, i, len(users), item_count)
    order = np.argsort(negative[:, 0], kind="stable")
    neg_users = np.searchsorted(users, negative[order, 0])
    neg_items = np.searchsorted(items, negative[order, 1])
    ends = np.r_[0, np.bincount(neg_users, minlength=len(users)).cumsum()]
    endings = np.diff(ends)
    initial = rng.normal(0, .04, (len(users) + item_count, WIDTH)).astype(np.float32)
    half = catalog.shape[1] // 2
    content = np.column_stack((catalog[items, :WIDTH // 2], catalog[items, half:half + WIDTH // 2]))
    initial[len(users):] += .035 * content.clip(-4, 4)
    vectors = nn.Parameter(torch.from_numpy(initial))
    optimizer = torch.optim.Adam([vectors], lr=.018)
    size = min(24576, max(512, len(pairs)))
    for _ in range(steps):
        choice = rng.integers(len(u), size=size)
        a, b = u[choice], i[choice]
        c = rng.integers(item_count, size=size)
        matched = endings[a] > 0
        j = a[matched]
        if len(j):
            c[matched] = neg_items[ends[j] + rng.integers(endings[j])]
        blocked = np.isin(a * item_count + c, pairs)
        c[blocked] = rng.integers(item_count, size=int(blocked.sum()))
        keep = ~np.isin(a * item_count + c, pairs)
        if not keep.any():
            continue
        user_code = torch.from_numpy(a[keep])
        good = torch.from_numpy(b[keep] + len(users))
        bad = torch.from_numpy(c[keep] + len(users))
        optimizer.zero_grad(set_to_none=True)
        e = propagate(adj, vectors)
        margin = (e[user_code] * (e[good] - e[bad])).sum(dim=1)
        reg = (vectors[user_code].square() + vectors[good].square() + vectors[bad].square()).sum(dim=1).mean()
        (F.softplus(-margin).mean() + 1e-4 * reg).backward()
        optimizer.step()
    with torch.no_grad():
        e = propagate(adj, vectors).numpy()
    return users, items, user_degree, item_degree, e


def graph_features(query, user, catalog_size, trained):
    users, items, user_degree, item_degree, e = trained
    d_user = np.zeros(len(user), np.float32)
    d_item = np.zeros(catalog_size, np.float32)
    d_item[items] = item_degree
    item_vec = np.zeros((catalog_size, WIDTH), np.float32)
    item_vec[items] = e[len(users):]
    positions = pd.Index(users).get_indexer(user)
    known = positions >= 0
    d_user[known] = user_degree[positions[known]]
    current = query["items"]
    candidate = item_vec[current]
    user_vec = np.zeros((len(user), WIDTH), np.float32)
    user_vec[known] = e[positions[known]]
    dot = (user_vec * candidate).sum(1)
    norms = np.linalg.norm(user_vec, axis=1) * np.linalg.norm(candidate, axis=1)
    cosine = np.divide(dot, norms, out=np.zeros_like(dot), where=norms > 1e-8)
    item_norms = np.linalg.norm(item_vec, axis=1, keepdims=True)
    normalized = item_vec / np.maximum(1e-8, item_norms)
    features = {"lgcn_dot": dot, "lgcn_cosine": cosine, "lgcn_log_user_degree": np.log1p(d_user),
                "lgcn_log_item_degree": np.log1p(d_item[current]), "lgcn_norm": item_norms[current, 0]}
    for name, age in (("visits", "visit_age"), ("recent", "recent_age")):
        for metric, values in affinity(current, query[name], query[age], normalized).items():
            features[f"lgcn_{name}_{metric}"] = values
    features.update({f"lgcn_item_{i:02d}": candidate[:, i] for i in range(WIDTH)})
    return pd.DataFrame(features, dtype=np.float32)


def sequences(split, rows):
    with np.load(ROOT / f"sequences-{split}.npz") as data:
        return {name: data[name][rows] for name in SEQUENCE_FIELDS}


def build(cut):
    t = perf_counter()
    _, y, fit, train_rows, _, _, ctx, val_rows, _ = datasets(cut, "errors_both")
    if cut == "24":
        within = absolute_minute(ctx).lt(36 * 60)
        ctx, val_rows = ctx.loc[within], val_rows[within.to_numpy()]
    torch.set_num_threads(6)
    train = sequences("train", train_rows)
    val = sequences("val" if cut == "official" else "train", val_rows)
    catalog = np.load(ROOT / "catalog.npy")
    time = absolute_minute(fit).to_numpy()
    order = np.argsort(time, kind="stable")
    index = pd.Index(fit.user_id.iloc[order].unique())
    user = index.get_indexer(fit.user_id)
    first = order[~fit.user_id.iloc[order].duplicated().to_numpy()]
    last = int(time.max()) + 1
    keys = fit.index.append(ctx.index)
    query = {field: np.concatenate((train[field], val[field])) for field in SEQUENCE_FIELDS}
    query_user = np.r_[user, index.get_indexer(ctx.user_id)]
    block = np.r_[time, absolute_minute(ctx).to_numpy()] // BLOCK * BLOCK
    pieces = []
    empty = (np.empty(0, np.int64), np.empty(0, np.int64), np.empty(0, np.float32),
             np.empty(0, np.float32), np.empty((0, WIDTH), np.float32))
    previous, trained = None, empty
    for start in np.unique(block):
        before, available = min(start, last), max(0, min(start - LAG, last))
        if (before, available) != previous:
            pos, neg = view_edges(time, user, train["items"], train["visits"], first, y.to_numpy(), before, available)
            trained = train_graph(pos, neg, catalog, steps=24) if len(pos) else empty
            previous = (before, available)
            print(cut, int(start), len(pos), len(neg), f"{perf_counter() - t:.1f} s", flush=True)
        rows = np.flatnonzero(block == start)
        values = graph_features({field: array[rows] for field, array in query.items()},
                                query_user[rows], len(catalog), trained)
        pieces.append(values.set_axis(keys[rows]))
    features = pd.concat(pieces).loc[keys]
    assert features.index.equals(keys) and features.index.is_unique
    features.to_parquet(ROOT / f"remaining-graph-features-{cut}.parquet")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cut", choices=(*CUTS, "official"), required=True)
    build(parser.parse_args().cut)
