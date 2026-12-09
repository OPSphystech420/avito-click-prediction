"""Проверка временных признаков и границы для калибровки."""

import argparse
from itertools import combinations, product

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

from alternatives import compare
from neighbors import features, inputs
from prepare import ROOT
from slices import calibration_ceiling, loss_matrix
from src.past import absolute_minute
from src.stream_features import SPLITS


def small_roc():
    groups = np.repeat(["a", "b"], 3)
    sample_score = np.tile([.9, .7, .4], 2)
    orders = []
    for slots in combinations(range(6), 3):
        rank = np.empty(6)
        rank[:3] = 6 - np.array(slots)
        rank[3:] = 6 - np.array([i for i in range(6) if i not in slots])
        orders.append(rank)
    for outcome in product((0, 1), repeat=6):
        if sum(outcome) in (0, 6):
            continue
        y = np.array(outcome)
        loss_matrix(y, sample_score, groups)
        best_merge = max(roc_auc_score(y, score) for score in orders)
        assert calibration_ceiling(y, sample_score, groups) + 1e-12 >= best_merge


def check_features(split):
    keys, ids, item_ids, catalog, modalities = inputs(split)
    time = absolute_minute(keys)
    nonempty = pd.read_parquet(ROOT / f"errors_alternatives-{split}.parquet", columns=["alternatives_best_cosine"])
    candidates = nonempty.index[nonempty.alternatives_best_cosine.notna()]
    targets = time.loc[ids.intersection(candidates)].sort_values()
    probes = targets.index[np.linspace(len(targets) // 3, len(targets) - 1, 3).astype(int)]
    neighbors = pd.read_parquet(ROOT / f"errors_neighbors-{split}.parquet",
                                columns=["history_count", "stream_user_log_shows", "similar_best_cos"])
    first = neighbors.history_count.eq(0) & neighbors.stream_user_log_shows.eq(0)
    cold = time.loc[neighbors.index[first & neighbors.similar_best_cos.notna()]].sort_values()
    probes = probes.append(cold.index[[len(cold) // 3, -1]])
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    market = features(keys, probes, item_ids, catalog, modalities, device)
    past = compare(keys, probes, item_ids, modalities)
    for row_id in probes:
        prefix = (time.lt(time[row_id]) | keys.index.isin([row_id])).to_numpy()
        one = pd.Index([row_id], name=keys.index.name)
        earlier = keys.loc[prefix].iloc[::-1]
        expected = features(earlier, one, item_ids, catalog, modalities, device)
        np.testing.assert_allclose(market.loc[one], expected, rtol=0, atol=2e-6, equal_nan=True)
        pd.testing.assert_frame_equal(past.loc[one], compare(earlier, one, item_ids, modalities))
    print(split, f"Пересчет совпал для {len(probes)} показов после удаления будущих и остальных строк текущей минуты.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=SPLITS, required=True)
    split = parser.parse_args().split
    small_roc()
    check_features(split)


if __name__ == "__main__":
    main()
