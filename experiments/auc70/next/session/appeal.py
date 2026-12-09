"""Оценка CTR объявления с учетом того, кому его показывали."""

import argparse
from time import perf_counter

import joblib
import numpy as np
import pandas as pd

from choose import CUTS
from experiment import datasets, save_result
from prepare import ROOT
from src.past import absolute_minute

BLOCK = 180
SELLER_FIELDS = ["seller_rating", "seller_reviews", "seller_is_pro"]
FIELDS = [*SELLER_FIELDS, "history_count", "stream_user_log_shows",
          "stream_user_item_log_shows", "stream_session_log_request_distinct"]
STATS = ["appeal_item_support", "appeal_item_lift", "appeal_peer_support", "appeal_peer_lift"]


def appeal_features(keys, fields, clicked):
    if not keys.index.is_unique or not keys.index.equals(fields.index) or not clicked.index.isin(keys.index).all():
        raise ValueError("Ключи показов и признаков различаются")
    minute = absolute_minute(keys).to_numpy()
    block = minute // BLOCK
    user_state = (fields.history_count.gt(0).astype("int8")
                  + 2 * fields.stream_user_log_shows.gt(0).astype("int8")
                  + 4 * fields.stream_user_item_log_shows.gt(0).astype("int8")
                  + 8 * fields.stream_session_log_request_distinct.gt(0).astype("int8"))
    groups = fields[SELLER_FIELDS].assign(item=keys.item_id, category=keys.category,
                                         cohort=user_state, daypart=keys.hour // 6)
    peer_keys = SELLER_FIELDS + ["category"]
    encoded = [groups.groupby(by, sort=False, dropna=False, observed=True).ngroup().to_numpy(np.int64)
               for by in (["category", "cohort", "daypart"], ["item"], peer_keys, peer_keys + ["item"])]
    audience, item, peer, peer_item = encoded
    origin = keys.index.get_indexer(clicked.index)
    y = clicked.to_numpy()
    valid_peer = groups[SELLER_FIELDS].notna().all(axis=1).to_numpy()
    output = np.zeros((len(keys), len(STATS)), np.float32)
    for current in np.unique(block):
        available = minute[origin] < (current - 1) * BLOCK
        if not available.any():
            continue
        previous = origin[available]
        current_rows = np.flatnonzero(block == current)
        past_y = y[available]
        past_group = audience[previous]
        prior = (past_y.sum() + 1.) / (len(past_y) + 2.)
        smoothed = (np.bincount(past_group, weights=past_y) + 80 * prior) / (np.bincount(past_group) + 80)
        expected = smoothed[past_group]
        contributions = (np.ones(len(previous)), past_y - expected, expected * (1 - expected))

        def sums(code):
            past = code[previous]
            selected = code[current_rows]
            width = max(int(past.max()), int(selected.max())) + 1
            return np.stack([np.bincount(past, weights=weights, minlength=width)[selected]
                             for weights in contributions])

        item_stats = sums(item)
        peer_stats = (sums(peer) - sums(peer_item)) * valid_peer[current_rows]
        for offset, stats in enumerate((item_stats, peer_stats)):
            count, surplus, variance = stats
            output[current_rows, 2 * offset] = np.log1p(count)
            output[current_rows, 2 * offset + 1] = np.clip(surplus / (4 + variance), -2, 2)
    return pd.DataFrame(output, index=keys.index, columns=STATS)


def main():
    from boost import fit_lightgbm

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cut", choices=(*CUTS, "official"), required=True)
    cut = parser.parse_args().cut
    start = perf_counter()
    x, y, fit, _, z, labels, ctx, _, config = datasets(cut, "errors_both")
    features = appeal_features(pd.concat([fit, ctx]), pd.concat([x[FIELDS], z[FIELDS]]), y)
    model, pre, val = fit_lightgbm(x.join(features.loc[x.index]), y, z.join(features.loc[z.index]),
                                  config["categorical"], 125)
    prediction = model.booster_.predict(val, num_threads=4)
    tag = f"session-appeal-{cut}-s42"
    save_result(tag, labels, prediction, ctx, fit,
                {"seconds": perf_counter() - start, "label_lag_minutes": BLOCK})
    if cut == "official":
        joblib.dump((model, pre), ROOT / f"{tag}.joblib")


if __name__ == "__main__":
    main()
