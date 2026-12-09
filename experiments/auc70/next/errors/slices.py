"""Срезы и точное разложение ошибок ROC-AUC по парам показов."""

import argparse
import json

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from choose import prediction
from cold import assess as cold
from next.assess import baseline
from prepare import ROOT
from src.compare import probabilities
from src.past import absolute_minute


OUT = ROOT / "errors"
NO_SIGNAL = "new_no_history_no_shows"
STATES = (
    NO_SIGNAL, "new_no_history_with_shows", "new_with_history",
    "known_no_item_repeat", "known_item_repeat",
)
FIELDS = ["history_count", "stream_user_log_shows", "stream_user_item_log_shows",
          "stream_session_log_request_distinct", "has_image"]


def current_prediction(cut, context, masks):
    if cut == "official":
        return probabilities(ROOT / "next_val_predictions.csv", context.index)
    plan = json.loads((ROOT / "next-selection.json").read_text())
    base = baseline(cut, context.index, masks)
    models = [prediction(tag, cut, context.index) for tag in plan["members"]]
    return base + plan["candidate"]["weight"] * (np.mean(models, axis=0) - base)


def split(cut):
    train, ctx, labels, masks = cold.current_cut(cut)
    suffix = "val" if cut == "official" else "train"
    x = pd.read_parquet(ROOT / f"base-{suffix}.parquet", columns=FIELDS).loc[ctx.index]
    new = masks["new"]
    past = x["stream_user_log_shows"].gt(0).to_numpy()
    history = x["history_count"].gt(0).to_numpy()
    repeated = x["stream_user_item_log_shows"].gt(0).to_numpy()
    state = np.select((new & ~history & ~past, new & ~history & past, new & history,
                       ~new & ~repeated), STATES[:-1], default=STATES[-1])
    groups = {
        "state": state,
        "category": ctx.category.to_numpy(),
        "category_state": (ctx.category.astype(str) + "/" + state).to_numpy(),
        "item_support": pd.cut(ctx.item_id.map(train.item_id.value_counts()).fillna(0),
                              [-1, 0, 2, 9, 49, np.inf], labels=["0", "1–2", "3–9", "10–49", "50+"]).to_numpy(),
        "first_request": np.where(x["stream_session_log_request_distinct"].gt(0), "later", "first"),
        "hours": np.char.mod("%02d", (absolute_minute(ctx).to_numpy() // 360 % 4) * 6),
        "image": np.where(x.has_image.eq(True).fillna(False), "present", "missing"),
        "seen_item": np.where(ctx.item_id.isin(train.item_id), "known", "new"),
    }
    return train, ctx, labels, masks, groups


def loss_matrix(y, scores, groups):
    positives = {g: scores[(groups == g) & (y == 1)] for g in np.unique(groups)}
    negatives = {g: np.sort(scores[(groups == g) & (y == 0)]) for g in positives}
    total = int(y.sum()) * int((y == 0).sum())
    cells = []
    for pos_name, pos in positives.items():
        for neg_name, neg in negatives.items():
            pairs = len(pos) * len(neg)
            if pairs == 0:
                continue
            lower = np.searchsorted(neg, pos, side="left")
            upper = np.searchsorted(neg, pos, side="right")
            loss = len(neg) * len(pos) - (lower.sum() + upper.sum()) / 2
            cells.append((pos_name, neg_name, int(pairs), float(loss), loss / total))
    result = pd.DataFrame(cells, columns=["positive", "negative", "pairs", "wrong", "auc_loss"])
    result["pair_share"] = result.pairs / total
    result["error_share"] = result.wrong / result.wrong.sum()
    result["auc"] = 1 - result.wrong / result.pairs
    np.testing.assert_allclose(1 - result.auc_loss.sum(), roc_auc_score(y, scores), rtol=0, atol=1e-12)
    return result.sort_values("auc_loss", ascending=False)


def roc_hull(y, p):
    _, rank = np.unique(p, return_inverse=True)
    count = np.bincount(rank)
    positive = np.bincount(rank, weights=y).astype(np.int64)
    blocks = []
    for pos, n in zip(positive, count):
        while blocks and blocks[-1][0] * n > pos * blocks[-1][1]:
            old_pos, old_n = blocks.pop()
            pos += old_pos
            n += old_n
        blocks.append((int(pos), int(n)))
    return blocks


def calibration_ceiling(y, p, groups):
    blocks = []
    for name in np.unique(groups):
        use = groups == name
        blocks.extend(roc_hull(y[use], p[use]))
    negative, correct = 0, 0.
    for positive, total in sorted(blocks, key=lambda block: block[0] / block[1]):
        count = total - positive
        correct += positive * (negative + .5 * count)
        negative += count
    auc = correct / (int(y.sum()) * negative)
    assert auc + 1e-12 >= roc_auc_score(y, p)
    return auc


def diagnose(cut):
    _, ctx, labels, masks, groups = split(cut)
    p = current_prediction(cut, ctx, masks)
    y = labels.to_numpy()
    output = {}
    for key, values in groups.items():
        cells = loss_matrix(y, p, values)
        stats = []
        for value in np.unique(values):
            mask = values == value
            in_group = cells.positive.eq(value) & cells.negative.eq(value)
            touches = cells.positive.eq(value) | cells.negative.eq(value)
            stats.append({"group": value, "n": int(mask.sum()), "clicks": int(y[mask].sum()),
                          "ctr": float(y[mask].mean()), "prediction": float(p[mask].mean()),
                          "auc": roc_auc_score(y[mask], p[mask]) if np.unique(y[mask]).size == 2 else None,
                          "within_pair_share": float(cells.loc[in_group, "pair_share"].sum()),
                          "within_loss": float(cells.loc[in_group, "auc_loss"].sum()),
                          "touching_error_share": float(cells.loc[touches, "error_share"].sum())})
        output[key] = {"groups": sorted(stats, key=lambda row: row["touching_error_share"], reverse=True),
                       "pairs": cells.to_dict("records")}
    ceilings = {key: calibration_ceiling(y, p, groups[key]) for key in ("state", "category_state")}
    result = {"cut": cut, "auc": roc_auc_score(y, p), "rows": len(y), "groups": output,
              "calibration_ceiling": ceilings}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"slices-{cut}.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    for key in ("state", "category", "item_support"):
        print(cut, key, flush=True)
        print(pd.DataFrame(output[key]["groups"]).round(5).to_string(index=False), flush=True)
    print(pd.DataFrame(output["state"]["pairs"]).head(8).round(5).to_string(index=False), flush=True)
    print(cut, "calibration ceiling", ceilings, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cut", choices=("24", "36", "official"), required=True)
    diagnose(parser.parse_args().cut)


if __name__ == "__main__":
    main()
