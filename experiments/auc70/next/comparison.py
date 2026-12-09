"""Одинаковые срезы для последних сравнений ансамблей."""

import numpy as np
import pandas as pd

from choose import prediction
from next.errors.assess import FOR_NET, buckets, chosen_prediction, measures
from next.errors.slices import split
from prepare import ROOT
from src.past import absolute_minute


def replacement_label(changes):
    return "+".join(f"{name}/{scope}" for name, scope in changes)


def evaluate_replacements(cut, cases, tags, portion, *, history=False, known=False):
    fit, context, labels, membership, groups = split(cut)
    baseline = chosen_prediction(cut, context, membership, groups)
    previous = {
        "net": prediction(FOR_NET, cut, context.index),
        "tree": prediction("errors-both-all-{cut}", cut, context.index),
    }
    masks = buckets(groups["state"]) | {"new": membership["new"]}
    if known:
        masks["known"] = ~membership["new"]
    if history:
        source = "val" if cut == "official" else "train"
        counts = pd.read_parquet(ROOT / f"base-{source}.parquet", columns=["history_count"])
        masks["history"] = counts.loc[context.index, "history_count"].gt(0).to_numpy()

    within = absolute_minute(context).lt(36 * 60).to_numpy() if cut == "24" else masks["all"]
    context, labels, baseline = context.loc[within], labels.loc[within], baseline[within]
    masks = {name: values[within] for name, values in masks.items()}
    previous = {name: values[within] for name, values in previous.items()}
    y = labels.to_numpy()
    report = {"rows": {name: int(mask.sum()) for name, mask in masks.items()},
              "control": measures(y, baseline, masks),
              "standalone": {name: measures(y, values, masks) for name, values in previous.items()},
              "mixtures": {}}
    scores = {}
    for name in dict.fromkeys(name for case in cases for name, _ in case):
        tag, _ = tags[name]
        scores[name] = prediction(tag, cut, context.index, allow_subset=cut == "24")
        if not np.all((scores[name] >= 0) & (scores[name] <= 1)):
            raise ValueError(f"Некорректные вероятности у {name}")
        report["standalone"][name] = measures(y, scores[name], masks)

    for changes in cases:
        mixed = baseline.copy()
        for name, scope in changes:
            use = masks[scope]
            _, family = tags[name]
            mixed[use] += portion * (scores[name][use] - previous[family][use])
        if not np.all((mixed >= 0) & (mixed <= 1)):
            raise ValueError("В смеси есть некорректные вероятности")
        report["mixtures"][replacement_label(changes)] = measures(y, mixed, masks)
    return fit, context, labels, report, mixed
