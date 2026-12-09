"""Сравнение соседних товарных групп на двух непересекающихся периодах."""

import argparse
import json
from datetime import datetime, timezone
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from boost import fit_lightgbm
from choose import CUTS, prediction
from experiment import datasets, save_result
from next.errors.assess import buckets, chosen_prediction, measures
from next.errors.slices import split
from official import run
from peers import historical_rates
from prepare import ROOT
from src.past import absolute_minute

FEATURES = ("exposures", "rates", "both")
TREE = "errors-both-all-{cut}"
NET = "net-current-errors_both_net-{cut}-s42"
NETWORKS = {
    "multi": ("net-multi-errors_both_net-{cut}-s42", "--variant", "multi"),
    "cross": ("net-cross-errors_both_net-{cut}-s42", "--variant", "cross"),
    "rank": ("net-current-errors_both_net-{cut}-s42-rank", "--variant", "current", "--rank"),
}
PLAN = ROOT / "transfer-selection.json"
NET_PLAN = ROOT / "transfer-net-selection.json"


def fit_models(cut, variants):
    x, y, fit, _, z, labels, ctx, _, config = datasets(cut, "errors_both")
    score_split = "val" if cut == "official" else "train"
    peer = pd.read_parquet(ROOT / "peer-context-train.parquet")
    counts = pd.read_parquet(ROOT / "peer-exposures-train.parquet")
    if score_split == "val":
        peer = pd.concat([peer, pd.read_parquet(ROOT / "peer-context-val.parquet")])
        counts = pd.concat([counts, pd.read_parquet(ROOT / "peer-exposures-val.parquet")])
    rows = x.index.append(z.index)
    context = peer.loc[rows]
    counts = counts.loc[rows]
    rates = historical_rates(context, y, rows)
    candidates = {"exposures": counts, "rates": rates, "both": counts.join(rates)}
    for name in variants:
        fields = candidates[name]
        start = perf_counter()
        model, pre, model_input = fit_lightgbm(x.join(fields.loc[x.index]), y, z.join(fields.loc[z.index]),
                                             config["categorical"], 125)
        scores = model.booster_.predict(model_input, num_threads=4)
        tag = f"transfer-{name}-{cut}"
        save_result(tag, labels, scores, ctx, fit, {"features": name, "seconds": perf_counter() - start})
        if cut == "official":
            joblib.dump((model, pre), ROOT / f"{tag}.joblib")


def mixtures(cut, candidates):
    fit, ctx, labels, membership, groups = split(cut)
    base = chosen_prediction(cut, ctx, membership, groups)
    masks = buckets(groups["state"])
    previous = {tag: prediction(tag, cut, ctx.index) for tag in (TREE, NET)}
    if cut == "24":
        within = absolute_minute(ctx).lt(36 * 60).to_numpy()
        masks = {name: mask & within for name, mask in masks.items()}
    output = {"control": measures(labels.to_numpy(), base, masks)}
    for name, scope in candidates:
        tag = NETWORKS[name][0] if name in NETWORKS else f"transfer-{name}-{{cut}}"
        scores = prediction(tag, cut, ctx.index)
        old = previous[NET if name in NETWORKS else TREE]
        active = masks[scope]
        mixed = base.copy()
        mixed[active] += (scores[active] - old[active]) * .1875
        assert np.isfinite(mixed).all() and (mixed >= 0).all() and (mixed <= 1).all()
        output[f"{name}/{scope}"] = measures(labels.to_numpy(), mixed, masks)
    return fit, ctx, labels, output, mixed if len(candidates) == 1 else None


def select(names, output):
    candidates = [(name, scope) for name in names for scope in ("all", "cold", "focus")]
    checks = {cut: mixtures(cut, candidates)[3] for cut in CUTS}
    deltas = {
        f"{name}/{scope}": [checks[cut][f"{name}/{scope}"]["all"] - checks[cut]["control"]["all"] for cut in CUTS]
        for name, scope in candidates
    }
    choice = max(deltas, key=lambda key: (min(deltas[key]) > 0, np.mean(deltas[key])))
    record = {"locked_at": datetime.now(timezone.utc).isoformat(), "choice": choice, "deltas": deltas, "measures": checks}
    output.write_text(json.dumps(record, indent=2) + "\n")
    print(choice, deltas[choice])


def evaluate(plan_path):
    plan = json.loads(plan_path.read_text())
    name, scope = plan["choice"].split("/")
    if name in NETWORKS:
        run("sequence_net.py", *NETWORKS[name][1:], "--features", "errors_both_net", "--cut", "official")
    else:
        fit_models("official", (name,))
    fit, ctx, y, scores, mixed = mixtures("official", [(name, scope)])
    prefix = plan_path.stem.removesuffix("-selection")
    save_result(f"{prefix}-official", y, mixed, ctx, fit,
                {"locked_at": plan["locked_at"], "choice": plan["choice"], "measures": scores})
    pd.Series(mixed, index=ctx.index, name="click_probability").to_csv(ROOT / f"{prefix}_val_predictions.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("fit", "select", "evaluate"))
    parser.add_argument("--cut", choices=CUTS)
    parser.add_argument("--net", action="store_true")
    args = parser.parse_args()
    if args.action == "fit":
        if args.cut is None:
            parser.error("Укажите --cut для fit.")
        fit_models(args.cut, FEATURES)
    elif args.action == "select":
        select(("cross", "rank") if args.net else (*FEATURES, "multi"), NET_PLAN if args.net else PLAN)
    else:
        evaluate(NET_PLAN if args.net else PLAN)


if __name__ == "__main__":
    main()
