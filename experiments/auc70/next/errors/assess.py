"""Подмена компонентов ансамбля при проверке признаков для слабых срезов."""

import argparse
import json
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from choose import CUTS, prediction
from experiment import save_result
from official import run
from prepare import ROOT
from next.errors.slices import NO_SIGNAL, OUT, STATES, current_prediction, loss_matrix, split


WARM = STATES[-2]
TREE = "lightgbm-cold_market_tree-{cut}-125"
NET = "net-current-cold_market-{cut}-s42"
FOR_NET = "net-current-errors_both_net-{cut}-s42"

TREES = {
    f"errors-{fields}-{weights}-{{cut}}": ("next/errors/fit.py", "--features", fields, "--emphasis", weights)
    for fields, weights in (("neighbors", "all"), ("alternatives", "all"), ("both", "all"),
                            ("neighbors", "cold"), ("alternatives", "warm"))
}
MODELS = TREES | {FOR_NET: ("sequence_net.py", "--features", "errors_both_net", "--variant", "current")}


def weight():
    cold = json.loads((ROOT / "cold-selection.json").read_text())
    later = json.loads((ROOT / "next-selection.json").read_text())
    assert set(cold["members"]) == {TREE, NET}
    assert cold["candidate"]["scope"] == "all"
    return (1 - later["candidate"]["weight"]) * cold["candidate"]["weight"] / len(cold["members"])


def component(name):
    return NET if name == FOR_NET else TREE


def mix(base, scores, old, masks, changes, portion):
    out = base.copy()
    for name, scope in changes:
        use = masks[scope]
        out[use] += portion * (scores[name][use] - old[component(name)][use])
    assert np.isfinite(out).all() and (out >= 0).all() and (out <= 1).all()
    return out


def buckets(states):
    cold, warm = states == NO_SIGNAL, states == WARM
    return {"all": np.ones(len(states), bool), "cold": cold, "warm": warm, "focus": cold | warm}


def measures(y, p, masks):
    return {key: roc_auc_score(y[mask], p[mask]) for key, mask in masks.items()}


def chosen_prediction(cut, context, membership, groups):
    if cut == "official":
        from src.compare import probabilities

        return probabilities(ROOT / "errors_val_predictions.csv", context.index)
    plan = json.loads((OUT / "selection.json").read_text())
    changes = plan["candidate"]["changes"]
    base = current_prediction(cut, context, membership)
    old = {name: prediction(name, cut, context.index) for name in (TREE, NET)}
    new = {name: prediction(name, cut, context.index) for name, _ in changes}
    return mix(base, new, old, buckets(groups["state"]), changes, plan["weight"])


def select():
    portion = weight()
    cases = [{"changes": [(name, scope)], "metrics": {}}
             for name in MODELS for scope in ("all", "cold", "warm", "focus")]
    cases.extend([
        {"changes": [("errors-neighbors-cold-{cut}", "cold"), ("errors-alternatives-warm-{cut}", "warm")], "metrics": {}},
        {"changes": [("errors-both-all-{cut}", "all"), (FOR_NET, "all")], "metrics": {}},
    ])
    control, standalone = {}, {}
    for cut in CUTS:
        _, ctx, labels, membership, groups = split(cut)
        p = current_prediction(cut, ctx, membership)
        y = labels.to_numpy()
        masks = buckets(groups["state"])
        control[cut] = measures(y, p, masks)
        old = {name: prediction(name, cut, ctx.index) for name in (TREE, NET)}
        models = {name: prediction(name, cut, ctx.index) for name in MODELS}
        standalone[cut] = {name: measures(y, p, masks) for name, p in (old | models).items()}
        for case in cases:
            p_new = mix(p, models, old, masks, case["changes"], portion)
            metrics = measures(y, p_new, masks)
            case["metrics"][cut] = metrics
    for case in cases:
        case["delta"] = {cut: {key: value - control[cut][key] for key, value in metrics.items()}
                         for cut, metrics in case["metrics"].items()}
    best = max(cases, key=lambda case: (
        all(delta["all"] > 0 for delta in case["delta"].values()),
        np.mean([delta["all"] for delta in case["delta"].values()]),
    ))
    output = {"locked_at": datetime.now(ZoneInfo("Europe/Brussels")).isoformat(),
              "candidate": best, "control": control, "weight": portion, "standalone": standalone, "cases": cases}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "selection.json").write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps({key: output[key] for key in ("locked_at", "weight", "candidate", "control")}, indent=2))


def evaluate(score_only):
    plan = json.loads((OUT / "selection.json").read_text())
    changes = plan["candidate"]["changes"]
    used = list(dict.fromkeys(name for name, _ in changes))
    if not score_only:
        run("next/errors/neighbors.py", "--split", "val")
        run("next/errors/alternatives.py", "--split", "val")
        for member in used:
            run(*MODELS[member], "--cut", "official")
    fit, ctx, labels, membership, groups = split("official")
    p = current_prediction("official", ctx, membership)
    y = labels.to_numpy()
    masks = buckets(groups["state"])
    old = {name: prediction(name, "official", ctx.index) for name in (TREE, NET)}
    new = {name: prediction(name, "official", ctx.index) for name in used}
    p_new = mix(p, new, old, masks, changes, plan["weight"])
    before = loss_matrix(y, p, groups["state"]).set_index(["positive", "negative"])
    after = loss_matrix(y, p_new, groups["state"]).set_index(["positive", "negative"])
    differences = after[["auc", "auc_loss"]].join(before[["auc", "auc_loss"]].add_suffix("_before"))
    differences["change_in_total_auc"] = differences["auc_loss_before"] - differences["auc_loss"]
    differences.reset_index().sort_values("change_in_total_auc", ascending=False).to_csv(OUT / "pair-changes.csv", index=False)
    info = {"locked_at": plan["locked_at"], "candidate": changes, "old": measures(y, p, masks),
            "new": measures(y, p_new, masks)}
    save_result("errors-official", labels, p_new, ctx, fit, info)
    pd.Series(p_new, index=ctx.index, name="click_probability").to_csv(ROOT / "errors_val_predictions.csv")


def verify():
    plan = json.loads((OUT / "selection.json").read_text())
    for member in dict.fromkeys(name for name, _ in plan["candidate"]["changes"]):
        if member == FOR_NET:
            from verify_official import check_networks

            check_networks({"networks": [member]}, "errors_both_net")
        else:
            run(*MODELS[member], "--cut", "official", "--verify")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("fit", "select", "evaluate", "score", "verify"))
    parser.add_argument("--cut", choices=CUTS)
    args = parser.parse_args()
    if args.action == "fit":
        if args.cut is None:
            parser.error("Для fit укажите --cut")
        for command in MODELS.values():
            run(*command, "--cut", args.cut)
    elif args.action == "select":
        select()
    elif args.action == "verify":
        verify()
    else:
        evaluate(score_only=args.action == "score")


if __name__ == "__main__":
    main()
