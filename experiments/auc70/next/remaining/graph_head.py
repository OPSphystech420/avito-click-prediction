"""Прогноз CTR по табличным признакам и представлениям LightGCN."""

import argparse
from time import perf_counter

import joblib
import pandas as pd

from boost import fit_lightgbm
from choose import CUTS
from experiment import datasets, save_result
from prepare import ROOT
from src.past import absolute_minute


def run(cut, affinity_only):
    start = perf_counter()
    x, y, fit, _, z, labels, ctx, _, config = datasets(cut, "errors_both")
    if cut == "24":
        keep = absolute_minute(ctx).lt(36 * 60)
        z, labels, ctx = z.loc[keep], labels.loc[keep], ctx.loc[keep]
    graph = pd.read_parquet(ROOT / f"remaining-graph-features-{cut}.parquet")
    if affinity_only:
        graph = graph[[name for name in graph if not name.removeprefix("lgcn_item_").isdigit()]]
    x, z = x.join(graph.loc[x.index]), z.join(graph.loc[z.index])
    model, preprocess, right = fit_lightgbm(x, y, z, config["categorical"], 125)
    tag = f"remaining-lightgcn-{'affinity-' if affinity_only else ''}{cut}"
    save_result(tag, labels, model.booster_.predict(right, num_threads=4), ctx, fit,
                {"seconds": perf_counter() - start, "graph_features": list(graph.columns)})
    if cut == "official":
        joblib.dump((model, preprocess), ROOT / f"{tag}.joblib")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cut", choices=(*CUTS, "official"), required=True)
    parser.add_argument("--affinity-only", action="store_true")
    args = parser.parse_args()
    run(args.cut, args.affinity_only)
