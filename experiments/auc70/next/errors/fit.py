"""Контрольный LightGBM с новыми признаками и весами для двух слабых срезов."""

import argparse
from time import perf_counter

import joblib
import numpy as np
import pandas as pd

from boost import fit_lightgbm
from experiment import datasets, save_result
from prepare import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cut", choices=("24", "36", "official"), required=True)
    parser.add_argument("--features", choices=("neighbors", "alternatives", "both"), required=True)
    parser.add_argument("--emphasis", choices=("all", "cold", "warm"), default="all")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    x, y, fit, _, z, labels, ctx, _, config = datasets(args.cut, f"errors_{args.features}")
    earlier = x["stream_user_log_shows"].gt(0)
    if args.emphasis == "cold":
        weights = np.where(~earlier & x.history_count.eq(0), 3., 1.)
    elif args.emphasis == "warm":
        weights = np.where(earlier & x["stream_user_item_log_shows"].eq(0), 3., 1.)
    else:
        weights = None
    tag = f"errors-{args.features}-{args.emphasis}-{args.cut}"
    if args.verify:
        model, pre = joblib.load(ROOT / f"{tag}.joblib")
        observed = model.booster_.predict(pre.transform(z), num_threads=4)
        expected = pd.read_parquet(ROOT / f"{tag}.parquet")["click_probability"].loc[labels.index]
        np.testing.assert_array_equal(observed, expected)
        print(tag, "max delta 0.0")
        return
    print(tag, x.shape, z.shape, flush=True)
    start = perf_counter()
    model, pre, val = fit_lightgbm(x, y, z, config["categorical"], 125, weights)
    p = model.booster_.predict(val, num_threads=4)
    save_result(tag, labels, p, ctx, fit, {"seconds": perf_counter()-start})
    if args.cut == "official":
        joblib.dump((model, pre), ROOT / f"{tag}.joblib")


if __name__ == "__main__":
    main()
