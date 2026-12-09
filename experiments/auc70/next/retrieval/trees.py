"""Градиентный бустинг с категориальными признаками."""

import argparse
from time import perf_counter

import numpy as np
import pandas as pd
from choose import CUTS
from experiment import datasets, save_result
from prepare import ROOT


def tree_input(x, z, categorical):
    left, right = {}, {}
    for name in x.columns:
        if name in categorical:
            known = x[name].astype("category").cat.remove_unused_categories()
            left[name] = known
            right[name] = z[name].astype("category").cat.set_categories(known.cat.categories)
        else:
            for table, values in ((x, left), (z, right)):
                value = table[name].to_numpy(dtype=np.float32, na_value=np.nan, copy=True)
                value[~np.isfinite(value)] = np.nan
                values[name] = value
    return pd.DataFrame(left, index=x.index), pd.DataFrame(right, index=z.index)


def train(cut, with_neighbors, learner):
    start = perf_counter()
    x, y, fit, _, z, labels, ctx, _, config = datasets(cut, "errors_both")
    if with_neighbors:
        extra = pd.read_parquet(ROOT / f"retrieval-features-{cut}.parquet")
        x, z = x.join(extra.loc[x.index]), z.join(extra.loc[z.index])
    print(cut, x.shape, z.shape, flush=True)
    name = f"{learner}-neighbors" if with_neighbors else learner
    tag = f"retrieval-{name}-{cut}"
    if learner == "xgb":
        from xgboost import XGBClassifier

        x, z = tree_input(x, z, config["categorical"])
        model = XGBClassifier(n_estimators=220, max_depth=6, min_child_weight=40, learning_rate=.045,
                              reg_lambda=8, subsample=.9, colsample_bytree=.85, max_bin=128,
                              tree_method="hist", enable_categorical=True, max_cat_to_onehot=8,
                              max_cat_threshold=32, eval_metric="logloss", n_jobs=8, random_state=42)
        model.fit(x, y)
        scores = model.predict_proba(z)[:, 1]
        if cut == "official":
            model.save_model(ROOT / f"{tag}.ubj")
    else:
        import joblib
        from boost import fit_lightgbm

        model, pre, right = fit_lightgbm(x, y, z, config["categorical"], 125)
        scores = model.booster_.predict(right, num_threads=4)
        if cut == "official":
            joblib.dump((model, pre), ROOT / f"{tag}.joblib")
    save_result(tag, labels, scores, ctx, fit, {"seconds": perf_counter() - start})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cut", choices=(*CUTS, "official"), required=True)
    parser.add_argument("--neighbors", action="store_true")
    parser.add_argument("--learner", choices=("xgb", "lightgbm"), default="xgb")
    args = parser.parse_args()
    train(args.cut, args.neighbors, args.learner)
