"""Проверка базового CatBoost с задержкой меток и без CTR."""

import argparse
from time import perf_counter

from sklearn.metrics import roc_auc_score

from choose import CUTS, prediction
from experiment import datasets, save_result
from src.tabular import build_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cut", choices=(*CUTS, "official"), required=True)
    cut = parser.parse_args().cut
    for name, options in (("lag180", {"lag_minutes": 180}), ("counts", {"clicks": False})):
        x, y, fit, _, val, labels, ctx, _, config = datasets(cut, "base", past=options)
        control = roc_auc_score(labels, prediction("catboost-base-{cut}-375", cut, ctx.index))
        model = build_model("catboost", config, x.columns)
        started = perf_counter()
        model.fit(x, y)
        score = model.predict_proba(val)[:, 1]
        save_result(f"sensitivity-{name}-{cut}", labels, score, ctx, fit, {
            "control": control, "past": options, "seconds": perf_counter() - started,
        })


if __name__ == "__main__":
    main()
