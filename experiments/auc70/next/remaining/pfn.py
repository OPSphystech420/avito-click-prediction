"""Локальная TabPFN на примерах из предыдущего периода."""

import argparse
from time import perf_counter

import numpy as np
import torch
from tabpfn import TabPFNClassifier

from choose import CUTS
from experiment import datasets, save_result
from next.remaining.tabular import CATS, NUMERIC
from prepare import ROOT
from src.past import absolute_minute

SUPPORT = 6144
CHECKPOINT = ROOT / "tabpfn-v2-classifier.ckpt"


def run(cut, support):
    started = perf_counter()
    x, y, fit, _, z, labels, ctx, _, _ = datasets(cut, "errors_both_net")
    if cut == "24":
        within = absolute_minute(ctx).lt(36 * 60)
        z, labels, ctx = z.loc[within], labels.loc[within], ctx.loc[within]
    cats = [name for name in CATS if name != "category"]
    fields = cats + [name for name in NUMERIC if name in x.columns]
    x, z = x[fields], z[fields]
    rng = np.random.default_rng(42)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    dtype = torch.float16 if device == "mps" else torch.float32
    torch.set_num_threads(4)
    prediction = np.full(len(z), np.nan, dtype=np.float64)
    sizes, max_diff = {}, 0.
    for category in sorted(ctx.category.unique()):
        allowed = np.flatnonzero(fit.category.eq(category))
        sample = rng.choice(allowed, size=min(support, len(allowed)), replace=False)
        rows = np.flatnonzero(ctx.category.eq(category))
        clf = TabPFNClassifier(model_path=CHECKPOINT, n_estimators=1, device=device,
                                fit_mode="fit_with_cache", inference_precision=dtype, random_state=42,
                                categorical_features_indices=list(range(len(cats))))
        clf.fit(x.iloc[sample], y.iloc[sample])
        for batch in np.array_split(rows, (len(rows) + 2047) // 2048):
            prediction[batch] = clf.predict_proba(z.iloc[batch])[:, 1]
        single = clf.predict_proba(z.iloc[rows[:1]])[:, 1]
        max_diff = max(max_diff, float(np.max(np.abs(single - prediction[rows[:1]]))))
        sizes[category] = len(sample)
        print(cut, category, len(sample), len(rows), f"{perf_counter() - started:.1f} s", flush=True)
        del clf
        if device == "mps":
            torch.mps.empty_cache()
    if not np.isfinite(prediction).all() or max_diff > .002:
        raise ValueError(f"Проверьте вероятности и независимость строк. Разница {max_diff:g}")
    save_result(f"remaining-tabpfn-{cut}", labels, prediction, ctx, fit,
                {"support": sizes, "fields": fields, "single_row_max_delta": max_diff,
                 "seconds": perf_counter() - started, "device": device, "checkpoint": CHECKPOINT.name})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cut", choices=(*CUTS, "official"), required=True)
    parser.add_argument("--support", type=int, default=SUPPORT)
    args = parser.parse_args()
    if not CHECKPOINT.is_file() or args.support < 2:
        parser.error("Нужны локальные веса TabPFN и хотя бы два примера")
    run(args.cut, args.support)
