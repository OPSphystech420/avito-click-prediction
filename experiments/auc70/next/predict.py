"""Прогноз сохраненного ансамбля по исходным Parquet."""

import argparse
import json
import os
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from filelock import FileLock
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

from official import run
from prepare import ROOT
from src.past import PastRates
from src.stream_features import SPLITS
from src.tabular import append_stats, indexed
from verify_official import network_prediction

WEIGHTS = Path("models/auc70")
CONFIG = Path("configs/auc70.toml")


def prepare(split, weights, refit):
    include_test = ["--include-test"] if split == "test" else []
    subprocess.run([sys.executable, "-m", "src.check_split", *include_test], check=True)
    for part in SPLITS[:SPLITS.index(split) + 1]:
        subprocess.run([sys.executable, "-m", "src.history_features", "--split", part], check=True)
        options = []
        projection = weights / "catalog_projection.joblib"
        if part == "train" and projection.is_file():
            options = ["--catalog-projection", str(projection)]
        elif part == "val" and not refit:
            options = ["--features-only"]
        run("prepare.py", "--split", part, *options)
    needed = SPLITS[:SPLITS.index(split) + 1] if refit else (split,)
    for part in needed:
        for script in ("behavior.py", "feed/feed_position.py", "cold/history_profile.py", "cold/coview.py",
                       "cold/market.py", "next/audience.py", "next/errors/neighbors.py", "next/errors/alternatives.py"):
            run(script, "--split", part)


def predict(split, weights, components):
    ctx = pd.read_parquet(ROOT / f"context-{split}.parquet")
    train = pd.read_parquet(ROOT / "context-train.parquet")
    target = pd.read_parquet(ROOT / "labels-train.parquet").clicked
    with Path("configs/tabular.toml").open("rb") as stream:
        options = tomllib.load(stream)["past"]
    past = PastRates(options["strength"], interactions=True).fit(train, target).transform(ctx)
    if any(entry["kind"] == "network" for entry in components):
        import torch

        from sequence_net import load_sequences

        device = "mps" if torch.backends.mps.is_available() else "cpu"
        torch.set_num_threads(4)
        sequences = load_sequences(split, np.arange(len(ctx)), device)
    score = np.zeros(len(ctx))
    for entry in components:
        name, kind, features = entry["name"], entry["kind"], entry["features"]
        table = pd.read_parquet(ROOT / f"{features}-{split}.parquet")
        table = append_stats(table, past, "affinity")
        if kind == "network":
            p = network_prediction(name, table, ctx, sequences, device, weights)
        elif kind == "lightgbm":
            model, encoder = joblib.load(weights / f"{name}.joblib")
            p = model.booster_.predict(encoder.transform(table), num_threads=4)
        elif kind == "catboost":
            p = joblib.load(weights / f"{name}.joblib").predict_proba(table)[:, 1]
        else:
            raise ValueError(f"Неизвестный тип модели {kind}")
        score += entry["weight"] * p.astype(np.float64)
    return pd.Series(score, ctx.index, name="click_probability")


def combined(split, weights, components):
    # LightGBM и PyTorch загружают разные OpenMP на macOS.
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        output = Path(tmp) / "trees.npy"
        subprocess.run([sys.executable, __file__, "--split", split, "--weights", str(weights),
                        "--tree-output", str(output)], check=True)
        networks = [entry for entry in components if entry["kind"] == "network"]
        return predict(split, weights, networks) + np.load(output)


def write(split, scores, report):
    data = Path(os.environ.get("AVITO_DATA_DIR", "data")).expanduser()
    columns = ["row_id", "clicked"] if split == "val" else ["row_id"]
    source = indexed(pd.read_parquet(data / f"{split}.parquet", columns=columns))
    if not scores.index.equals(source.index) or not scores.between(0, 1).all():
        raise ValueError("Проверьте ключи и диапазон вероятностей.")
    if split == "test":
        template = indexed(pd.read_csv(data / "sample_submission.csv", usecols=["row_id"]))
        if len(template) != len(source) or not template.index.isin(source.index).all():
            raise ValueError("Ключи test и шаблона различаются.")
        scores = scores.loc[template.index]
    else:
        y = source.clicked
        report.update(roc_auc=roc_auc_score(y, scores), average_precision=average_precision_score(y, scores),
                      log_loss=log_loss(y, scores), brier=brier_score_loss(y, scores))
    report["rows"] = len(scores)
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        out = Path(tmp) / f"selected-{split}.csv"
        scores.to_csv(out)
        out.replace(ROOT / out.name)
        metrics = Path(tmp) / f"selected-{split}.json"
        metrics.write_text(json.dumps(report, indent=2) + "\n")
        metrics.replace(ROOT / metrics.name)
    print(json.dumps(report))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--weights", type=Path, default=WEIGHTS)
    parser.add_argument("--cached", action="store_true")
    parser.add_argument("--fit", action="store_true", help="Переобучить состав на train перед прогнозом.")
    parser.add_argument("--tree-output", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    with CONFIG.open("rb") as stream:
        components = tomllib.load(stream)["component"]
    if any(entry["weight"] <= 0 for entry in components) or not np.isclose(sum(e["weight"] for e in components), 1.):
        raise ValueError("Веса моделей должны быть положительными и давать в сумме единицу.")
    if args.tree_output is not None:
        trees = [entry for entry in components if entry["kind"] != "network"]
        np.save(args.tree_output, predict(args.split, args.weights, trees).to_numpy())
        return
    ROOT.mkdir(parents=True, exist_ok=True)
    with FileLock(ROOT / ".predict.lock"):
        start = perf_counter()
        if not args.cached:
            prepare(args.split, args.weights, args.fit)
        ready = perf_counter()
        weights = args.weights
        if args.fit:
            for entry in components:
                run(*entry["fit"], "--cut", "official")
            weights = ROOT
        trained = perf_counter()
        scores = combined(args.split, weights, components)
        write(args.split, scores, {"prep_seconds": ready - start, "fit_seconds": trained - ready,
                                   "score_seconds": perf_counter() - trained})


if __name__ == "__main__":
    main()
