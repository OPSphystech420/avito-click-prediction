"""Общий эксперимент на официальных train и val. Запуск из корня проекта."""

import argparse
import json
import os
import tempfile
import tomllib
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from filelock import FileLock
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

HISTORY = {
    "none": [],
    "text": ["hist_text_cos_mean"],
    "text-image": ["hist_text_cos_mean", "hist_image_cos_mean"],
}


def indexed(frame):
    if frame["row_id"].isna().any() or not frame["row_id"].is_unique:
        raise ValueError("Ожидался уникальный непустой row_id у каждого показа.")
    return frame.set_index("row_id")


def load_split(data_dir, history_dir, split, config, history):
    fields = config["categorical"] + config["numeric"]
    table = indexed(pd.read_parquet(
        data_dir / f"{split}.parquet", columns=["row_id", "clicked", "hour", *fields]
    ))
    target = table.pop("clicked")
    if target.isna().any() or set(target.unique()) != {0, 1}:
        raise ValueError(f"В {split} ожидались обе бинарные метки.")
    hour = table.pop("hour") * (2 * np.pi / 24)
    table["hour_sin"] = np.sin(hour)
    table["hour_cos"] = np.cos(hour)
    for col in config["categorical"]:
        table[col] = table[col].astype("string").fillna("__missing__").astype("category")
    for col in config["log1p"]:
        if table[col].lt(0).any():
            raise ValueError(f"Для log1p ожидались неотрицательные значения {col}.")
        table[col] = np.log1p(table[col].astype("float64"))
    for col in ("seller_reviews", "seller_rating"):
        table[f"{col}_missing"] = table[col].isna().astype("uint8")

    if history:
        features = indexed(pd.read_parquet(
            history_dir / f"{split}.parquet", columns=["row_id", *history]
        ))
        same_keys = (
            len(features) == len(table) and features.index.dtype == table.index.dtype
            and table.index.isin(features.index).all()
        )
        if not same_keys:
            raise ValueError(f"Ключи признаков истории и выборки {split} различаются.")
        for col in history:
            table[col] = pd.to_numeric(features[col], errors="raise").reindex(table.index)
    return table, target


def build_model(name, config, columns):
    cats = config["categorical"]
    if name == "catboost":
        return CatBoostClassifier(
            **config["catboost"], random_seed=config["seed"], cat_features=cats,
            loss_function="Logloss", allow_writing_files=False, verbose=False,
        )
    params = config["logreg"]
    preprocess = ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()),
         [col for col in columns if col not in cats]),
        ("categorical", OneHotEncoder(handle_unknown="ignore", min_frequency=params["min_frequency"]), cats),
    ], sparse_threshold=1.0)
    return make_pipeline(preprocess, LogisticRegression(
        C=params["C"], max_iter=params["max_iter"], random_state=config["seed"],
    ))


def evaluate(model, table, target, out):
    probability = model.predict_proba(table)[:, 1]
    result = pd.DataFrame({"click_probability": probability}, index=target.index)
    result.to_csv(out / "val_predictions.csv")
    scored = table[["category", "history_count"]].copy()
    scored["has_history"] = scored.pop("history_count").gt(0)
    scored["clicked"] = target
    scored["p"] = probability
    slices = []
    for field in ("category", "has_history"):
        for value, group in scored.groupby(field, observed=True):
            labels = group["clicked"]
            auc = roc_auc_score(labels, group["p"]) if labels.nunique() == 2 else None
            slices.append({"field": field, "value": str(value), "rows": len(group),
                           "clicks": int(labels.sum()), "roc_auc": auc})
    return {"rows": len(target), "clicks": int(target.sum()),
            "roc_auc": float(roc_auc_score(target, probability)), "slices": slices}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["train", "evaluate"])
    parser.add_argument("--model", choices=["logreg", "catboost"], required=True)
    parser.add_argument("--history", choices=HISTORY, default="none")
    parser.add_argument("--config", type=Path, default=Path("configs/tabular.toml"))
    args = parser.parse_args()
    with args.config.open("rb") as stream:
        config = tomllib.load(stream)
    data_dir = Path(os.environ.get("AVITO_DATA_DIR", config["data_dir"])).expanduser()
    root = Path(config["artifacts_dir"])
    out = root / f"{args.model}-{args.history}"
    out.mkdir(parents=True, exist_ok=True)
    with FileLock(out / ".lock"), tempfile.TemporaryDirectory(dir=out) as tmp:
        run(args, config, data_dir, root / "history", out, Path(tmp))


def run(args, config, data_dir, history_dir, out, tmp):
    bundle = out / "model.joblib"
    predictions = out / "val_predictions.csv"
    report = out / "metrics.json"
    if args.action == "train":
        table, target = load_split(data_dir, history_dir, "train", config, HISTORY[args.history])
        model = build_model(args.model, config, table.columns)
        start = perf_counter()
        model.fit(table, target)
        seconds = perf_counter() - start
        payload = {"model": model, "config": config, "history": args.history,
                   "train_rows": len(table), "fit_seconds": seconds}
        joblib.dump(payload, tmp / bundle.name)
        report.unlink(missing_ok=True)
        predictions.unlink(missing_ok=True)
        (tmp / bundle.name).replace(bundle)
        print(f"{bundle}: {len(table)} строк, fit {seconds:.2f} с")
        return

    payload = joblib.load(bundle)
    table, target = load_split(
        data_dir, history_dir, "val", payload["config"], HISTORY[payload["history"]]
    )
    metrics = evaluate(payload["model"], table, target, tmp)
    metrics.update(train_rows=payload["train_rows"], fit_seconds=payload["fit_seconds"])
    (tmp / report.name).write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n")
    report.unlink(missing_ok=True)
    (tmp / predictions.name).replace(predictions)
    (tmp / report.name).replace(report)
    print(f"{out}: ROC-AUC {metrics['roc_auc']:.8f}")


if __name__ == "__main__":
    main()
