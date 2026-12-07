"""Проверка временных границ и ключей официальных train и val."""
import os
from pathlib import Path

import pandas as pd


def read_keys(data_dir, split):
    keys = pd.read_parquet(
        data_dir / f"{split}.parquet",
        columns=["row_id", "request_id", "session_id", "day_index", "hour", "minute"],
    )
    if keys.isna().any().any() or not keys["row_id"].is_unique:
        raise ValueError(f"{split}: пропуски в ключах или времени либо повтор row_id.")
    # day_index хранится как uint8; переводим к int перед умножением.
    minutes = (keys["day_index"].astype(int) * 24 + keys["hour"]) * 60 + keys["minute"]
    return keys, minutes


def main():
    data_dir = Path(os.environ.get("AVITO_DATA_DIR", "data")).expanduser()
    train, train_time = read_keys(data_dir, "train")
    val, val_time = read_keys(data_dir, "val")
    print(f"train: {len(train)} показов, минуты {train_time.min()}–{train_time.max()}")
    print(f"val: {len(val)} показов, минуты {val_time.min()}–{val_time.max()}")
    if train_time.max() >= val_time.min():
        raise ValueError("Временные диапазоны пересекаются.")
    for col in ["row_id", "request_id", "session_id"]:
        shared = pd.Index(train[col].unique()).intersection(val[col].unique())
        print(f"{col}: {len(shared)} общих ключей")
        if len(shared):
            raise ValueError(f"Между выборками повторяются {col}.")


if __name__ == "__main__":
    main()
