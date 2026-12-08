"""Сходство показанного объявления с историей просмотров."""

import argparse
import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq


FEATURE_COLUMNS = ("hist_text_cos_mean", "hist_image_cos_mean")
MODALITIES = ("text", "image")
BATCH_SIZE = 8192


def load_embeddings(data_dir):
    vectors = pq.read_table(data_dir / "item_embeddings.parquet")
    keys = pd.Index(vectors["item_id"].to_numpy())
    if keys.hasnans or not keys.is_unique:
        raise ValueError("В таблице эмбеддингов нужны уникальные непустые item_id.")

    modalities = {}
    for name in MODALITIES:
        column = vectors[f"{name}_embedding"].combine_chunks()
        width = column.type.list_size
        values = column.values.to_numpy(zero_copy_only=False).astype(np.float32).reshape(len(keys), width)
        norms = np.sqrt(np.einsum("ij,ij->i", values, values))
        valid = column.is_valid().to_numpy(zero_copy_only=False) & np.isfinite(norms) & (norms > 0)
        np.divide(values, norms[:, None], out=values, where=valid[:, None])
        values[~valid] = 0
        modalities[name] = values, valid
    return keys, modalities


def history_indices(batch, item_index):
    history = batch["history"]
    parents = pc.list_parent_indices(history).to_numpy()
    candidates = item_index.get_indexer(batch["item_id"].to_numpy(zero_copy_only=False))
    viewed = item_index.get_indexer(history.flatten().field("item_id").to_numpy(zero_copy_only=False))
    return parents, candidates, viewed


def mean_cosine(rows, candidates, viewed, vectors, available):
    candidates_per_pair = candidates[rows]
    found = (candidates_per_pair >= 0) & (viewed >= 0)
    rows = rows[found]
    left = candidates_per_pair[found]
    right = viewed[found]
    valid = available[left] & available[right]
    rows = rows[valid]
    scores = np.einsum("ij,ij->i", vectors[left[valid]], vectors[right[valid]]).clip(-1, 1)
    sums = np.bincount(rows, weights=scores, minlength=len(candidates))
    counts = np.bincount(rows, minlength=len(candidates))
    means = np.full(len(candidates), np.nan, dtype=np.float32)
    np.divide(sums, counts, out=means, where=counts > 0)
    return means


def history_batches(data_dir, split, embeddings, batch_size=BATCH_SIZE):
    keys, modalities = embeddings
    source = pq.ParquetFile(data_dir / f"{split}.parquet")
    columns = ["row_id", "item_id", "history.list.element.item_id"]
    for batch in source.iter_batches(batch_size=batch_size, columns=columns):
        indices = history_indices(batch, keys)
        text, image = [mean_cosine(*indices, *modalities[name]) for name in MODALITIES]
        yield batch, text, image


def verify_keys(source_path, feature_path):
    source = pq.read_table(source_path, columns=["row_id"])["row_id"]
    features = pq.read_table(feature_path, columns=["row_id"])["row_id"]
    if pc.count_distinct(source).as_py() != len(source) or not source.equals(features):
        raise ValueError("Ожидались уникальные row_id в исходном порядке и без потери строк.")
    return len(source)


def write_features(data_dir, output_dir, split, batch_size=BATCH_SIZE):
    source_path = data_dir / f"{split}.parquet"
    row_id = pq.read_schema(source_path).field("row_id")
    schema = pa.schema([row_id, *(pa.field(name, pa.float32()) for name in FEATURE_COLUMNS)])
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"{split}.parquet"
    coverage = np.zeros(len(MODALITIES), dtype=np.int64)
    with tempfile.TemporaryDirectory(dir=output_dir) as tmp:
        temporary_path = Path(tmp) / path.name
        with pq.ParquetWriter(temporary_path, schema) as writer:
            for batch, text, image in history_batches(data_dir, split, load_embeddings(data_dir), batch_size):
                values = [pa.array(mean, from_pandas=True) for mean in (text, image)]
                writer.write_batch(pa.RecordBatch.from_arrays([batch["row_id"], *values], schema=schema))
                coverage += [len(value) - value.null_count for value in values]
        rows = verify_keys(source_path, temporary_path)
        temporary_path.replace(path)

    shares = ", ".join(f"{name} {count / max(rows, 1):.2%}" for name, count in zip(MODALITIES, coverage))
    print(f"{path} · {rows:,} строк, ключи совпадают · {shares}")
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("train", "val", "test"), required=True)
    args = parser.parse_args()
    data_dir = Path(os.environ.get("AVITO_DATA_DIR", "data")).expanduser()
    write_features(data_dir, Path("artifacts/history"), args.split)


if __name__ == "__main__":
    main()
