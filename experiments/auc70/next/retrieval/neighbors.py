"""Ближайшие объявления по статическим эмбеддингам каталога."""

from time import perf_counter

import numpy as np
import torch

from next.errors.neighbors import candidate_vectors
from prepare import ROOT

NEIGHBORS = 32
PATH = ROOT / "retrieval-catalog.npz"


def nearest(catalog, device, k=NEIGHBORS):
    codes = torch.as_tensor(candidate_vectors(catalog), device=device)
    norms = codes.norm(dim=1)
    codes = codes / norms[:, None].clamp_min(1e-8)
    rows = torch.arange(len(codes), device=device)
    indices = np.zeros((len(codes), k), dtype=np.int32)
    similarity = np.zeros((len(codes), k), dtype=np.float32)
    with torch.inference_mode():
        for start in range(0, len(codes), 384):
            stop = min(start + 384, len(codes))
            dist = codes[start:stop] @ codes.T
            valid = (norms > 0)[None, :] & (rows[None, :] != rows[start:stop, None])
            value, ids = dist.masked_fill(~valid, -2.).topk(k, dim=1)
            keep = (value > 0) & (norms[start:stop] > 0)[:, None]
            indices[start:stop] = ids.masked_fill(~keep, 0).cpu().numpy()
            similarity[start:stop] = value.masked_fill(~keep, 0).cpu().numpy()
    return indices, similarity


if __name__ == "__main__":
    start = perf_counter()
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    torch.set_num_threads(8)
    indices, similarity = nearest(np.load(ROOT / "catalog.npy"), device)
    np.savez_compressed(PATH, indices=indices, similarity=similarity)
    print(f"{len(indices)} объявлений на {device} за {perf_counter() - start:.1f} с")
