"""Проверка границы доступности и пустой истории кликов."""

import numpy as np
import torch

from next.retrieval.memory import BLOCK, ClickMemory, build_snapshots, summarize


def main():
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    item = np.array([1, 2, 2, 3, 1, 2])
    cohort = np.array([0, 0, 1, 0, 0, 0])
    category = np.zeros_like(item)
    time = np.array([1, BLOCK - 1, BLOCK, BLOCK + 1, 2 * BLOCK, 2 * BLOCK + 1])
    clicked = np.array([1, 0, 1, 1, 0, 1])
    cutoffs = np.array([0, BLOCK, 2 * BLOCK])
    full = build_snapshots(item, cohort, category, time, clicked, cutoffs, 5)
    for i, cutoff in enumerate(cutoffs):
        past = time < cutoff
        prefix = build_snapshots(item[past], cohort[past], category[past], time[past], clicked[past], [cutoff], 5)
        for all_rows, only_past in zip(full, prefix):
            np.testing.assert_array_equal(all_rows[i], only_past[0])
    assert full[0][1, 1, 0, 0] == 1 and full[0][1, 2, 0, 0] == 1
    assert full[0][1, 2, 1, 0] == 0 and full[0][2, 2, 1, 0] == 1
    refs = np.array([[0, 0], [2, 3], [1, 3], [2, 1], [1, 2]], dtype=np.int32)
    sim = (refs > 0).astype(np.float32) * .8
    memory = ClickMemory(refs, sim, *full, device)
    query = torch.tensor([[1, 0, 1, 0], [2, 0, 0, 0], [0, 0, 1, 0]], device=device)
    tokens, valid = memory.read(query)
    torch.testing.assert_close(valid.cpu(), torch.tensor([[True, True, False], [False] * 3, [False] * 3]))
    aggregate = summarize(tokens, valid)
    assert torch.isfinite(aggregate).all() and torch.count_nonzero(aggregate[1:]) == 0
    torch.testing.assert_close(aggregate[:1], summarize(*memory.read(query[:1])))
    print(f"Граница меток, соседи и пустой префикс проверены на {device}.")


if __name__ == "__main__":
    main()
