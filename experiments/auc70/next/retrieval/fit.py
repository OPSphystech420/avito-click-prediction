"""Модель с обучаемым вниманием к прошлым кликам похожих объявлений."""

import argparse
import math
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch import nn

from choose import CUTS
from experiment import datasets, save_result
from next.retrieval.memory import FIELDS, memory_inputs, summarize
from prepare import ROOT
from sequence_net import CandidateScorer, encode_cats, encode_dense, load_sequences, score
from src.past import absolute_minute


class RetrievalScorer(CandidateScorer):
    def __init__(self, numeric, sizes, content, memory):
        width = len(FIELDS)
        super().__init__(numeric + 3 * width + 1, sizes, content, "current", False)
        self.memory = memory
        self.compare = nn.Sequential(nn.Linear(width, 24), nn.SiLU(), nn.Linear(24, 16))
        self.focus = nn.Sequential(nn.Linear(numeric, 32), nn.SiLU(), nn.Linear(32, 16))

    def forward(self, dense, category, item, visits, visit_age, recent, recent_age, same_session, query, catalog):
        tokens, valid = self.memory.read(query)
        match = (self.compare(tokens) * self.focus(dense)[:, None]).sum(dim=2) / 4 + 4 * tokens[:, :, 0]
        weights = match.masked_fill(~valid, -1e4).softmax(dim=1) * valid
        pooled = (tokens * weights[:, :, None]).sum(dim=1)
        augmented = torch.cat((dense, summarize(tokens, valid), pooled), dim=1)
        return super().forward(augmented, category, item, visits, visit_age, recent, recent_age, same_session, catalog)


def run(cut, seed, fit_model, half_life):
    start = perf_counter()
    x, y, fit, train_rows, z, labels, ctx, val_rows, config = datasets(cut, "errors_both_net")
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    torch.set_num_threads(4)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    val_split = "val" if cut == "official" else "train"
    train_seq = load_sequences("train", train_rows, device)
    val_seq = load_sequences(val_split, val_rows, device)
    items = torch.cat((train_seq[0], val_seq[0])).cpu().numpy()
    memory, query = memory_inputs(fit, ctx, x, z, y, items, device)
    columns = [*(f"retrieval_own_{name}" for name in FIELDS[1:]),
               *(f"retrieval_peers_{name}" for name in FIELDS), "retrieval_spread", "retrieval_log_neighbors"]
    with torch.inference_mode():
        features = torch.cat([summarize(*memory.read(batch)).cpu() for batch in query.split(8192)]).numpy()
    fixed = pd.DataFrame(features, index=x.index.append(z.index), columns=columns)
    fixed.to_parquet(ROOT / f"retrieval-features-{cut}.parquet")
    print(f"{cut} доступные соседи {fixed.loc[z.index, 'retrieval_log_neighbors'].gt(0).mean():.3%}",
          f"{perf_counter() - start:.1f} с", flush=True)
    if not fit_model:
        return
    fields = config["categorical"]
    numeric, right, _ = encode_dense(x, z, fields)
    category, val_cat, vocab = encode_cats(x, z, fit, ctx, fields, False)
    train = (torch.as_tensor(numeric, device=device), torch.as_tensor(category, device=device),
             *train_seq, query[:len(fit)])
    val = (torch.as_tensor(right, device=device), torch.as_tensor(val_cat, device=device),
           *val_seq, query[len(fit):])
    catalog = torch.as_tensor(np.load(ROOT / "catalog.npy"), device=device)
    model = RetrievalScorer(numeric.shape[1], [1 + len(value) for value in vocab], catalog.shape[1], memory).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0012, weight_decay=.0035)
    target = torch.as_tensor(y.to_numpy(np.float32), device=device)
    weights = None
    if half_life:
        minute = absolute_minute(fit).to_numpy()
        discount = np.exp2((minute - minute.max()) / (60. * half_life))
        weights = torch.as_tensor(discount.astype(np.float32), device=device)
    loss = nn.BCEWithLogitsLoss(reduction="none" if half_life else "mean")
    del x, z, fixed
    variant = f"attention-decay{half_life:g}" if half_life else "attention"
    name = f"retrieval-{variant}-{cut}-s{seed}"
    snapshots = []
    size = 2048
    for epoch in range(1, 7):
        model.train()
        if epoch == 4:
            optimizer.param_groups[0]["lr"] *= .5
        for rows in np.array_split(rng.permutation(len(y)), math.ceil(len(y) / size)):
            index = torch.as_tensor(rows, device=device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(*(array[index] for array in train), catalog)
            error = loss(logits, target[index])
            if weights is not None:
                weight = weights[index]
                error = (error * weight).sum() / weight.sum()
            error.backward()
            optimizer.step()
        print(cut, epoch, f"{perf_counter() - start:.1f} с", flush=True)
        if epoch in (3, 4, 6):
            snapshots.append(score(model, val, catalog, size))
            if cut == "official":
                torch.save(model.state_dict(), ROOT / f"{name}-{epoch}.pt")
    save_result(name, labels, np.mean(snapshots, axis=0), ctx, fit,
                {"seconds": perf_counter() - start, "device": device, "seed": seed, "half_life_hours": half_life})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cut", choices=(*CUTS, "official"), required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--half-life", type=float, default=0.)
    parser.add_argument("--stats-only", action="store_true")
    args = parser.parse_args()
    if not math.isfinite(args.half_life) or args.half_life < 0:
        parser.error("--half-life должен быть конечным неотрицательным числом")
    run(args.cut, args.seed, not args.stats_only, args.half_life)
