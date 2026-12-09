"""Обучение новых моделей на тех же временных срезах."""

import argparse
import math
from time import perf_counter

import joblib
import numpy as np
import torch
from torch import nn

from choose import CUTS
from experiment import datasets, save_result
from next.session.models import VARIANTS, ExpertScorer, SequenceScorer, SplineScorer, pretrain
from prepare import ROOT
from sequence_net import encode_cats, encode_dense, load_sequences, score


def fit_models(cut, variants, seed=42):
    x, y, fit, train_rows, z, labels, ctx, val_rows, config = datasets(cut, "errors_both_net")
    fields = config["categorical"]
    numeric, val_numeric, scaler = encode_dense(x, z, fields)
    category, val_cat, vocab = encode_cats(x, z, fit, ctx, fields, False)
    columns = x.columns.drop(fields)
    sizes = [len(values) + 1 for values in vocab]
    val_split = "val" if cut == "official" else "train"
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    torch.set_num_threads(4)
    catalog = torch.as_tensor(np.load(ROOT / "catalog.npy"), device=device)
    train_seq = load_sequences("train", train_rows, device)
    train = (torch.as_tensor(numeric, device=device), torch.as_tensor(category, device=device), *train_seq)
    val = (torch.as_tensor(val_numeric, device=device), torch.as_tensor(val_cat, device=device),
           *load_sequences(val_split, val_rows, device))
    clicked = torch.as_tensor(y.to_numpy(np.float32), device=device)
    del x, z, val_numeric, category, val_cat

    for variant in variants:
        tag = f"session-{variant}-{cut}-s{seed}"
        start = perf_counter()
        torch.manual_seed(seed)
        print(tag, device, len(fit), len(ctx), flush=True)
        users = 0
        if variant in ("spline", "experts"):
            scorer = ExpertScorer if variant == "experts" else SplineScorer
            model = scorer(numeric, columns, sizes, catalog.shape[1]).to(device)
            size = 4096
        else:
            model = SequenceScorer(numeric.shape[1], sizes, catalog.shape[1]).to(device)
            size = 1024
        if variant == "pretrained":
            with np.load(ROOT / "sequences-train.npz") as f:
                visits = f["visits"][train_rows]
                ages = f["visit_age"][train_rows]
            order = np.argsort(-(visits != 0).sum(1), kind="stable")
            distinct = order[~fit.user_id.iloc[order].duplicated().to_numpy()]
            users = pretrain(model, visits[distinct], ages[distinct], catalog, np.random.default_rng(seed))
            del visits, ages
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.0012, weight_decay=.0035)
        loss_fn = nn.BCEWithLogitsLoss()
        snapshots = []
        for epoch in range(1, 7):
            model.train()
            if epoch == 4:
                optimizer.param_groups[0]["lr"] *= .5
            for rows in np.array_split(rng.permutation(len(y)), math.ceil(len(y) / size)):
                index = torch.as_tensor(rows, device=device)
                optimizer.zero_grad(set_to_none=True)
                output = model(*(values[index] for values in train), catalog)
                loss_fn(output, clicked[index]).backward()
                optimizer.step()
            print(tag, "epoch", epoch, f"{perf_counter() - start:.1f} s", flush=True)
            if epoch in (3, 4, 6):
                snapshots.append(score(model, val, catalog, size))
                if cut == "official":
                    torch.save({name: value.cpu() for name, value in model.state_dict().items()},
                               ROOT / f"{tag}-{epoch}.pt")
        scores = np.mean(snapshots, axis=0)
        if not np.isfinite(scores).all():
            raise ValueError(f"Некорректные вероятности {tag}")
        save_result(tag, labels, scores, ctx, fit,
                    {"pretrain_devices": users, "seconds": perf_counter() - start, "seed": seed, "device": device})
        if cut == "official":
            joblib.dump({"numeric": scaler, "vocab": vocab, "fields": fields}, ROOT / f"{tag}-pre.joblib")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cut", choices=(*CUTS, "official"), required=True)
    parser.add_argument("--models", choices=VARIANTS, nargs="+", default=VARIANTS)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    fit_models(args.cut, args.models, args.seed)


if __name__ == "__main__":
    main()
