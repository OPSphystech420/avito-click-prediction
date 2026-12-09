"""FFM и внимание между признаками одного показа."""

import argparse
import math
from time import perf_counter

import joblib
import numpy as np
import torch
from torch import nn

from choose import CUTS
from experiment import datasets, save_result
from prepare import ROOT
from sequence_net import encode_cats, encode_dense, score
from src.past import absolute_minute

MODELS = ("ffm", "ffm-regularized", "ft")
CATS = ("category", "subcategory", "brand", "color", "condition", "material", "condition_clothing",
        "condition_furniture", "product_kind", "size", "shoe_size", "listing_kind")
NUMERIC = (
    "price", "seller_rating", "seller_reviews", "image_count", "has_image", "seller_is_pro", "delivery_available",
    "history_count", "history_same_item", "history_same_subcategory",
    "hist_text_cos_mean", "hist_image_cos_mean", "interest_category_share", "interest_joint_max",
    "similar_price_delta", "similar_log_demand", "alternatives_price_delta",
    "market_price_delta_subcategory", "item_id_log_shows", "item_id_click_lift",
    "user_id_log_shows", "user_id_click_lift", "user_id_item_id_click_lift",
    "stream_item_log_shows_60m", "stream_item_log_age", "stream_item_log_minutes_since",
    "stream_user_log_shows", "stream_user_item_log_shows", "stream_session_log_request_distinct",
    "feed_item_first_request_lift_all", "clock_sin", "clock_cos",
)
FFM_NUMERIC = (
    "price", "seller_rating", "seller_reviews", "image_count", "has_image", "delivery_available", "history_count",
    "similar_price_delta", "item_id_log_shows", "item_id_click_lift", "user_id_log_shows",
    "stream_user_log_shows", "stream_user_item_log_shows", "stream_session_log_request_distinct",
)


def offsets(left, right, sizes):
    starts = np.r_[0, np.cumsum(sizes[:-1])].astype(np.int32)
    return np.where(left > 0, left + starts, 0), np.where(right > 0, right + starts, 0)


def bucket_fields(x, z, fields):
    a, b, sizes, bins = [], [], [], {}
    quantiles = (.05, .15, .3, .5, .7, .85, .95)
    for name in fields:
        train = x[name].to_numpy(np.float32, na_value=np.nan)
        val = z[name].to_numpy(np.float32, na_value=np.nan)
        finite = train[np.isfinite(train)]
        if not len(finite):
            continue
        knots = np.unique(np.quantile(finite, quantiles))
        a.append(np.where(np.isfinite(train), 1 + np.searchsorted(knots, train), 0))
        b.append(np.where(np.isfinite(val), 1 + np.searchsorted(knots, val), 0))
        sizes.append(len(knots) + 1)
        bins[name] = knots
    return np.column_stack(a).astype(np.int32), np.column_stack(b).astype(np.int32), sizes, bins


def dense_head(width):
    return nn.Sequential(nn.Linear(width, 128), nn.BatchNorm1d(128), nn.SiLU(), nn.Dropout(.18),
                         nn.Linear(128, 64), nn.SiLU(), nn.Dropout(.15), nn.Linear(64, 1))


class FFM(nn.Module):
    def __init__(self, dense, fields, values, content, regularized=False):
        super().__init__()
        self.fields = fields
        self.dim = 6
        self.factor = nn.Embedding(values, fields * self.dim, padding_idx=0)
        self.linear = nn.Embedding(values, 1, padding_idx=0)
        self.content = nn.Sequential(nn.Linear(content, 64), nn.LayerNorm(64), nn.SiLU())
        self.categories = nn.Embedding(values, 4, padding_idx=0) if regularized else None
        self.base = dense_head(dense + 64 + (4 * fields if regularized else 0))
        self.strength = .35 if regularized else 1.
        self.register_buffer("pairs", torch.triu_indices(fields, fields, offset=1))
        nn.init.normal_(self.factor.weight, std=.04)
        nn.init.zeros_(self.linear.weight)
        with torch.no_grad():
            self.factor.weight[0].zero_()

    def interactions(self, code):
        u, v = self.pairs
        factors = self.factor(code).reshape(len(code), self.fields, self.fields, self.dim)
        return (factors[:, u, v] * factors[:, v, u]).sum(dim=(1, 2))

    def forward(self, dense, code, item, catalog):
        if self.training:
            dropout = .18 if self.categories is not None else .1
            code = code.masked_fill(torch.rand(code.shape, device=code.device) < dropout, 0)
        context = self.content(catalog[item])
        linear = self.linear(code).sum(dim=1).squeeze(-1)
        base = [dense, context]
        if self.categories is not None:
            base.append(self.categories(code).flatten(1))
        return self.base(torch.cat(base, dim=1)).squeeze(-1) + self.strength * (linear + self.interactions(code))


class FTTransformer(nn.Module):
    def __init__(self, dense, columns, values, content):
        super().__init__()
        width = 48
        self.register_buffer("columns", torch.tensor(columns, dtype=torch.long))
        self.multiplier = nn.Parameter(torch.randn(len(columns), width) * .12)
        self.bias = nn.Parameter(torch.randn(len(columns), width) * .12)
        self.cls = nn.Parameter(torch.randn(1, 1, width) * .02)
        self.categories = nn.Embedding(values, width, padding_idx=0)
        self.content = nn.Sequential(nn.Linear(content, width), nn.LayerNorm(width))
        self.transformer = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(width, 4, 2 * width, .1, activation="gelu", batch_first=True, norm_first=True),
            num_layers=2, enable_nested_tensor=False,
        )
        self.base = dense_head(dense + width)
        self.head = nn.Sequential(nn.LayerNorm(width), nn.GELU(), nn.Linear(width, 1))

    def forward(self, dense, code, item, catalog):
        if self.training:
            code = code.masked_fill(torch.rand(code.shape, device=code.device) < .1, 0)
        context = self.content(catalog[item])
        numeric = dense[:, self.columns, None] * self.multiplier + self.bias
        tokens = torch.cat((self.cls.expand(len(dense), -1, -1), context[:, None], self.categories(code), numeric), dim=1)
        encoded = self.transformer(tokens)[:, 0]
        raw = self.base(torch.cat((dense, context), dim=1))
        return (raw + self.head(encoded)).squeeze(1)


def fit_models(cut, models, seed):
    x, y, fit, train_rows, z, labels, ctx, val_rows, config = datasets(cut, "errors_both_net")
    if cut == "24":
        within = absolute_minute(ctx).lt(36 * 60)
        z, labels, ctx, val_rows = z.loc[within], labels.loc[within], ctx.loc[within], val_rows[within.to_numpy()]
    fields = config["categorical"]
    numeric, val_numeric, scaling = encode_dense(x, z, fields)
    cat, val_cat, vocab = encode_cats(x, z, fit, ctx, CATS, False)
    cat_sizes = [len(v) for v in vocab]
    numeric_fields = x.columns.drop(fields)
    indices = [numeric_fields.get_loc(field) for field in NUMERIC if field in numeric_fields]
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    torch.set_num_threads(4)
    catalog = torch.as_tensor(np.load(ROOT / "catalog.npy"), device=device)
    left, right = (torch.as_tensor(v, device=device) for v in (numeric, val_numeric))
    with np.load(ROOT / "sequences-train.npz") as f:
        item = torch.as_tensor(f["items"][train_rows], device=device)
    suffix = "val" if cut == "official" else "train"
    with np.load(ROOT / f"sequences-{suffix}.npz") as f:
        val_item = torch.as_tensor(f["items"][val_rows], device=device)
    target = torch.as_tensor(y.to_numpy(np.float32), device=device)

    for name in models:
        timer = perf_counter()
        rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
        if name in ("ffm", "ffm-regularized"):
            a, b, counts, knots = bucket_fields(x, z, FFM_NUMERIC)
            sizes = cat_sizes + counts
            codes = offsets(np.column_stack((cat, a)), np.column_stack((val_cat, b)), sizes)
            model = FFM(numeric.shape[1], codes[0].shape[1], sum(sizes) + 1, catalog.shape[1],
                        regularized=name == "ffm-regularized")
            size = 1536
        else:
            sizes, knots = cat_sizes, {}
            codes = offsets(cat, val_cat, sizes)
            model = FTTransformer(numeric.shape[1], indices, sum(sizes) + 1, catalog.shape[1])
            size = 1024
        train = (left, torch.as_tensor(codes[0], device=device), item)
        val = (right, torch.as_tensor(codes[1], device=device), val_item)
        model = model.to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.0012, weight_decay=.006)
        loss = nn.BCEWithLogitsLoss()
        out = []
        tag = f"remaining-{name}-{cut}-s{seed}"
        print(tag, len(fit), len(ctx), device, flush=True)
        for epoch in range(1, 7):
            model.train()
            if epoch == 4:
                optimizer.param_groups[0]["lr"] *= .5
            for rows in np.array_split(rng.permutation(len(y)), math.ceil(len(y) / size)):
                index = torch.as_tensor(rows, device=device)
                optimizer.zero_grad(set_to_none=True)
                logits = model(*(v[index] for v in train), catalog)
                loss(logits, target[index]).backward()
                optimizer.step()
            print(tag, epoch, f"{perf_counter() - timer:.1f} s", flush=True)
            if epoch in (3, 4, 6):
                out.append(score(model, val, catalog, size))
                if cut == "official":
                    state = {key: value.cpu() for key, value in model.state_dict().items()}
                    torch.save(state, ROOT / f"{tag}-{epoch}.pt")
        save_result(tag, labels, np.mean(out, axis=0), ctx, fit,
                    {"seconds": perf_counter() - timer, "seed": seed, "device": device, "variant": name})
        if cut == "official":
            joblib.dump({"vocab": vocab, "knots": knots, "numeric": scaling, "sizes": sizes,
                         "indices": indices, "categorical": fields}, ROOT / f"{tag}-pre.joblib")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cut", choices=(*CUTS, "official"), required=True)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    fit_models(args.cut, args.models, args.seed)
