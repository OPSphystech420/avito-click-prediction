"""Порядок просмотров и кодирование числовых признаков."""

import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from sequence_net import CandidateScorer


HISTORY = 16
WIDTH = 48
VARIANTS = ("attention", "pretrained", "spline", "experts")
SPLINES = (
    "price", "seller_reviews", "seller_rating", "image_count", "history_count",
    "stream_item_log_shows", "stream_item_log_minutes_since", "stream_item_log_age",
    "stream_item_log_session_distinct", "stream_user_log_shows",
    "stream_user_log_minutes_since", "stream_user_log_request_distinct",
    "stream_user_log_item_distinct", "stream_user_item_log_shows",
    "stream_user_item_log_minutes_since", "stream_user_subcategory_log_shows",
    "stream_user_subcategory_price_delta", "stream_user_category_price_delta",
    "stream_session_log_shows", "stream_session_log_request_distinct",
    "stream_session_log_item_distinct", "stream_session_item_log_shows",
    "hist_text_cos_mean", "hist_image_cos_mean", "item_id_log_shows",
    "item_id_click_lift", "user_id_log_shows", "user_id_click_lift",
    "item_share_subcategory", "price_dev_subcategory",
)


class AttentionBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(WIDTH)
        self.attention = nn.MultiheadAttention(WIDTH, 4, batch_first=True, dropout=.1)
        self.feed_forward = nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, 2 * WIDTH),
                                          nn.GELU(), nn.Dropout(.1), nn.Linear(2 * WIDTH, WIDTH))

    def forward(self, tokens, padding):
        normal = self.norm(tokens)
        attended, _ = self.attention(normal, normal, normal, key_padding_mask=padding, need_weights=False)
        tokens = tokens + attended
        return tokens + self.feed_forward(tokens)


def pool(tokens, query, valid, bias):
    scores = (tokens * query[:, None, :]).sum(-1) / math.sqrt(WIDTH) + bias
    weights = scores.masked_fill(~valid, -1e4).softmax(dim=1) * valid
    return (tokens * weights[:, :, None]).sum(1)


class SequenceScorer(nn.Module):
    def __init__(self, dense_size, sizes, content_size):
        super().__init__()
        self.encode = nn.Sequential(nn.Linear(content_size, WIDTH), nn.LayerNorm(WIDTH), nn.SiLU())
        self.position = nn.Parameter(torch.randn(HISTORY, WIDTH) * .02)
        self.summary = nn.Parameter(torch.zeros(1, 1, WIDTH))
        self.gap = nn.Linear(1, WIDTH)
        self.blocks = nn.ModuleList([AttentionBlock(), AttentionBlock()])
        self.query = nn.Linear(WIDTH, WIDTH)
        self.exposure_query = nn.Linear(WIDTH, WIDTH)
        self.exposure_age = nn.Linear(2, 1)
        self.cat = nn.ModuleList(nn.Embedding(size, min(12, max(3, round(size ** .26))), padding_idx=0)
                                 for size in sizes)
        head_size = dense_size + 6 * WIDTH + sum(layer.embedding_dim for layer in self.cat)
        self.head = nn.Sequential(nn.Linear(head_size, 128), nn.BatchNorm1d(128), nn.SiLU(), nn.Dropout(.18),
                                  nn.Linear(128, 64), nn.SiLU(), nn.Dropout(.15), nn.Linear(64, 1))

    def history(self, visits, ages, catalog):
        valid = visits.ne(0)
        latest = ages.masked_fill(~valid, 1e4).amin(dim=1, keepdim=True)
        gap = (ages - latest).masked_fill(~valid, 0)
        tokens = self.encode(catalog[visits]) + self.position[:visits.shape[1]] + self.gap(gap[:, :, None])
        tokens = torch.cat((self.summary.expand(len(visits), -1, -1), tokens), dim=1)
        padding = F.pad(~valid, (1, 0), value=False)
        for block in self.blocks:
            tokens = block(tokens, padding)
        return tokens, valid

    def forward(self, dense, category, item, visits, visit_age, recent, recent_age, same_session, catalog):
        if self.training:
            category = category.masked_fill(torch.rand(category.shape, device=category.device) < .12, 0)
        candidate = self.encode(catalog[item])
        cat = [embedding(category[:, i]) for i, embedding in enumerate(self.cat)]
        ages = visit_age[:, :HISTORY]
        history, valid = self.history(visits[:, :HISTORY], ages, catalog)
        summary = history[:, 0] * valid.any(dim=1, keepdim=True)
        interests = pool(history[:, 1:], self.query(candidate), valid, -ages * .15)
        earlier_shows = self.encode(catalog[recent])
        bias = self.exposure_age(torch.stack((recent_age, same_session), dim=-1)).squeeze(-1)
        viewed = pool(earlier_shows, self.exposure_query(candidate), recent.ne(0), bias)
        features = [dense, *cat, candidate, summary, interests, candidate * interests, viewed, candidate * viewed]
        return self.head(torch.cat(features, dim=1)).squeeze(1)


class SplineScorer(CandidateScorer):
    def __init__(self, dense, columns, sizes, content_size):
        indices = [columns.get_loc(name) for name in SPLINES if name in columns]
        levels = np.array([.01, .1, .25, .5, .75, .9, .99])
        knots = np.quantile(dense[:, indices], levels, axis=0).T.astype(np.float32)
        super().__init__(dense.shape[1] + (len(levels) - 1) * len(indices), sizes, content_size, "current", False)
        self.register_buffer("columns", torch.as_tensor(indices, dtype=torch.long))
        self.register_buffer("starts", torch.from_numpy(knots[:, :-1].copy()))
        spans = np.diff(knots, axis=1)
        self.register_buffer("slopes", torch.from_numpy(np.divide(1., spans, out=np.zeros_like(spans), where=spans > 1e-5)))

    def forward(self, dense, category, item, visits, visit_age, recent, recent_age, same_session, content):
        piece = (dense[:, self.columns, None] - self.starts) * self.slopes
        features = torch.cat((dense, piece.clamp(0, 1).flatten(1)), dim=1)
        return super().forward(features, category, item, visits, visit_age, recent, recent_age, same_session, content)


class ExpertHeads(nn.Module):
    def __init__(self):
        super().__init__()
        self.shared = nn.Linear(64, 1)
        self.experts = nn.ModuleList(nn.Sequential(nn.Linear(64, 24), nn.SiLU(), nn.Linear(24, 1))
                                     for _ in range(4))

    def forward(self, features):
        shared = self.shared(features)
        return shared + .5 * torch.cat([expert(features) for expert in self.experts], dim=1)


class ExpertScorer(SplineScorer):
    def __init__(self, dense, columns, sizes, content_size):
        super().__init__(dense, columns, sizes, content_size)
        self.head[-1] = ExpertHeads()

    def forward(self, dense, category, item, visits, visit_age, recent, recent_age, same_session, content):
        scores = super().forward(dense, category, item, visits, visit_age, recent, recent_age, same_session, content)
        group = visits.ne(0).any(dim=1).long() + 2 * recent.ne(0).any(dim=1).long()
        return scores.gather(1, group[:, None]).squeeze(1)


def sample_prefix(visits, ages, lengths, rng):
    position = np.arange(len(visits))
    target = rng.integers(lengths - 1)
    source = target[:, None] + np.arange(1, HISTORY + 1)
    prefix = np.where(source < lengths[:, None], visits[position[:, None], source.clip(max=visits.shape[1] - 1)], 0)
    time = np.where(source < lengths[:, None], ages[position[:, None], source.clip(max=visits.shape[1] - 1)], 0)
    return prefix, time, visits[position, target]


def pretrain(model, visits, ages, catalog, rng):
    order = np.argsort(visits == 0, axis=1, kind="stable")
    visits = np.take_along_axis(visits, order, axis=1)
    ages = np.take_along_axis(ages, order, axis=1)
    lengths = (visits > 0).sum(1)
    enough = lengths >= 2
    visits, ages, lengths = visits[enough], ages[enough], lengths[enough]
    query = nn.Linear(WIDTH, WIDTH).to(catalog.device)
    optimizer = torch.optim.AdamW([*model.parameters(), *query.parameters()], lr=.0012)
    model.train()
    print("devices with two or more historical views", len(lengths), flush=True)
    for epoch in range(4):
        total = 0.
        batches = np.array_split(rng.permutation(len(lengths)), max(1, math.ceil(len(lengths) / 512)))
        for rows in batches:
            old, gap, target = (torch.as_tensor(x, device=catalog.device)
                                for x in sample_prefix(visits[rows], ages[rows], lengths[rows], rng))
            optimizer.zero_grad(set_to_none=True)
            tokens, _ = model.history(old, gap, catalog)
            profile = F.normalize(query(tokens[:, 0]), dim=1)
            candidate = F.normalize(model.encode(catalog[target]), dim=1)
            labels = torch.arange(len(target), device=catalog.device)
            same = target[:, None].eq(target[None, :]) & labels[:, None].ne(labels[None, :])
            logits = (profile @ candidate.T * 14.).masked_fill(same, -1e4)
            loss = F.cross_entropy(logits, labels)
            loss.backward()
            optimizer.step()
            total += loss.detach().item()
        print("next view", epoch + 1, f"loss {total / len(batches):.4f}", flush=True)
    return int(len(lengths))
