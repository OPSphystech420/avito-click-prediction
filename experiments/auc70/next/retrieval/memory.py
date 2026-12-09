"""Статистики кликов по текущему объявлению и его соседям."""

import numpy as np
import pandas as pd
import torch

from next.retrieval.neighbors import PATH
from src.past import absolute_minute

BLOCK = 180
LAG = 180
COHORTS = 4
CATEGORIES = ("bags", "chairs", "lighting", "sneakers")
FIELDS = ("cosine", "log_count", "log_cohort", "log_recent", "lift", "cohort_lift", "recent_shift")


def build_snapshots(item, state, category, time, clicked, cutoffs, catalog_size):
    bank = np.zeros((len(cutoffs), catalog_size, COHORTS, 4), np.float32)
    priors = np.full((len(cutoffs), len(CATEGORIES), COHORTS + 1), .1, np.float32)
    for i, cutoff in enumerate(cutoffs):
        past = time < cutoff
        y = clicked[past]
        if not len(y):
            continue
        category_id = category[past] * COHORTS + state[past]
        width = len(CATEGORIES) * COHORTS
        hits = np.bincount(category_id, weights=y, minlength=width).reshape(-1, COHORTS)
        count = np.bincount(category_id, minlength=width).reshape(-1, COHORTS)
        overall = (y.sum() + 1.) / (len(y) + 10.)
        category_prior = (hits.sum(1) + 40 * overall) / (count.sum(1) + 40)
        priors[i, :, :COHORTS] = (hits + 40 * category_prior[:, None]) / (count + 40)
        priors[i, :, COHORTS] = category_prior
        ids = item[past] * COHORTS + state[past]
        decay = np.exp2(-(cutoff - time[past]) / 360.)
        stats = bank[i].reshape(-1, 4)
        for j, weight in enumerate((None, y, decay, decay * y)):
            stats[:, j] = np.bincount(ids, weights=weight, minlength=catalog_size * COHORTS)
        bank[i, 0] = 0
    return bank, priors


def states(frame):
    view = frame.history_count.gt(0).to_numpy(dtype=np.int64)
    shown = frame.stream_user_log_shows.gt(0).to_numpy(dtype=np.int64)
    return view + 2 * shown


class ClickMemory:
    def __init__(self, indices, similarity, bank, prior, device):
        self.indices = torch.as_tensor(indices, device=device)
        self.similarity = torch.as_tensor(similarity, device=device)
        self.bank = torch.as_tensor(bank, device=device)
        self.total = self.bank.sum(2)
        self.prior = torch.as_tensor(prior, device=device)

    def read(self, query):
        item, cohort, snapshot, category = query.T
        ref = torch.cat((item[:, None].to(torch.int32), self.indices[item]), dim=1)
        sim = torch.cat((self.similarity.new_ones((len(item), 1)), self.similarity[item]), dim=1)
        overall = self.total[snapshot[:, None], ref]
        cohort_stats = self.bank[snapshot[:, None], ref, cohort[:, None]]
        n, k = overall[:, :, :2].unbind(dim=2)
        nc, kc, nr, kr = cohort_stats.unbind(dim=2)
        cat_rate = self.prior[snapshot, category, COHORTS][:, None]
        cohort_rate = self.prior[snapshot, category, cohort][:, None]
        posterior = (k + 25 * cat_rate) / (n + 25)
        lift = posterior.logit(eps=1e-5) - cat_rate.logit(eps=1e-5)
        shift = (cohort_rate.logit(eps=1e-5) + lift).sigmoid()
        matched = (kc + 18 * shift) / (nc + 18)
        recent = (kr + 8 * matched) / (nr + 8)
        matched_lift = matched.logit(eps=1e-5) - cohort_rate.logit(eps=1e-5)
        recency = recent.logit(eps=1e-5) - matched.logit(eps=1e-5)
        tokens = torch.stack((sim, n.log1p(), nc.log1p(), nr.log1p(), lift, matched_lift, recency), dim=-1)
        valid = ref.ne(0) & n.gt(0)
        return tokens * valid[:, :, None], valid


def memory_inputs(fit, score, x, z, clicked, item, device):
    if not fit.index.equals(clicked.index) or not fit.index.equals(x.index) or not score.index.equals(z.index):
        raise ValueError("Ключи строк и меток различаются")
    time = np.concatenate((absolute_minute(fit).to_numpy(), absolute_minute(score).to_numpy()))
    category = pd.concat([fit.category, score.category]).map({name: i for i, name in enumerate(CATEGORIES)})
    if category.isna().any():
        raise ValueError("Неизвестная категория объявления")
    category = category.to_numpy(np.int64)
    state = np.concatenate((states(x), states(z)))
    cutoffs, blocks = np.unique(np.maximum(0, time // BLOCK * BLOCK - LAG), return_inverse=True)
    n = len(fit)
    with np.load(PATH) as cached:
        indices, similarity = cached["indices"], cached["similarity"]
    bank, priors = build_snapshots(item[:n], state[:n], category[:n], time[:n], clicked.to_numpy(),
                                   cutoffs, len(indices))
    queries = torch.as_tensor(np.column_stack((item, state, blocks, category)), device=device)
    return ClickMemory(indices, similarity, bank, priors, device), queries


def summarize(tokens, valid):
    refs = tokens[:, 1:]
    weights = ((refs[:, :, 0] - 1) / .12).exp() * refs[:, :, 1].sqrt() * valid[:, 1:]
    denom = weights.sum(dim=1, keepdim=True)
    weights = weights / denom.clamp_min(1e-8)
    mean = (weights[:, :, None] * refs).sum(dim=1)
    spread = (weights * (refs[:, :, 5] - mean[:, 5:6]).square()).sum(dim=1).sqrt()
    count = valid[:, 1:].sum(dim=1).log1p()
    return torch.cat((tokens[:, 0, 1:], mean, spread[:, None], count[:, None]), dim=1)
