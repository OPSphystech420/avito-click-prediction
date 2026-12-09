"""TabICLv2 на размеченных показах соответствующей категории."""

import argparse
from time import perf_counter

import numpy as np
import torch
from tabicl import TabICLClassifier

from choose import CUTS
from experiment import datasets, save_result
from src.past import absolute_minute

FIELDS = (
    "subcategory", "brand", "condition", "condition_clothing", "condition_furniture", "color",
    "price", "seller_reviews", "seller_rating", "image_count", "has_image", "seller_is_pro",
    "delivery_available", "history_count", "history_same_item", "history_same_subcategory",
    "hist_text_cos_mean", "hist_image_cos_mean", "interest_category_share", "interest_brand_share",
    "interest_joint_max", "market_price_delta_subcategory", "similar_price_delta", "similar_log_demand",
    "alternatives_price_delta", "stream_item_log_shows", "stream_item_log_shows_60m", "stream_item_log_age",
    "stream_item_log_minutes_since", "stream_item_log_session_distinct", "stream_user_log_shows",
    "stream_user_log_minutes_since", "stream_user_item_log_shows", "stream_user_item_log_minutes_since",
    "stream_session_log_request_distinct", "stream_session_item_log_shows", "stream_user_subcategory_log_shows",
    "feed_item_first_request_lift_all", "item_share_subcategory", "item_id_log_shows",
    "item_id_click_lift", "user_id_log_shows", "user_id_click_lift", "user_id_item_id_click_lift",
    "user_id_category_click_lift", "clock_sin", "clock_cos",
    *[f"interest_{mod}_product_{i}" for mod in ("text", "image") for i in range(4)],
)


def run(cut, support):
    start = perf_counter()
    x, y, fit, _, z, labels, ctx, _, _ = datasets(cut, "errors_both_net")
    if cut == "24":
        selected = absolute_minute(ctx).lt(36 * 60)
        z, labels, ctx = z.loc[selected], labels.loc[selected], ctx.loc[selected]
    fields = [name for name in FIELDS if name in x.columns]
    assert "item_id_click_lift" in fields and len(fields) >= 50
    x, z = x[fields], z[fields]
    rng = np.random.default_rng(42)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    torch.set_num_threads(4)
    prediction = np.full(len(ctx), np.nan, np.float64)
    support_sizes, max_diff = {}, 0.
    for category in sorted(ctx.category.unique()):
        available = np.flatnonzero(fit.category.eq(category))
        fit_rows = rng.choice(available, size=min(support, len(available)), replace=False)
        rows = np.flatnonzero(ctx.category.eq(category))
        model = TabICLClassifier(n_estimators=2, kv_cache=True, batch_size=1, device=device,
                                 use_amp=device == "mps", use_fa3=False, n_jobs=4, random_state=42)
        model.fit(x.iloc[fit_rows], y.iloc[fit_rows])
        for batch in np.array_split(rows, (len(rows) + 2047) // 2048):
            prediction[batch] = model.predict_proba(z.iloc[batch])[:, 1]
        first = rows[:1]
        alone = model.predict_proba(z.iloc[first])[:, 1]
        max_diff = max(max_diff, float(np.max(np.abs(alone - prediction[first]))))
        support_sizes[category] = len(fit_rows)
        print(cut, category, len(fit_rows), len(rows), f"{perf_counter() - start:.1f} s", flush=True)
        del model
        if device == "mps":
            torch.mps.empty_cache()
    if not np.isfinite(prediction).all() or max_diff > .002:
        raise ValueError(f"Проверьте вероятности и независимость строк. Разница {max_diff:g}")
    save_result(f"retrieval-tabicl-{support}-{cut}", labels, prediction, ctx, fit,
                {"seconds": perf_counter() - start, "support": support_sizes, "features": fields,
                 "single_row_max_delta": max_diff, "device": device})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cut", choices=(*CUTS, "official"), required=True)
    parser.add_argument("--support", type=int, default=16384)
    args = parser.parse_args()
    run(args.cut, args.support)
