"""Проверка калибровки баллов на более позднем периоде внутри train."""

import json

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import OneHotEncoder

from experiment import temporal_masks
from slices import NO_SIGNAL, OUT, current_prediction, loss_matrix, split
from src.past import absolute_minute


def fit_and_score(p, y, groups, fit, score, local_slope):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    logit = np.log(p / (1 - p))
    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    seen = encoder.fit_transform(groups[fit, None])
    target = encoder.transform(groups[score, None])
    if local_slope:
        seen = np.column_stack((seen, seen * logit[fit, None]))
        target = np.column_stack((target, target * logit[score, None]))
    x = np.column_stack((logit[fit], seen))
    z = np.column_stack((logit[score], target))
    model = LogisticRegression(C=.05, max_iter=300).fit(x, y[fit])
    coef = model.coef_[0]
    slopes = coef[0] + (coef[1 + len(encoder.categories_[0]):] if local_slope else 0)
    assert np.all(slopes > 0)
    return model.predict_proba(z)[:, 1]


def pair_auc(y, p, states):
    cells = loss_matrix(y, p, states)

    def at(pos, neg):
        return float(cells.loc[cells.positive.eq(pos) & cells.negative.eq(neg), "auc"].iloc[0])

    return {"auc": roc_auc_score(y, p), "cold_click_warm_no": at(NO_SIGNAL, "known_no_item_repeat"),
            "warm_click_cold_no": at("known_no_item_repeat", NO_SIGNAL)}


def main():
    _, ctx, labels, masks, groups = split("36")
    p = current_prediction("36", ctx, masks)
    y = labels.to_numpy()
    hours = absolute_minute(ctx).to_numpy() / 60
    fit, score = (mask.to_numpy() for mask in temporal_masks(ctx, 42 * 60))
    assert hours[fit].max() < hours[score].min()
    record = {"fit_rows": int(fit.sum()), "score_rows": int(score.sum()),
              "control": pair_auc(y[score], p[score], groups["state"][score])}
    for name in ("state", "category_state"):
        for use_slope in (False, True):
            calibrated = fit_and_score(p, y, groups[name], fit, score, use_slope)
            record[f"{name}_{'slope' if use_slope else 'shift'}"] = pair_auc(
                y[score], calibrated, groups["state"][score],
            )
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "calibration-train.json").write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
