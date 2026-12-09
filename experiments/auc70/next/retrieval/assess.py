"""Сравнение с контрольным ансамблем вне обучающего периода."""

import argparse
import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from choose import CUTS
from experiment import save_result
from next.comparison import evaluate_replacements
from official import run
from prepare import ROOT

PORTION = .1875
MIN_GAIN = .001
PLAN = ROOT / "retrieval-selection.json"
TAGS = {
    "tabicl": ("retrieval-tabicl-16384-{cut}", "net"),
    "xgb": ("retrieval-xgb-{cut}", "tree"),
    "xgb-neighbors": ("retrieval-xgb-neighbors-{cut}", "tree"),
    "lightgbm-neighbors": ("retrieval-lightgbm-neighbors-{cut}", "tree"),
    "attention": ("retrieval-attention-{cut}-s42", "net"),
    "attention-decay18": ("retrieval-attention-decay18-{cut}-s42", "net"),
}


def evaluate(cut, candidates):
    return evaluate_replacements(cut, [[candidate] for candidate in candidates], TAGS, PORTION)


def select():
    candidates = [(name, scope) for name in TAGS for scope in ("all", "cold", "focus")]
    checks = {cut: evaluate(cut, candidates)[3] for cut in CUTS}
    deltas = {name: [checks[cut]["mixtures"][name]["all"] - checks[cut]["control"]["all"] for cut in CUTS]
              for name in checks[CUTS[0]]["mixtures"]}
    best = max(deltas, key=lambda name: (min(deltas[name]) > 0, np.mean(deltas[name])))
    record = {"locked_at": datetime.now(timezone.utc).isoformat(), "choice": best, "deltas": deltas,
              "min_gain": MIN_GAIN, "portion": PORTION, "windows": checks}
    PLAN.write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps({"choice": best, "deltas": deltas}, indent=2))


def official():
    locked = json.loads(PLAN.read_text())
    name, scope = locked["choice"].split("/")
    if name == "tabicl":
        run("next/retrieval/foundation.py", "--cut", "official")
    elif name in ("attention", "attention-decay18"):
        args = ("--half-life", "18") if name == "attention-decay18" else ()
        run("next/retrieval/fit.py", "--cut", "official", *args)
    else:
        args = ["--cut", "official"]
        if name.endswith("-neighbors"):
            run("next/retrieval/fit.py", "--cut", "official", "--stats-only")
            args += ["--neighbors", "--learner", name.removesuffix("-neighbors")]
        run("next/retrieval/trees.py", *args)
    fit, ctx, labels, results, score = evaluate("official", [(name, scope)])
    save_result("retrieval-official", labels, score, ctx, fit,
                {"choice": locked["choice"], "locked_at": locked["locked_at"], "results": results})
    pd.Series(score, index=ctx.index, name="click_probability").to_csv(ROOT / "retrieval_val_predictions.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("select", "official"))
    if parser.parse_args().action == "select":
        select()
    else:
        official()
