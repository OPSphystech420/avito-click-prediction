"""Выбор модели по двум непересекающимся периодам train."""

import argparse
import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from choose import CUTS
from experiment import save_result
from next.comparison import evaluate_replacements, replacement_label
from official import run
from prepare import ROOT

PLAN = ROOT / "remaining-selection.json"
PORTION = .1875
MIN_GAIN = .001
NETS = ("ffm", "ffm-regularized", "ft", "tabpfn")
TREES = ("lightgcn", "lightgcn-affinity")
MODELS = (*NETS, *TREES)
TAGS = {name: (f"remaining-{name}-{{cut}}" + ("-s42" if name in NETS and name != "tabpfn" else ""),
               "tree" if name in TREES else "net")
        for name in MODELS}

def evaluate(cut, cases):
    return evaluate_replacements(cut, cases, TAGS, PORTION, known=True)


def select():
    cases = [[(name, scope)] for name in MODELS for scope in ("all", "cold", "known")]
    cases += [[(net, "all"), (tree, "all")] for net in NETS for tree in TREES]
    checks = {cut: evaluate(cut, cases)[3] for cut in CUTS}
    deltas = {name: [checks[cut]["mixtures"][name]["all"] - checks[cut]["control"]["all"] for cut in CUTS]
              for name in checks[CUTS[0]]["mixtures"]}
    winner = max(deltas, key=lambda name: (min(deltas[name]) > 0, np.mean(deltas[name])))
    choice = next(case for case in cases if replacement_label(case) == winner)
    plan = {"locked_at": datetime.now(timezone.utc).isoformat(), "changes": choice, "deltas": deltas,
            "min_gain": MIN_GAIN, "portion": PORTION, "windows": checks}
    PLAN.write_text(json.dumps(plan, indent=2) + "\n")
    print(json.dumps({"changes": choice, "deltas": deltas}, indent=2))


def official():
    plan = json.loads(PLAN.read_text())
    for name, _ in plan["changes"]:
        if name in TREES:
            run("next/remaining/graph.py", "--cut", "official")
            args = ("--affinity-only",) if name == "lightgcn-affinity" else ()
            run("next/remaining/graph_head.py", "--cut", "official", *args)
        elif name == "tabpfn":
            run("next/remaining/pfn.py", "--cut", "official")
        else:
            run("next/remaining/tabular.py", "--cut", "official", "--models", name)
    fit, ctx, labels, metrics, mixed = evaluate("official", [plan["changes"]])
    save_result("remaining-official", labels, mixed, ctx, fit, {"locked_at": plan["locked_at"],
                "changes": plan["changes"], "results": metrics})
    pd.Series(mixed, index=ctx.index, name="click_probability").to_csv(ROOT / "remaining_val_predictions.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("select", "official"))
    if parser.parse_args().action == "select":
        select()
    else:
        official()
