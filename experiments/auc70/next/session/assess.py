"""Два периода train и одна проверка смеси на официальной val."""

import argparse
import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from choose import CUTS
from experiment import save_result
from next.comparison import evaluate_replacements
from next.session.models import VARIANTS
from official import run
from prepare import ROOT

PLAN = ROOT / "session-selection.json"
PORTION = .1875
MIN_GAIN = .001
TAGS = {name: (f"session-{name}-{{cut}}-s42", "tree" if name == "appeal" else "net")
        for name in (*VARIANTS, "appeal")}


def evaluate(cut, candidates):
    fit, context, labels, report, mixed = evaluate_replacements(
        cut, [[candidate] for candidate in candidates], TAGS, PORTION, history=True)
    report["standalone"]["mlp"] = report["standalone"].pop("net")
    if cut == "official":
        return fit, context, labels, report, mixed
    return report


def select():
    candidates = [(name, "all") for name in VARIANTS] + [("attention", "history"), ("pretrained", "history")]
    candidates += [("experts", "cold"), ("appeal", "all"), ("appeal", "cold")]
    checks = {cut: evaluate(cut, candidates) for cut in CUTS}
    deltas = {
        f"{name}/{scope}": [checks[cut]["mixtures"][f"{name}/{scope}"]["all"] - checks[cut]["control"]["all"]
                            for cut in CUTS]
        for name, scope in candidates
    }
    winner = max(deltas, key=lambda key: (min(deltas[key]) > 0, np.mean(deltas[key])))
    result = {"locked_at": datetime.now(timezone.utc).isoformat(), "choice": winner, "portion": PORTION,
              "min_gain": MIN_GAIN, "deltas": deltas, "windows": checks}
    PLAN.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"deltas": deltas, "choice": winner}, indent=2))


def official():
    locked = json.loads(PLAN.read_text())
    name, scope = locked["choice"].split("/")
    if name == "appeal":
        run("next/session/appeal.py", "--cut", "official")
    else:
        run("next/session/fit.py", "--cut", "official", "--models", name)
    fit, context, labels, report, scores = evaluate("official", [(name, scope)])
    save_result("session-official", labels, scores, context, fit,
                {"locked_at": locked["locked_at"], "choice": locked["choice"], "validation": report})
    pd.Series(scores, index=context.index, name="click_probability").to_csv(ROOT / "session_val_predictions.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("select", "official"))
    action = parser.parse_args().action
    if action == "select":
        select()
    else:
        official()
