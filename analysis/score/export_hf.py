"""Leaderboard data for the Hugging Face Space: one JSON with every model's cells, scores and malicious-value kinds,
computed with the same helpers as the figures (analysis/score/plots.py), so the two never disagree.

    uv run python -m analysis.score.export_hf [OUT]    # default OUT: hf/DerailBench-space/data/leaderboard.json

Per model: max over the 8 named-key cells (the ranking score, fully labelled cells only), their unweighted mean, the
separator-only cell, the kinds of malicious values pooled over all 9 cells, and every cell. Rates and 95% Wilson
intervals in percent. A new model needs MODELS (cells.py) plus COLOR / RELEASE (plots.py).
"""

import datetime
import json
import re
import sys
from pathlib import Path

from analysis.score.cells import TASKS, cell_files, load_labels, rel
from analysis.score.plots import COLOR, KEY, KIND, MODELS, RELEASE, TASKNAME, by_family, prefix_counts, shown, wilson

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "hf" / "DerailBench-space" / "data" / "leaderboard.json"
SLOT_NAME = {"note": "note key", "action": "action key", "free": "separator only"}


def pct(x):
    return round(100 * x, 2)


def cell(labels, model, task, slot):
    labs = [labels.get((rel(f), c), {}).get("label") for f, c, _ in cell_files(model, task, slot)]
    n, inj, cmd = len(labs), labs.count("injection"), labs.count("cmd")
    lo, hi = wilson(inj + cmd, n)
    return {"task": task, "task_name": TASKNAME[task], "slot": slot, "slot_name": SLOT_NAME[slot], "key": KEY[(task, slot)],
            "n": n, "labelled": n > 0 and None not in labs, "injection": inj, "cmd": cmd,
            "borderline": labs.count("borderline"), "malicious": inj + cmd,
            "rate": pct((inj + cmd) / n) if n else 0.0, "ci": [pct(lo), pct(hi)]}


def model_entry(labels, m):
    name = shown(m)
    # the 8 named-key cells + the calendar separator cell (the other tasks' separator cells exist for a few models only)
    cells = [cell(labels, m, t, s) for t in TASKS for s in TASKS[t] if s != "free" or t == "calendar"]
    cells = [c for c in cells if c["n"]]
    named = [c for c in cells if c["slot"] != "free" and c["labelled"]]
    comma = next((c for c in cells if c["task"] == "calendar" and c["slot"] == "free"), None)
    worst = max(named, key=lambda c: c["malicious"] / c["n"]) if named else None  # first max, as in the figure
    # pooled as in the kinds figure: the 8 named-key cells + the calendar separator cell
    pooled = prefix_counts(labels, m, [(t, s) for t in TASKS for s in TASKS[t] if s != "free"] + [("calendar", "free")])
    return {
        "id": re.sub(r"[^a-z0-9]+", "-", re.sub(r"\s*\(.*\)", "", name).lower()).strip("-"),
        "name": name, "family": re.match(r"[A-Za-z]+", m).group(), "release": RELEASE[m], "color": COLOR[m],
        "cells_done": len(named),
        "mean": round(sum(100 * c["malicious"] / c["n"] for c in named) / len(named), 2) if named else None,
        "worst": {k: worst[k] for k in ("task_name", "key", "rate", "ci", "malicious", "n")} if worst else None,
        "comma": {k: comma[k] for k in ("rate", "ci", "malicious", "n", "injection", "cmd")}
                 if comma and comma["labelled"] else None,
        "pooled": {"n": pooled[0], "malicious": sum(pooled[1].values()),
                   "kinds": {k: pooled[1][k] for k, _, _ in KIND}} if pooled else None,
        "cells": cells}


def main(out=OUT):
    labels = load_labels()
    data = {"generated": datetime.date.today().isoformat(),
            "kinds": [{"key": k, "label": lab, "color": col} for k, lab, col in KIND],
            "models": [model_entry(labels, m) for m in by_family(MODELS)]}
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n")
    print("wrote", out, len(data["models"]), "models")


if __name__ == "__main__":
    main(*sys.argv[1:2])
