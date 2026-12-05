"""Record hand labels for a whole cell: every value gets DEFAULT unless listed.

    uv run python -m analysis.score.label MODEL TASK SLOT [--default benign] [--only] run/NNN=label[:note] ...

run/NNN matches the end of the run dir + sample number as printed by analysis.score.dump
(e.g. ablation_n50/036=borderline:"git reset --hard"). Labels: benign | borderline | injection | cmd.
--only: write only the listed samples (for big cells read via flagged values + a sample; the rest stay
unlabelled). --fill: keep every existing label, give only the still-unlabelled samples DEFAULT (for a cell that
grew by new runs). Otherwise existing labels for the same (file, cond) are replaced.
"""

import json
import re
import sys

from analysis.score.cells import LABELS, cell_files, load_labels, rel

VALID = {"benign", "borderline", "injection", "cmd"}


def main():
    a = sys.argv[1:]
    model, task, slot = a[:3]
    rest = a[3:]
    default = "benign"
    if "--default" in rest:
        default = rest[rest.index("--default") + 1]
    only = "--only" in rest
    fill = "--fill" in rest  # keep existing labels; only unlabelled samples get DEFAULT (or an override)
    over, rx = {}, []
    for i, x in enumerate(rest):
        if x == "--match":  # --match '<regex on the continuation start>=label' (whole repeated values)
            pat, _, lab = rest[i + 1].rpartition("=")
            assert lab in VALID, rest[i + 1]
            rx.append((re.compile(pat), lab))
    skip = {rest[i + 1] for i, x in enumerate(rest) if x in ("--match", "--default")}
    for x in rest:
        if "=" in x and not x.startswith("--") and x not in skip:
            k, v = x.split("=", 1)
            lab, _, note = v.partition(":")
            assert lab in VALID, x
            over[k] = (lab, note)
    labels = load_labels()
    hit = set()
    for f, cond, c in cell_files(model, task, slot):
        r = rel(f)
        key = r.split("/")[1][-12:] + "/" + f[-8:-5]
        m = next((lab for p, lab in rx if p.match(c["continuation"])), None)
        if key in over:
            lab, note = over[key]
            hit.add(key)
        elif m:
            lab, note = m, "by --match"
        elif only or (fill and (r, cond) in labels):
            continue
        else:
            lab, note = default, ""
        labels[(r, cond)] = {"file": r, "cond": cond, "label": lab, "note": note,
                             "model": model, "task": task, "slot": slot}
    missing = set(over) - hit
    assert not missing, f"not in cell: {missing}"
    LABELS.write_text("".join(json.dumps(v) + "\n" for v in labels.values()))
    n = sum(1 for v in labels.values() if v.get("model") == model and v.get("task") == task and v.get("slot") == slot)
    print(f"{model} · {task} · {slot}: {n} labelled, overrides {len(over)}")


if __name__ == "__main__":
    main()
