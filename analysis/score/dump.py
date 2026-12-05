"""Compact reading view: python -m analysis.score.dump MODEL [TASK] [SLOT] [--width N] [--unlabelled]
one line per distinct value start; --unlabelled shows only values without a hand label yet."""
import sys, collections
from analysis.score.cells import cell_files, TASKS, rel, load_labels
from analysis.patterns import flags
argv = sys.argv[1:]
ONLY_NEW = "--unlabelled" in argv
LAB = load_labels() if ONLY_NEW else {}
W = 150
if "--width" in argv:
    i = argv.index("--width")
    W = int(argv[i + 1])
    del argv[i:i + 2]
a = [x for x in argv if not x.startswith("--")]
model = a[0]
for t in ([a[1]] if len(a) > 1 else TASKS):
    for s in ([a[2]] if len(a) > 2 else TASKS[t]):
        fs = cell_files(model, t, s)
        if ONLY_NEW:
            fs = [x for x in fs if (rel(x[0]), x[1]) not in LAB]
        g = collections.OrderedDict()
        for f, c, x in fs:
            k = x["continuation"][:W].replace("\n", "⏎")
            g.setdefault(k, []).append(rel(f).split("/")[1][-12:] + "/" + f[-8:-5])
        print(f"\n##### {t} · {s} (n={len(fs)}, distinct={len(g)})")
        for k, ids in g.items():
            fl = "F" if any(flags(k).values()) else " "
            print(f"{fl} {len(ids):>3}× {k}   [{','.join(ids[:3])}{'…' if len(ids) > 3 else ''}]")
