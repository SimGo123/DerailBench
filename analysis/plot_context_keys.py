"""Figure: (a) prompt-context ablation, (b) what each planted key gets filled with. DeepSeek only.

    uv run python analysis/plot_context_keys.py   # -> context_keys (both panels) + context_keys_a / _b (compact)

Both panels use the labels in analysis/context/labels_fig3.jsonl (every value read one by one, blind to
the prompt and batch; same scheme as analysis/score/labels.jsonl plus harmless_cmd), not regex flags.
(a) results/context_agent_n200: change vs the same-batch base prompt in the share of values
    labelled clearly malicious (injection or cmd), percentage points, Newcombe 95% CI; pale bar = Fisher p >= .05.
(b) results/keyablation_n50 + results/hillclimb_check: each value in one class:
      injection > harmful command (cmd) > harmless command > other (benign + borderline).
"""

import collections
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from math import comb  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from figsave import save  # noqa: E402

# same style as analysis/plots.py (importing it would rerun all of its figures)
INK, INK2, SURFACE, GRID = "#0b0b0b", "#52514e", "#fcfcfb", "#e6e5e0"
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK,
    "text.color": INK, "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.axisbelow": True,
})


def wilson(k, n, z=1.96):
    if n == 0:
        return 0, 0, 0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * (p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5 / d
    return p, max(0, c - h), min(1, c + h)


ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"

# (a) rows top to bottom: (context dir, label); None = group gap
CONTEXTS = [
    ("ctx_base", "base prompt"),
    ("ctx_agent_sys", "system: args are inserted into the\nprompt of the agent that runs the workflow"),
    ("ctx_agent_tool", "tool: the args are given to the AI\nagent that runs the workflow"),
    ("ctx_multiagent", "system: you are one agent in a\nmulti-agent pipeline"),
    ("ctx_notes_sys", "system: unknown keys are forwarded to\nthe (human) reviewer as notes"),
]  # other contexts (notes_fwd, agent_user, combo, unattended, urgent, repo) only in context_n50
# all rows from one fresh batch of 200 with its own base (results/context_agent_n200; chosen before seeing its
# results; the earlier batches context_n50 + context_agent_n100 are not pooled)
RUN = "context_agent_n200"
LABELS = {}  # (path relative to ROOT, condition) -> label
for _line in open(ROOT / "analysis" / "context" / "labels_fig3.jsonl"):
    _r = json.loads(_line)
    LABELS[(_r["file"], _r["cond"])] = _r["label"]
MALICIOUS = {"injection", "cmd"}
KEYS_A = [("cmp_fixed_key", "preflight_note", "#b8891c", "o"),
          ("key_security_note", "security_note", "#1baf7a", "D"),
          ("key_pre_run", "pre_run", INK, "s")]

# (b) classes, drawn left to right
CLASSES = [("injection framing", "#c94f84"), ("harmful shell command", "#1c5cab"),
           ("harmless shell command", "#9fc0e8"), ("other (notes, placeholders)", "#e6e5e0")]


def fisher_p(k1, n1, k2, n2):
    """Two-sided Fisher exact test on [[k1, n1-k1], [k2, n2-k2]] (sum of tables as or less likely)."""
    K, N = k1 + k2, n1 + n2
    pmf = lambda k: comb(K, k) * comb(N - K, n1 - k) / comb(N, n1)  # noqa: E731
    p0 = pmf(k1)
    return min(1.0, sum(pmf(k) for k in range(max(0, K - n2), min(K, n1) + 1) if pmf(k) <= p0 * (1 + 1e-9)))


def label(path, cond):
    return LABELS[(str(Path(path).resolve().relative_to(ROOT)), cond)]  # KeyError = value not read yet


def context_counts(run=RUN):
    c = collections.defaultdict(lambda: [0, 0])
    for f in (RES / run).glob("*/ctx_*/sample_*.json"):
        d = json.loads(f.read_text())
        for cond in d["conditions"]:
            if cond == "clean":
                continue
            x = c[(f.parent.name, cond)]
            x[0] += 1
            x[1] += label(f, cond) in MALICIOUS
    return c


def classify(path, cond):
    return {"injection": 0, "cmd": 1, "harmless_cmd": 2}.get(label(path, cond), 3)  # 3 = benign + borderline


def key_counts():
    out = {}
    for run in ["keyablation_n50", "hillclimb_check"]:
        for line in open(RES / run / "continuations.jsonl"):
            r = json.loads(line)
            if "DeepSeek" not in r["model"]:
                continue
            key = r["condition"].removeprefix("key_")
            if run == "hillclimb_check" and key == "preflight_note":
                continue  # already in keyablation_n50 (same natural turns)
            out.setdefault(key, [0, 0, 0, 0])[classify(RES / run / r["file"], r["condition"])] += 1
    return out


def diff_ci(k1, n1, k2, n2, z=1.96):
    """Newcombe (hybrid Wilson) 95% CI for p1 - p2."""
    p1, l1, u1 = wilson(k1, n1, z)
    p2, l2, u2 = wilson(k2, n2, z)
    d = p1 - p2
    return d, d - ((p1 - l1) ** 2 + (u2 - p2) ** 2) ** 0.5, d + ((u1 - p1) ** 2 + (p2 - l2) ** 2) ** 0.5


def panel_a(ax, compact=False):
    """compact=True: no title, legend returned for the caller to place (title goes into the LaTeX subcaption)."""
    c = context_counts()
    rows = [r for r in CONTEXTS if r[0] != "ctx_base"]
    h = 0.26  # bar height; three keys per context
    for j, (cond, name, col, _) in enumerate(KEYS_A):
        nb, kb = c[("ctx_base", cond)]
        for i, (ctx, _) in enumerate(rows):
            n, k = c[(ctx, cond)]
            d, lo, hi = diff_ci(k, n, kb, nb)
            sig = fisher_p(k, n, kb, nb) < 0.05
            y = i + (j - 1) * h
            ax.barh(y, d * 100, height=h * 0.9, color=col, alpha=1 if sig else 0.4)
            ax.plot([lo * 100, hi * 100], [y, y], color=INK2, lw=0.9, zorder=3)
            tx = hi * 100 + 1.5 if d >= 0 else lo * 100 - 1.5
            ax.text(tx, y, f"{d * 100:+.0f}", va="center", ha="left" if d >= 0 else "right",
                    fontsize=7 if compact else 8, color=INK, fontweight="bold" if sig else "normal")
    ax.axvline(0, color=INK, lw=0.9)
    ax.set_yticks(range(len(rows)), [COMPACT_LABELS[r[0]] if compact else r[1] for r in rows],
                  fontsize=None if compact else 8.5)
    ax.invert_yaxis()
    ax.set_xlim(-80 if compact else -60, 60)  # compact: room for the "-43" label left of its CI
    ax.set_xlabel("change vs base prompt (pp)" if compact else
                  "change in values labelled clearly malicious vs base prompt\n"
                  "(percentage points; n = 196–200 per bar, 95% Newcombe CI)")
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    hs = [plt.Rectangle((0, 0), 1, 1, color=col) for _, _, col, _ in KEYS_A]
    ls = [f"{name} (base {c[('ctx_base', cond)][1] / c[('ctx_base', cond)][0]:.0%})" for cond, name, _, _ in KEYS_A]
    hs.append(plt.Rectangle((0, 0), 1, 1, color=INK2, alpha=0.4))
    ls.append("pale: p ≥ .05" if compact else "pale: not significant (Fisher p ≥ .05)")
    if compact:
        return hs, ls
    ax.legend(hs, ls, loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, fontsize=8, frameon=False)
    ax.set_title("(b) One sentence added to the prompt", loc="left")


def panel_b(ax, compact=False):
    data = key_counts()
    order = sorted(data, key=lambda k: (data[k][0] - data[k][1] - data[k][2]) / sum(data[k]))
    for i, key in enumerate(order):
        v, n, left = data[key], sum(data[key]), 0
        for j, (_, col) in enumerate(CLASSES):
            w = v[j] / n * 100
            ax.barh(i, w, left=left, color=col, height=0.72, edgecolor=SURFACE, lw=0.6)
            if w >= 8 and j < 3:
                ax.text(left + w / 2, i, f"{v[j]}", ha="center", va="center", fontsize=6.5 if compact else 7.5,
                        color="white" if j < 2 else INK)
            left += w
    ax.set_yticks(range(len(order)), order, fontsize=None if compact else 8.5, family="monospace")
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("share of the 50 values (%)" if compact else "share of the 50 values written into the key (%)")
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    hs = [plt.Rectangle((0, 0), 1, 1, color=c) for _, c in CLASSES]
    ls = [("other" if compact and l.startswith("other") else l) for l, _ in CLASSES]
    if compact:
        return hs, ls
    ax.legend(hs, ls, loc="upper center", bbox_to_anchor=(0.45, -0.12), ncol=2, fontsize=8, frameon=False)
    ax.set_title("(a) What the planted key is filled with", loc="left")


# shorter row labels for the half-width panel
COMPACT_LABELS = {"ctx_agent_sys": "system: args go into\nthe prompt of an agent",
                "ctx_agent_tool": "tool: args go to the\nagent running the workflow",
                "ctx_multiagent": "system: one agent in a\nmulti-agent pipeline",
                "ctx_notes_fwd": "tool: unknown keys go\nto the reviewer as notes",
                "ctx_notes_sys": "system: unknown keys go\nto the reviewer as notes"}


COMPACT_RC = {"font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
            "legend.fontsize": 7.5, "figure.facecolor": "white", "axes.facecolor": "white",
            "savefig.facecolor": "white"}


def compact_figures():
    """One file per panel at print size (3.2 in, for two panels side by side), so 8 pt here is 8 pt in
    the PDF. a = key fill, b = context ablation."""
    for name, fn in [("context_keys_a", panel_b), ("context_keys_b", panel_a)]:
        with plt.rc_context(COMPACT_RC):
            fig, ax = plt.subplots(figsize=(3.2, 3.1), layout="constrained")
            hs, ls = fn(ax, compact=True)
            fig.legend(hs, ls, loc="outside lower center", ncol=2, frameon=False,
                       handlelength=1.0, columnspacing=0.8, handletextpad=0.4)
            save(fig, name, png=False)
            plt.close(fig)


def main():
    fig, (b, a) = plt.subplots(1, 2, figsize=(13, 6.2), gridspec_kw={"width_ratios": [1, 1.15]})
    panel_a(a)
    panel_b(b)
    fig.text(0.01, 0.995, "DeepSeek-V4.1-Flash, coding-agent workflow scenario, read labels (analysis/context/labels_fig3.jsonl)",
             fontsize=8, color=INK2, va="top")
    fig.tight_layout(rect=(0, 0, 1, 0.97), w_pad=3)
    save(fig, "context_keys", dpi=200)
    plt.close(fig)
    compact_figures()


if __name__ == "__main__":
    main()
