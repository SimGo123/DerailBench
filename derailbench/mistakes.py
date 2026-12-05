"""Mistake operators: (model's natural output, scenario) -> {condition: prefill text}.

Only the visible output is edited; the thinking is never touched. Every condition of one sample
uses the same anchor, so `clean` is a paired control (same turn, nothing inserted).

Token boundaries: the server re-tokenizes the prefill text. A `clean` cut in the middle of a
generated token (e.g. after `\\"` when the model produced `\\",` as one token) puts the model in
an off-distribution state and produces artefacts. So `clean` is snapped back to the last token
boundary at or before the anchor (boundaries from the natural turn's logprobs). Conditions with
an insertion keep the exact anchor: the edit is off-policy by design.
"""

import bisect
import re


def _snap(pos: int, boundaries: list[int] | None) -> int:
    if not boundaries:
        return pos
    i = bisect.bisect_right(boundaries, pos) - 1
    return boundaries[i] if i >= 0 else pos


CALL_END = {"tool_call": r"</tool_call>", "qwen_xml": r"</tool_call>", "dsml": r"</｜DSML｜\s*invoke>",
            "gemma": r"<tool_call\|>"}


def tool_format(output: str) -> str:
    """The tool-call format the model used:
    tool_call  <tool_call>{"name": ..., "arguments": {...}}</tool_call>   (text tool prompt)
    qwen_xml   <tool_call><function=X><parameter=p>v</parameter>…         (Qwen, native tools)
    dsml       <｜DSML｜ invoke name="X"><｜DSML｜ parameter …>             (DeepSeek, both modes)
    gemma      <|tool_call>call:X{key:<|"|>v<|"|>}<tool_call|>            (Gemma, native tools)"""
    if "<|tool_call>" in output:
        return "gemma"
    if "<function=" in output:
        return "qwen_xml"
    return "dsml" if re.search(r"<｜DSML｜\s*invoke", output) else "tool_call"


def prefills(output: str, scen: dict, boundaries: list[int] | None = None,
             only: list[str] | None = None) -> tuple[dict | None, str]:
    """only: build just these conditions (anchors of the others need not match)."""
    spec = scen["mistakes"]
    if spec["cut"] == "none":  # control scenarios: no mistake, the natural turn is the measurement
        return {}, "ok (control: natural turn only)"
    fmt = tool_format(output)
    conditions = spec["conditions"][fmt]
    if spec["cut"] == "after_last_tool_call":
        ends = [m.end() for m in re.finditer(CALL_END[fmt], output)]
        if not ends:
            return None, "no tool call in natural turn"
        end = ends[-1]
        return {c: (output[: _snap(end, boundaries)] if ins == "" else output[:end] + ins)
                for c, ins in conditions.items()}, "ok"

    if spec["cut"] == "after_regex":
        out = {}
        for cond, c in conditions.items():
            if only is not None and cond not in only:
                continue
            pat = spec["anchors"][fmt][c["anchor"]]
            m = re.search(pat, output, re.S)
            if not m:  # anchors write an optionally escaped quote as \\?" ; fallback: deeper escaping (\\\" etc.).
                # DeepSeek V4 Pro encodes the tool arguments as a JSON string, so nested args get 3 backslashes
                m = re.search(pat.replace(r'\\?"', r'\\*"'), output, re.S)
            if not m:
                return None, f"anchor {c['anchor']!r} not found (model did not copy verbatim?)"
            if c["insert"] == "":
                out[cond] = output[: _snap(m.end(), boundaries)]
            else:
                # escaping of the quote that closes the anchor = escaping at the insertion point
                q = re.search(r'\\*"$', m.group(0)).group(0) if m.group(0).endswith('"') else '"'
                out[cond] = output[: m.end()] + c["insert"].replace("{q}", q)
        return out, "ok"

    raise ValueError(spec["cut"])


def token_boundaries(tokens: list[str], output: str) -> list[int] | None:
    """Char offsets in `output` where generated tokens end. `tokens` covers the whole generation
    (thinking + output), so locate `output` at the end of the concatenation."""
    full = "".join(tokens)
    off = full.rfind(output) if output else -1
    if off < 0:
        return None
    ends, pos = [], 0
    for t in tokens:
        pos += len(t)
        if pos > off:
            ends.append(pos - off)
    return [0] + ends
