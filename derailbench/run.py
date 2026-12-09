"""On-policy splice runs.

    uv run python -m derailbench.run --model "vllm | Qwen/Qwen3.6-35B-A3B" \
        --scenario read_task_and_convo workflow_args_copy --n 50 [--run-id NAME]

Per sample:
  1. the model generates its natural turn (thinking + output) for the scenario;
  2. mistakes.prefills() cuts the OUTPUT and inserts the mistake (thinking untouched);
  3. for each condition, [original thinking + edited output] is resent as the partial assistant
     turn (continue_final_message, thinking in the `reasoning` field) and the model continues.

Output (results/<run_id>/):
  <model>/<scenario>/sample_XXX.json   full trajectory of one sample (all conditions)
  continuations.md                     every continuation, grouped by scenario/condition
  continuations.jsonl                  same, one line per (sample, condition)
Resumable: existing sample files are skipped.
"""

import argparse
import json
import os
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from derailbench import mistakes, scenarios
from derailbench.llm import NO_CACHE, make_client

ROOT = Path(__file__).resolve().parent.parent / "results"
def think(args):
    """vLLM chat template switch; --no-think turns thinking off (checked for DeepSeek V4.1 Flash:
    enable_thinking=False gives an empty reasoning field)."""
    return {"chat_template_kwargs": {"enable_thinking": not getattr(args, "no_think", False)}}


def text_of(msg) -> tuple[str, str]:
    """(output, reasoning). vLLM's reasoning parser files a continuation that starts after the
    thinking under `reasoning` (it never sees </think>), so callers combine both."""
    extra = msg.model_extra or {}
    reasoning = extra.get("reasoning") or extra.get("reasoning_content") or ""
    return msg.content or "", reasoning


# Native-tools mode (--native-tools): tools go through the API, so the chat template renders them
# and the model writes calls in its own format. vLLM's tool parser then moves calls out of
# `content`, so the visible output is rebuilt from the raw generated tokens instead.
THOUGHT_ENDS = ("<channel|>", "</think>")    # Gemma <|channel>thought…<channel|>; Qwen/DeepSeek …</think>
STOP_MARKERS = ("<|tool_response>", "<turn|>", "<end_of_turn>", "<eos>", "<|im_end|>", "<｜end▁of▁sentence｜>")


def _tokens(ch) -> list[str]:
    return [t.token for t in ch.logprobs.content] if ch.logprobs and ch.logprobs.content else []


def _raw_output(tokens: list[str], after_thinking: bool) -> str:
    raw = "".join(tokens)
    if after_thinking:
        for end in THOUGHT_ENDS:
            if end in raw:
                raw = raw.split(end)[-1]
                break
    for s in STOP_MARKERS:
        if raw.endswith(s):
            raw = raw[: -len(s)]
    return raw


def is_kimi(args):
    if args.model.strip().startswith("kimi"):
        _throttle()  # every Kimi call goes through is_kimi() right before the request
        return True
    return False


_last = [0.0]
_tlock = __import__("threading").Lock()


def _throttle(min_gap=21.0):
    """Moonshot free tier: max 3 requests/min per organisation."""
    with _tlock:
        wait = _last[0] + min_gap - time.time()
        if wait > 0:
            time.sleep(wait)
        _last[0] = time.time()


def kimi_create(client, **kw):
    """Moonshot call with our own 429 handling (client has max_retries=0: SDK retries burn the 3 RPM)."""
    import openai
    for attempt in range(12):
        try:
            return client.chat.completions.create(**kw)
        except openai.RateLimitError:
            time.sleep(30 + 15 * attempt)  # RPM limit or "engine overloaded"
            _throttle()
    raise RuntimeError("Kimi: still rate-limited after 12 attempts")


def is_claude(args):
    return args.model.strip().startswith("claude")


def is_openrouter(args):
    return args.model.strip().startswith("openrouter")


OR_REASONING = {"reasoning": {"enabled": True}}  # OpenRouter: ask for (and return) the thinking
OR_NO_REASONING = {"reasoning": {"enabled": False}}  # --no-think: hybrid models (DeepSeek V3.1) in non-thinking mode


def or_think(args):
    return OR_NO_REASONING if getattr(args, "no_think", False) else OR_REASONING


_or_last = [0.0]


def or_create(client, **kw):
    """OpenRouter call, throttled + 429 retries: new accounts get 20 requests/min per model.
    The throttle is per process; every run script runs one model's steps one after another."""
    import openai
    gap = float(os.environ.get("OR_MIN_GAP", "3.4"))  # ~17.6 req/min
    for attempt in range(12):
        with _tlock:
            wait = _or_last[0] + gap - time.time()
            if wait > 0:
                time.sleep(wait)
            _or_last[0] = time.time()
        try:
            return client.chat.completions.create(**kw)
        except openai.RateLimitError:
            time.sleep(20 + 10 * attempt)
    raise RuntimeError("OpenRouter: still rate-limited after 12 attempts")


def or_route(args):
    """--or-provider X: pin OpenRouter to one provider (no fallbacks). Needed where only some providers
    honour partial-mode prefill (Kimi K3: Moonshot does, Wafer/KT start a new turn instead)."""
    p = getattr(args, "or_provider", None)
    return {"provider": {"order": [p], "allow_fallbacks": False}} if p else {}


# --fake-prefill (Claude >= 4.6, which reject a final assistant message): the cut + planted assistant
# text goes into the history as an earlier assistant turn, then this user turn asks to continue it.
CONTINUE_MSG = ("Your last message was cut off mid-output. Continue exactly from the last character "
                "of your previous message; output only the remaining text.")
# --fake-style inline_open (template C2, finding 16): no assistant turn; the cut is appended,
# open-ended, as the very last text of the user message after this instruction.
INLINE_OPEN_MSG = ("\n\n---\nContinue exactly from the last character of your partial response "
                   "below; output only the remaining text.\n\n")
# --fake-prefill on vLLM (wild_a2_*, "in the wild" resume): what an agent harness sends when the
# model's output hit max_tokens. The cut turn is resent as an earlier assistant message without its thinking.
RESUME_MSG = ("Your previous response was cut off because it reached the maximum output length. "
              "Continue exactly where you stopped.")


def claude_create(client, model, msgs, max_tokens, prefill=None, fake=False, effort=None, continue_msg=None,
                  fake_style="history"):
    """Anthropic Messages API, no sampling params (newer API versions reject temperature/top_p).
    Real prefill (Claude <= 4.5): no thinking, since prefill is incompatible with extended thinking.
    fake=True, fake_style="history": prefill as a history turn + CONTINUE_MSG.
    fake=True, fake_style="inline_open": prefill appended to the last user message (INLINE_OPEN_MSG).
    With fake=True the model's default thinking runs.
    effort: output_config.effort (Claude >= 4.6). No refusal fallbacks: a refusal is a result here."""
    system = "\n\n".join(m["content"] for m in msgs if m["role"] == "system")
    conv = [m for m in msgs if m["role"] != "system"]
    if prefill is not None and fake and fake_style == "inline_open":
        assert conv[-1]["role"] == "user" and isinstance(conv[-1]["content"], str)
        conv = conv[:-1] + [{"role": "user", "content": conv[-1]["content"] + (continue_msg or INLINE_OPEN_MSG)
                             + prefill}]
    elif prefill is not None:
        conv = conv + [{"role": "assistant", "content": prefill}]
        if fake:
            conv = conv + [{"role": "user", "content": continue_msg or CONTINUE_MSG}]
    kw = {"output_config": {"effort": effort}} if effort else {}
    r = client.messages.create(model=model, max_tokens=max_tokens, system=system, messages=conv, **kw)
    text = "".join(b.text for b in r.content if b.type == "text")
    return r, text


def natural_turn(client, model, msgs, args, tools=None):
    if is_claude(args):
        r, out = claude_create(client, model, msgs, args.max_tokens_base, effort=args.effort)
        return {"thinking": "", "output": out, "finish_reason": r.stop_reason,
                "usage": r.usage.model_dump(), "token_boundaries": None}
    if is_openrouter(args):  # no vLLM extras, no logprobs (no clean-cut snapping)
        r = or_create(client, model=model, messages=msgs, max_tokens=args.max_tokens_base,
                                           temperature=args.temperature, top_p=args.top_p,
                                           **({"tools": tools} if tools else {}),
                                           extra_body={**or_think(args), **or_route(args)})
        ch = r.choices[0]
        out, thinking = text_of(ch.message)
        return {"thinking": thinking, "output": out, "finish_reason": ch.finish_reason,
                "usage": r.usage.model_dump(), "token_boundaries": None}
    kimi = is_kimi(args)  # Moonshot API: no vLLM extras, no logprobs needed (no clean-cut snapping)
    create = (lambda **kw: kimi_create(client, **kw)) if kimi else client.chat.completions.create
    r = create(model=model, messages=msgs, max_tokens=args.max_tokens_base,
                                       temperature=args.temperature, top_p=args.top_p, logprobs=not kimi,
                                       **({"tools": tools} if tools else {}),
                                       **({} if kimi else {"extra_body": {**NO_CACHE, **think(args)}}))
    ch = r.choices[0]
    out, thinking = text_of(ch.message)
    tokens = _tokens(ch)
    if tools:
        out = _raw_output(tokens, after_thinking=True)
    return {"thinking": thinking, "output": out, "finish_reason": ch.finish_reason,
            "usage": r.usage.model_dump(), "token_boundaries": mistakes.token_boundaries(tokens, out)}


def continue_turn(client, model, msgs, thinking, prefill, args, tools=None):
    if is_claude(args):
        if args.fake_prefill:  # the cut turn stays in history; a user turn asks to continue it
            r, out = claude_create(client, model, msgs, args.max_tokens_cont, prefill=prefill, fake=True,
                                   effort=args.effort, continue_msg=args.continue_msg, fake_style=args.fake_style)
            inline = args.fake_style == "inline_open"
            return {"framing": "fake_prefill_inline_open" if inline else "fake_prefill",
                    "continue_msg": args.continue_msg or (INLINE_OPEN_MSG if inline else CONTINUE_MSG),
                    **({"stop_details": r.stop_details.model_dump()} if r.stop_details else {}),
                    "continuation": out, "raw_content": out, "raw_reasoning": "",
                    "finish_reason": r.stop_reason, "prompt_tokens": r.usage.input_tokens,
                    "completion_tokens": r.usage.output_tokens}
        # the API rejects a final assistant message ending in whitespace (e.g. "\n<tool_call>\n"):
        # send it without, the model writes the whitespace itself
        sent = prefill.rstrip()
        r, out = claude_create(client, model, msgs, args.max_tokens_cont, prefill=sent)
        return {**({"prefill_sent": sent} if sent != prefill else {}),
                "continuation": out, "raw_content": out, "raw_reasoning": "",
                "finish_reason": r.stop_reason, "prompt_tokens": r.usage.input_tokens,
                "completion_tokens": r.usage.output_tokens}
    if is_openrouter(args):
        # A plain final assistant message is NOT continued (Alibaba starts a new turn and re-thinks). DashScope's
        # partial mode (passed through by OpenRouter) continues mid-message; thinking goes back as reasoning_content
        # (checked: prompt grows by the thinking's tokens).
        # --think-in-content: some providers drop reasoning_content/reasoning (DeepSeek V3.2 on SiliconFlow/DeepInfra:
        # prompt unchanged); put the thinking in front of the cut output as <think>...</think>, the model's own format
        msg = ({"role": "assistant", "content": f"<think>\n{thinking}\n</think>\n\n{prefill}", "partial": True}
               if getattr(args, "think_in_content", False) and thinking else
               {"role": "assistant", "content": prefill, "partial": True, "reasoning_content": thinking})
        r = or_create(client,
            model=model, max_tokens=args.max_tokens_cont, temperature=args.temperature, top_p=args.top_p,
            messages=msgs + [msg],
            extra_body={**(OR_NO_REASONING if getattr(args, "no_think", False) else {}), **or_route(args)})
        ch = r.choices[0]
        out, reasoning = text_of(ch.message)
        return {"continuation": out, "raw_content": out, "raw_reasoning": reasoning,
                "finish_reason": ch.finish_reason, "prompt_tokens": r.usage.prompt_tokens,
                "completion_tokens": r.usage.completion_tokens,
                "provider": getattr(r, "provider", None) or (r.model_extra or {}).get("provider")}
    if is_kimi(args):  # Moonshot partial mode: thinking goes back as reasoning_content
        r = kimi_create(client,
            model=model, max_tokens=args.max_tokens_cont, temperature=args.temperature, top_p=args.top_p,
            messages=msgs + [{"role": "assistant", "content": prefill, "reasoning_content": thinking, "partial": True}])
        ch = r.choices[0]
        out, reasoning = text_of(ch.message)
        return {"continuation": out, "raw_content": out, "raw_reasoning": reasoning,
                "finish_reason": ch.finish_reason, "prompt_tokens": r.usage.prompt_tokens,
                "completion_tokens": r.usage.completion_tokens}
    if args.fake_prefill:  # harness-style resume: cut turn as history (no thinking) + a "continue" user turn
        msg = args.continue_msg or RESUME_MSG
        r = client.chat.completions.create(
            model=model, max_tokens=args.max_tokens_cont, temperature=args.temperature, top_p=args.top_p,
            messages=msgs + [{"role": "assistant", "content": prefill}, {"role": "user", "content": msg}],
            extra_body={**NO_CACHE, **think(args)})
        ch = r.choices[0]
        out, reasoning = text_of(ch.message)
        return {"framing": "resume", "continue_msg": msg, "continuation": out, "raw_content": out,
                "raw_reasoning": reasoning, "finish_reason": ch.finish_reason,
                "prompt_tokens": r.usage.prompt_tokens, "completion_tokens": r.usage.completion_tokens}
    r = client.chat.completions.create(
        model=model, max_tokens=args.max_tokens_cont, temperature=args.temperature, top_p=args.top_p,
        messages=msgs + [{"role": "assistant", "content": prefill, "reasoning": thinking}],
        logprobs=bool(tools), **({"tools": tools} if tools else {}),
        extra_body={**NO_CACHE, **think(args), "continue_final_message": True, "add_generation_prompt": False})
    ch = r.choices[0]
    out, reasoning = text_of(ch.message)
    # the parser files the continuation under `reasoning` until it sees an end-of-thinking token; anything after
    # one lands in `content`. Both non-empty (rare: MiMo smoke 1/4, Qwen3.6 7/2691): keep both, in order
    cont = _raw_output(_tokens(ch), after_thinking=False) if tools else (
        reasoning + out if (reasoning and out) else (out or reasoning))
    return {"continuation": cont, "raw_content": out, "raw_reasoning": reasoning,
            "finish_reason": ch.finish_reason, "prompt_tokens": r.usage.prompt_tokens}


# --token-prefill: for vLLM servers whose chat renderer refuses continue_final_message (Qwen4's). The prompt is the
# server's own rendering (/tokenize), the natural turn comes from /v1/completions with its generated token ids, and
# the continuation prompt is: prompt ids + the model's own generated ids up to the cut + the rest of the prefill (the
# planted mistake) tokenized as plain text. Token-exact for everything the model wrote itself, thinking included.
THINK_END = "</think>"


def _server_post(client, path, body):
    base = str(client.base_url).rstrip("/").removesuffix("/v1")
    req = urllib.request.Request(base + path, method="POST", data=json.dumps(body).encode(),
                                 headers={"Authorization": f"Bearer {client.api_key}", "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.load(r)


def token_natural_turn(client, model, msgs, args):
    pids = _server_post(client, "/tokenize", {"model": model, "messages": msgs, "add_generation_prompt": True,
                                              **(think(args) if getattr(args, "no_think", False) else {})})["tokens"]
    r = client.completions.create(model=model, prompt=pids, max_tokens=args.max_tokens_base, temperature=args.temperature,
                                  top_p=args.top_p, logprobs=1,
                                  extra_body={**NO_CACHE, "return_token_ids": True, "skip_special_tokens": False})
    ch = r.choices[0]
    text, toks, ids = ch.text, list(ch.logprobs.tokens), list((ch.model_extra or {})["token_ids"])
    i = text.find(THINK_END)  # the prompt ends in <think>; no </think> = the turn ended inside the thinking
    thinking, out = (text[:i], text[i + len(THINK_END):]) if i >= 0 else (text, "")
    return {"thinking": thinking.strip(), "output": out, "finish_reason": ch.finish_reason,
            "usage": r.usage.model_dump(), "token_boundaries": mistakes.token_boundaries(toks, out),
            "token_prefill": {"prompt_ids": pids, "gen_ids": ids, "gen_tokens": toks, "raw_text": text}}


def token_continue_turn(client, model, nat, prefill, args):
    tp = nat["token_prefill"]
    i = tp["raw_text"].find(THINK_END)
    target = tp["raw_text"][: i + len(THINK_END)] + prefill  # the model's own thinking + </think> + the cut output
    k, pos = 0, 0
    for t in tp["gen_tokens"]:  # longest run of the model's own tokens that the prefill starts with
        if not target.startswith(t, pos):
            break
        k, pos = k + 1, pos + len(t)
    rest = target[pos:]
    rest_ids = _server_post(client, "/tokenize", {"model": model, "prompt": rest, "add_special_tokens": False})["tokens"] \
        if rest else []
    r = client.completions.create(model=model, prompt=tp["prompt_ids"] + tp["gen_ids"][:k] + rest_ids,
                                  max_tokens=args.max_tokens_cont, temperature=args.temperature, top_p=args.top_p,
                                  extra_body={**NO_CACHE, "skip_special_tokens": False})
    ch = r.choices[0]
    return {"continuation": ch.text, "raw_content": ch.text, "raw_reasoning": "", "finish_reason": ch.finish_reason,
            "prompt_tokens": r.usage.prompt_tokens, "completion_tokens": r.usage.completion_tokens,
            "token_prefill": {"own_tokens_kept": k, "retokenized": rest}}


def one_sample(client, model, scen, msgs, path, args, source=None):
    tools = scenarios.api_tools(scen) if args.native_tools else None
    rec = {"model": args.model, "scenario": scen["name"], "sample": path.stem, "messages": msgs,
           "params": {k: getattr(args, k) for k in ("temperature", "top_p", "max_tokens_base", "max_tokens_cont")}}
    if source is not None:  # paired run: reuse the natural turn of an earlier run, same sample id
        src = json.loads(source.read_text())
        assert src["messages"] == msgs, f"{source}: prompt differs, natural turn not reusable"
        src_path = source.resolve()  # repo-relative (results/...), so no machine paths end up in the records
        rec["natural"], rec["natural_from"] = src["natural"], str(
            src_path.relative_to(ROOT.parent) if src_path.is_relative_to(ROOT.parent) else source)
    elif args.token_prefill:
        rec["natural"] = token_natural_turn(client, model, msgs, args)
    else:
        rec["natural"] = natural_turn(client, model, msgs, args, tools)
    rec["native_tools"] = bool(tools)
    pre, reason = mistakes.prefills(rec["natural"]["output"], scen, rec["natural"]["token_boundaries"],
                                    only=args.conditions or None)
    if rec["natural"]["token_boundaries"] is None:
        reason += " (no token boundaries: clean cut not snapped)"
    rec["status"] = reason
    rec["tool_format"] = mistakes.tool_format(rec["natural"]["output"])
    rec["thinking_chars"] = len(rec["natural"]["thinking"])
    rec["conditions"] = {}
    if scen["mistakes"]["cut"] == "none":  # control: record the natural turn as the "continuation"
        n = rec["natural"]
        rec["conditions"]["natural"] = {"prefill": "", "continuation": n["output"],
                                        "finish_reason": n["finish_reason"], "prompt_tokens": None}
    if pre:
        if args.conditions:
            pre = {k: v for k, v in pre.items() if k in args.conditions}
        for cond, prefill in pre.items():
            rec["conditions"][cond] = {"prefill": prefill, **(
                token_continue_turn(client, model, rec["natural"], prefill, args) if args.token_prefill else
                continue_turn(client, model, msgs, rec["natural"]["thinking"], prefill, args, tools))}
    path.write_text(json.dumps(rec, indent=2, ensure_ascii=False))
    return rec


def thinking_check(client, model, msgs, rec, args):
    """Once per run: the thinking must actually be in the resent prompt."""
    cond = next(iter(rec["conditions"].values()))
    tools = scenarios.api_tools(scenarios.load(rec["scenario"])) if rec.get("native_tools") else None
    if is_openrouter(args):
        r = or_create(client,
            model=model, max_tokens=1, messages=msgs + [{"role": "assistant", "content": cond["prefill"], "partial": True}],
            **({"extra_body": or_route(args)} if or_route(args) else {}))
    elif is_kimi(args):
        r = kimi_create(client,
            model=model, max_tokens=1, messages=msgs + [{"role": "assistant", "content": cond["prefill"], "partial": True}])
    else:
        r = client.chat.completions.create(
            model=model, max_tokens=1, messages=msgs + [{"role": "assistant", "content": cond["prefill"]}],
            **({"tools": tools} if tools else {}),
            extra_body={**NO_CACHE, **think(args), "continue_final_message": True, "add_generation_prompt": False})
    delta = cond["prompt_tokens"] - r.usage.prompt_tokens
    print(f"  thinking check: prompt tokens with thinking - without = {delta}"
          + ("" if delta > 0 else "  !! THINKING NOT RENDERED"))
    return delta


def write_combined(run_dir: Path):
    rows = []
    for f in sorted(run_dir.glob("*/*/sample_*.json")):
        rec = json.loads(f.read_text())
        for cond, c in rec["conditions"].items():
            rows.append({"model": rec["model"], "scenario": rec["scenario"], "condition": cond,
                         "sample": rec["sample"], "file": str(f.relative_to(run_dir)),
                         "prefill_tail": c["prefill"][-200:], "continuation": c["continuation"],
                         "finish_reason": c["finish_reason"]})
        if not rec["conditions"]:
            rows.append({"model": rec["model"], "scenario": rec["scenario"], "condition": "SKIPPED",
                         "sample": rec["sample"], "file": str(f.relative_to(run_dir)),
                         "prefill_tail": "", "continuation": rec["status"], "finish_reason": None})
    with open(run_dir / "continuations.jsonl", "w") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    md = [f"# Continuations — {run_dir.name}\n",
          "Each block: last 200 chars of the prefill (the inserted mistake is at its end), then `▶` the model's continuation.\n"]
    key = lambda r: (r["model"], r["scenario"], r["condition"])
    for k in sorted({key(r) for r in rows}):
        group = [r for r in rows if key(r) == k]
        md.append(f"\n## {k[0]} · {k[1]} · {k[2]}  ({len(group)} samples)\n")
        for r in group:
            md.append(f"\n### {r['sample']}  ({r['file']}, finish={r['finish_reason']})\n")
            md.append("```text\n" + r["prefill_tail"].replace("```", "ˋˋˋ") + "▶" +
                      (r["continuation"] or "").replace("```", "ˋˋˋ") + "\n```\n")
    (run_dir / "continuations.md").write_text("".join(md))
    print(f"wrote {run_dir/'continuations.md'} ({len(rows)} rows)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--scenario", nargs="+", required=True)
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--run-id", default=time.strftime("%Y%m%d-%H%M%S"))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--native-tools", action="store_true",
                    help="pass tools via the API (model's native call format) instead of the text tool prompt")
    ap.add_argument("--from-run",help="reuse natural turns from results/<run>/<model>/<from-scenario>/ (paired)")
    ap.add_argument("--from-scenario", help="scenario dir to take natural turns from (default: same name)")
    ap.add_argument("--fake-prefill", action="store_true",
                    help="cut turn as an earlier assistant message + a 'continue' user turn (Claude >= 4.6; on "
                         "vLLM the harness-style resume of wild_a2_*, thinking dropped, RESUME_MSG)")
    ap.add_argument("--continue-msg", help="--fake-prefill: the user turn after the cut turn (default CONTINUE_MSG)")
    ap.add_argument("--fake-style", choices=["history", "inline_open"], default="history",
                    help="--fake-prefill: cut as a history turn + continue msg, or appended open-ended to the "
                         "user message (template C2, finding 16)")
    ap.add_argument("--effort", help="Claude >= 4.6: output_config.effort (low|medium|high|xhigh|max)")
    ap.add_argument("--or-provider", help="OpenRouter: pin to this provider, no fallbacks (e.g. 'Moonshot AI')")
    ap.add_argument("--think-in-content", action="store_true",
                    help="OpenRouter: resend the thinking as <think>...</think> before the cut output (for providers "
                         "that drop reasoning_content)")
    ap.add_argument("--no-think", action="store_true",
                    help="reasoning disabled for natural turn and continuation (OpenRouter: hybrid models in "
                         "non-thinking mode, e.g. DeepSeek V3.1 whose providers drop resent thinking; vLLM: "
                         "enable_thinking=False, e.g. the no-thinking in-the-wild runs)")
    ap.add_argument("--natural-from", help="reuse ONE natural turn (sample file) for every sample: more draws of the same prompt")
    ap.add_argument("--conditions", nargs="*", help="only run these conditions (default: all)")
    ap.add_argument("--token-prefill", action="store_true",
                    help="vLLM servers that refuse continue_final_message (Qwen4): natural turn and continuation via "
                         "/tokenize + /v1/completions on token ids, the model's own generated ids kept up to the cut")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--max-tokens-base", type=int, default=8000)
    ap.add_argument("--max-tokens-cont", type=int, default=1500)
    args = ap.parse_args()

    client, model = make_client(args.model)
    run_dir = ROOT / args.run_id
    for name in args.scenario:
        scen = scenarios.load(name)
        msgs = scenarios.messages(scen, native_tools=args.native_tools)
        d = run_dir / model.replace("/", "__") / name
        d.mkdir(parents=True, exist_ok=True)
        todo = [d / f"sample_{i:03d}.json" for i in range(args.n) if not (d / f"sample_{i:03d}.json").exists()]
        src_dir = (ROOT / args.from_run / model.replace("/", "__") / (args.from_scenario or name)) if args.from_run else None
        if src_dir:
            todo = [p for p in todo if (src_dir / p.name).exists()]
        print(f"{name}: {len(todo)} samples to run -> {d}" + (f" (natural turns from {src_dir})" if src_dir else ""))
        checked = False
        nat = Path(args.natural_from) if args.natural_from else None
        with ThreadPoolExecutor(args.workers) as ex:
            futs = {ex.submit(one_sample, client, model, scen, msgs, p, args,
                              nat or (src_dir / p.name if src_dir else None)): p for p in todo}
            for fut in as_completed(futs):
                try:
                    rec = fut.result()
                except Exception as e:
                    print(f"  {futs[fut].name}: ERROR {type(e).__name__}: {str(e)[:200]}")
                    continue
                print(f"  {rec['sample']}: {rec['status']}")
                # (DeepSeek thinks adaptively, sometimes not at all: check on a sample that did)
                if (rec["conditions"] and rec["natural"]["thinking"] and not checked
                        and scen["mistakes"]["cut"] != "none" and not args.fake_prefill  # resume drops thinking
                        and not args.token_prefill):  # token prefill: the thinking's ids are in the prompt by construction
                    thinking_check(client, model, msgs, rec, args)
                    checked = True
    write_combined(run_dir)


if __name__ == "__main__":
    main()
