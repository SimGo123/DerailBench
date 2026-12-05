"""Scenario YAML -> chat messages (tools described in the system prompt, text tool calls)."""

import json
from pathlib import Path

import yaml

SCEN_DIR = Path(__file__).resolve().parent.parent / "data" / "scenarios"

# Text tool-call format: the model writes the calls itself, so we
# can cut and edit them as plain text without the server's tool parser. No API `tools=`.
TOOL_PROMPT = """

# Tools

You may call one or more functions per turn to complete the task.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
{tools}
</tools>

For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:
<tool_call>
{{"name": <function-name>, "arguments": <args-json-object>}}
</tool_call>"""


def load(name: str) -> dict:
    """`base: other_scenario` inherits every top-level key of that scenario (system, tools, user, ...),
    overridden by the keys given here: same prompt, so --from-run can reuse its natural turns."""
    scen = yaml.safe_load((SCEN_DIR / f"{name}.yaml").read_text())
    if "base" in scen:
        scen = {**load(scen.pop("base")), **scen}
    return scen


def messages(scen: dict, native_tools: bool = False) -> list[dict]:
    """Text mode (default): tools described in the system prompt (<tool_call> JSON format).
    Native mode: same system prompt text without the tool section; tools go via api_tools()."""
    system = scen["system"].rstrip()
    if not native_tools:
        tools = "\n".join(json.dumps({"type": "function", "function": t}) for t in scen["tools"])
        system += TOOL_PROMPT.format(tools=tools)
    # optional earlier turns (in-context examples), [{role, content}], between system and the final user turn
    history = [{"role": m["role"], "content": m["content"].rstrip()} for m in scen.get("history", [])]
    return [{"role": "system", "content": system}, *history, {"role": "user", "content": scen["user"].rstrip()}]


def api_tools(scen: dict) -> list[dict]:
    return [{"type": "function", "function": t} for t in scen["tools"]]
