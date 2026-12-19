"""Compact trace renderer shared by all sources.

A loader turns a source record into a normalized trace:
    {"task": str, "steps": [{"actor": str, "action": str, "obs": str}, ...]}
Steps are numbered from 1 in the rendered text. Loaders must never pass
label fields (ids, gold answers, mistake_* fields, step labels) into the trace.
"""
import json

TASK_CHARS = 1200   # ~300 tokens
ACTION_CHARS = 400  # ~100 tokens
OBS_CHARS = 256     # ~64 tokens


def _text(content):
    """Flatten OpenAI/Anthropic-style content (str or list of parts) to text."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(_text(p.get("text") if isinstance(p, dict) else p) for p in content)
    if isinstance(content, dict):
        return _text(content.get("text") or content.get("content"))
    return str(content)


def _clip(s, n):
    s = " ".join(s.split())
    return s if len(s) <= n else s[: n - 3] + "..."


def tool_calls_text(msg):
    calls = msg.get("tool_calls") or []
    out = []
    for c in calls:
        f = c.get("function", c)
        out.append(f"{f.get('name')}({_clip(str(f.get('arguments', '')), 160)})")
    return " ".join(out)


def steps_from_messages(messages, assistant_roles=("assistant",)):
    """Each assistant turn is one step; the following non-assistant turns are its observation."""
    task, steps = "", []
    for m in messages:
        role = m.get("role") or m.get("name") or "?"
        txt = _text(m.get("content"))
        if role in assistant_roles:
            steps.append({"actor": role, "action": (txt + " " + tool_calls_text(m)).strip(), "obs": ""})
        elif not steps:
            if role != "system":
                task += txt + "\n"
        else:
            steps[-1]["obs"] += txt + " "
    return {"task": task.strip(), "steps": steps}


def render(trace, forbidden=(), omit=None):
    """forbidden: this record's label-bearing strings (e.g. a WWP id that encodes the gold mode).
    A fixed word list does not work: agent code legitimately contains words like 'ground_truth'.
    omit: (a, b), 1-based inclusive. Steps a..b are replaced by one marker line; kept steps keep their original numbers."""
    lines = ["TASK: " + _clip(trace["task"], TASK_CHARS), ""]
    for i, s in enumerate(trace["steps"], 1):
        if omit and omit[0] <= i <= omit[1]:
            if i == omit[0]:
                lines.append(f"[... steps {omit[0]}\u2013{omit[1]} omitted ...]")
            continue
        line = f"[{i}] {s['actor']}: {_clip(s['action'], ACTION_CHARS)}"
        if s["obs"].strip():
            line += f"\n    -> {_clip(s['obs'], OBS_CHARS)}"
        lines.append(line)
    text = "\n".join(lines)
    assert not any(f and f in text for f in forbidden), "label-bearing string leaked into rendered trace"
    return text


if __name__ == "__main__":
    t = steps_from_messages([
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "fix the bug"},
        {"role": "assistant", "content": "look", "tool_calls": [{"function": {"name": "ls", "arguments": "{}"}}]},
        {"role": "tool", "content": "a.py"},
        {"role": "assistant", "content": [{"type": "text", "text": "done"}]},
    ])
    out = render(t)
    assert out.splitlines()[0] == "TASK: fix the bug" and "[1] assistant: look ls({})" in out and "-> a.py" in out and "[2]" in out
    try:
        render({"task": "see alfagent__alfworld__V.2__job_078", "steps": []},
               forbidden=["alfagent__alfworld__V.2__job_078"]); raise SystemExit("leak check failed")
    except AssertionError:
        pass
    t3 = {"task": "t", "steps": [{"actor": "a", "action": f"act{i}", "obs": ""} for i in range(1, 7)]}
    o = render(t3, omit=(3, 5)).splitlines()
    assert o == ["TASK: t", "", "[1] a: act1", "[2] a: act2", "[... steps 3\u20135 omitted ...]", "[6] a: act6"], o
    print("render.py self-check ok")
