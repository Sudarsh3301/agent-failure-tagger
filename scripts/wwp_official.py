"""Who&When Pro official text release (Leoxx/whowhen_pro, data/text.jsonl) -> normalised traces.
to_trace(r) -> dict(task, steps=[{actor, action, obs}], gold (1-based step), gold_src, injected_idx (from the release's own
is_injected/phase flags, used ONLY to check the mapping, never rendered)). Fields that mark the injection (is_injected, is_replayed,
is_live, phase, injection_via) are never copied into steps."""
import json, re
J = lambda x: json.loads(x) if isinstance(x, str) else x
s_ = lambda x: "" if x is None or str(x) == "None" else str(x)


def to_trace(r):
    fw, tr, gt, task = r["framework"], J(r["trajectory"]), J(r["ground_truth"]), J(r["task"])
    steps, flags, keys = [], [], []          # keys: per step, what the gold label refers to
    for e in tr:
        k = e.get("kind")
        if k in ("user", "final_answer"): continue
        if fw in ("alfagent", "smolagents"):
            if k == "planning":                    # smolagents plan; gold step 0 = the plan before action 1
                steps.append({"actor": "planner", "action": s_(e.get("plan")), "obs": ""}); flags.append(None); keys.append(0 if not any(isinstance(x, int) and x > 0 for x in keys) else None); continue
            if k != "action": continue
            act = s_(e.get("action")) if fw == "alfagent" else (s_(e.get("reasoning")) + "\n" + s_(e.get("code"))).strip()
            obs = s_(e.get("observation")) + ("\nError: " + s_(e.get("error")) if s_(e.get("error")) else "")
            steps.append({"actor": "agent", "action": act, "obs": obs}); flags.append(None); keys.append(int(e["step_number"]))
        elif fw == "magentic-one":
            steps.append({"actor": s_(e.get("agent")), "action": s_(e.get("output")), "obs": ""})
            ph = s_(e.get("phase")); flags.append("injected" in ph or bool(e.get("injection_via"))); keys.append(f"{e.get('round')}.{e.get('position')}")
        elif fw in ("debate", "dylan"):
            for t in J(e.get("turns")) or []:
                steps.append({"actor": s_(t.get("agent_id")), "action": s_(t.get("output")), "obs": ""})
                flags.append(s_(t.get("is_injected")) == "True"); keys.append((int(e["round"]), s_(t.get("agent_id"))))
        else:                                     # macnet, metagpt, mathchat: flat agent turns
            steps.append({"actor": s_(e.get("agent_id")) + (f" ({e.get('role')})" if e.get("role") and e.get("role") != e.get("agent_id") else ""), "action": s_(e.get("output")), "obs": ""})
            flags.append(s_(e.get("is_injected")) == "True")
            keys.append(int(e["stage"]) if fw == "metagpt" else (int(e["round"]), int(e["position"])) if fw == "mathchat" else None)
    if fw in ("alfagent", "smolagents"): gold = keys.index(int(gt["step"])) + 1 if int(gt["step"]) in keys else None; src = "step_number"
    elif fw == "magentic-one": gold = keys.index(str(gt["step"])) + 1 if str(gt["step"]) in keys else None; src = "round.position"
    elif fw in ("debate", "dylan"):
        ag = set(gt.get("agents") or []); c = [i for i, kk in enumerate(keys) if kk[0] == int(gt["round"]) and kk[1] in ag]; gold = c[0] + 1 if c else None; src = "round+agents (first turn)"
    elif fw == "metagpt": gold = keys.index(int(gt["stage"])) + 1 if int(gt["stage"]) in keys else None; src = "stage"
    elif fw == "mathchat": kk = (int(gt["round"]), int(gt["position"])); gold = keys.index(kk) + 1 if kk in keys else None; src = "round+position"
    else:                                         # macnet: entries carry no round/position; gold = (round, position) over agent turns in order
        kk = int(gt["round"]) + int(gt["position"]) + 1; gold = kk if 1 <= kk <= len(steps) else None; src = "macnet round+position+1 (checked against is_injected)"
    inj = [i + 1 for i, f in enumerate(flags) if f]
    return dict(task=s_(task.get("query")), answer=s_(task.get("answer")), steps=steps, gold=gold, gold_src=src, injected_idx=inj, agent=gt.get("agent") or (gt.get("agents") or [None])[0])
