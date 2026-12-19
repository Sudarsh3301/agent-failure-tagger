"""Split the OOD test sources 50/50 by task (seed 0) -> local/rows/ood_split.json {trace_id: dev|test}.
Task key = normalized TASK line of the rendered state (whitespace collapsed, lowercased, first 300 chars)."""
import os, json, random, re, collections
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
tr, key = {}, {}
for l in open(f"{ROOT}/local/rows/test.jsonl"):
    r = json.loads(l); m = r["_meta"]
    if m["source"] not in ("who_and_when", "who_and_when_pro"): continue
    t = r["state"].split("\n")[0]; assert t.startswith("TASK: ")
    tr[m["trace_id"]] = m["source"]; key[m["trace_id"]] = " ".join(t[6:].lower().split())[:300]
out = {}
for src in ("who_and_when", "who_and_when_pro"):
    groups = sorted({key[t] for t in tr if tr[t] == src}); random.Random(0).shuffle(groups)
    half = {g: ("dev" if i < len(groups) / 2 else "test") for i, g in enumerate(groups)}
    for t in tr:
        if tr[t] == src: out[t] = half[key[t]]
    c = collections.Counter(out[t] for t in tr if tr[t] == src)
    print(src, "tasks", len(groups), "traces", dict(c))
json.dump(out, open(f"{ROOT}/local/rows/ood_split.json", "w"), indent=0, sort_keys=True)
