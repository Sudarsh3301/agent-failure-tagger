"""P0: rows for the official Who&When Pro text release (6,257 traces). Task-grouped 8:2 train/test split by (benchmark, query, answer),
seed 42 (as in ReCast, arXiv 2610.11334); 10% of train groups -> dev (seed 0). Rows via build_rows.fit_trace / make_rows.
-> local/rows/wwp2_{train,dev,test}.jsonl, results/wwp_gate.{md,json}"""
import os, sys, json, random, hashlib, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_rows as B, wwp_official as W
import numpy as np
SRC = f"{B.D}/whowhen_pro_official/data/text.jsonl"
raw = [json.loads(l) for l in open(SRC)]
recs, drop = [], collections.Counter()
for r in raw:
    t = W.to_trace(r)
    if not t["gold"] or not t["steps"]: drop["gold_not_resolved"] += 1; continue
    h = hashlib.md5((r["benchmark"] + "\x00" + t["task"] + "\x00" + t["answer"]).encode()).hexdigest()[:12]
    recs.append(dict(source="who_and_when_pro", subset=r["framework"], group=f"wwp2/{r['benchmark']}/{h}", trace_id=f"wwp2/{r['id']}",
                     trace={"task": t["task"], "steps": t["steps"]}, forbidden=[r["id"]], first_err=t["gold"], labels=None, benchmark=r["benchmark"]))
groups = sorted({x["group"] for x in recs}); random.Random(42).shuffle(groups); cut = round(.8 * len(groups))
split = {g: ("train" if i < cut else "test") for i, g in enumerate(groups)}
trg = sorted(g for g in groups if split[g] == "train"); random.Random(0).shuffle(trg)
for g in trg[:round(.1 * len(trg))]: split[g] = "dev"
rows = {"train": [], "dev": [], "test": []}; stat = collections.defaultdict(lambda: collections.defaultdict(list))
for rec in recs:
    res = B.fit_trace(rec)
    if isinstance(res, str): drop[f"fit_{res}"] += 1; continue
    text, omit, ft = res; sp = split[rec["group"]]
    s = stat[rec["subset"]]; s["steps"].append(len(rec["trace"]["steps"])); s["tok"].append(ft); s["cut"].append(omit is not None)
    s["cut_gold"].append(omit is not None and omit[0] <= rec["first_err"] <= omit[1]); s["split"].append(sp)
    for row in B.make_rows(rec, "test" if sp != "train" else "train", text, omit, ft):
        row["_meta"]["split"] = sp; row["_meta"]["benchmark"] = rec["benchmark"]; rows[sp].append(row)
for sp, rs in rows.items():
    with open(f"{B.OUT}/wwp2_{sp}.jsonl", "w") as f:
        for r in rs: f.write(json.dumps(r, ensure_ascii=False) + "\n")
tr_states = {r["state"] for r in rows["train"]}; dup = sum(r["state"] in tr_states for sp in ("dev", "test") for r in rows[sp])
ntr = lambda sp: len({r["_meta"]["trace_id"] for r in rows[sp]})
summ = {"source": SRC, "traces_in": len(raw), "dropped": dict(drop), "traces": {sp: ntr(sp) for sp in rows}, "groups": {sp: sum(v == sp for v in split.values()) for sp in rows},
        "dev_or_test_states_also_in_train": dup, "frameworks": {}}
for fw, s in sorted(stat.items()):
    summ["frameworks"][fw] = dict(n=len(s["steps"]), steps_median=float(np.median(s["steps"])), steps_p90=float(np.percentile(s["steps"], 90)), tok_median=int(np.median(s["tok"])),
                                  tok_p90=int(np.percentile(s["tok"], 90)), cut_rate=round(float(np.mean(s["cut"])), 3), gold_in_cut=int(sum(s["cut_gold"])),
                                  split=dict(collections.Counter(s["split"])))
json.dump(summ, open(f"{B._ROOT}/results/wwp_gate.json", "w"), indent=1); print(json.dumps(summ, indent=1))
