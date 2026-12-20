"""Simple-rule baselines on the in-domain test error traces (no model scored). -> results/rules_test.{md,json}
Rule code and metrics follow eval_v3.py; the best constant step is fitted on train only. Run from anywhere: python rules_test.py"""
import os, sys, json, re
import numpy as np
D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, D)
from baselines import parse_steps
ROOT = os.path.dirname(D)
KW = re.compile(r"error|fail|exception|not found|invalid|traceback|denied|cannot", re.I)
SRC = {"agentprocessbench": "APB", "codetracebench": "CTB"}
def items(split):
    out = []
    for l in open(f"{ROOT}/local/rows/{split}.jsonl", encoding="utf8"):
        r = json.loads(l); m = r["_meta"]
        if m["qtype"] != "first_error_step" or m["answer"] == "none" or m["cut_gold"] or m["ood"] or m["source"] not in SRC: continue
        out.append(dict(src=SRC[m["source"]], opts=[int(o) for o in r["questions"]["first_error_step"]["criteria"] if o != "none"],
                        gold=int(m["answer"]), n=m["n_steps"], state=r["state"]))
    return out
train = items("train")
def best_const(gl): return max(range(1, 61), key=lambda k: np.mean([(min(k, n) <= g and g - min(k, n) <= 2) for g, n in gl]))
CONST = {s: best_const([(i["gold"], i["n"]) for i in train if i["src"] == s]) for s in SRC.values()}
def kw(it):
    ps = parse_steps(it["state"])
    for k in it["opts"]:
        if k in ps and KW.search(ps[k][0] + " " + ps[k][1]): return k
    return it["opts"][-1]
RULES = {"first step": lambda it: it["opts"][0], "last step": lambda it: it["opts"][-1], "middle step": lambda it: it["opts"][len(it["opts"]) // 2],
         "best constant": lambda it: min(it["opts"], key=lambda k: abs(k - CONST[it["src"]])) if CONST[it["src"]] <= it["opts"][-1] else it["opts"][-1],
         "keyword rule": kw}
def score(its, rule):
    s = [rule(i) for i in its]
    return dict(n=len(its), hit1=float(np.mean([a == i["gold"] for a, i in zip(s, its)])), start2=float(np.mean([a <= i["gold"] and i["gold"] - a <= 2 for a, i in zip(s, its)])))
def run(split):
    its = items(split); return {r: {s: score([i for i in its if i["src"] == s], f) for s in SRC.values()} for r, f in RULES.items()}
res = run("test")
if "--check" in sys.argv:   # same code on val must match eval_v3.json (val error traces); asserts
    ev = json.load(open(f"{ROOT}/results/eval_v3.json"))
    v = run("val")
    for r in RULES:
        for s in SRC.values():
            a, b = v[r][s], ev["start"][r][f"{s} val"]
            assert a["n"] == b["n"] and abs(a["hit1"] - b["hit1"]) < 1e-9 and abs(a["start2"] - b["start2"]) < 1e-9, (r, s, a, b)
    print("check ok: rules on val equal eval_v3.json")
v3 = json.load(open(f"{ROOT}/results/ft_ship_v3.json"))["in_domain_start"]
M = {SRC[k]: dict(n=x["n"], hit1=x["hit1"]["a"][0], start2=x["start2"]["a"][0]) for k, x in v3.items()}
for s in SRC.values(): assert M[s]["n"] == res["first step"][s]["n"], (s, M[s]["n"])
best = {s: max(RULES, key=lambda r: res[r][s]["hit1"]) for s in SRC.values()}
json.dump(dict(rules=res, best_rule_by_hit1=best, best_const_fitted_on_train=CONST, v3=M), open(f"{ROOT}/results/rules_test.json", "w"), indent=1)
f = lambda x: f"{x:.3f}"
L = ["# rules_test: simple rules on the in-domain test error traces (scripts/rules_test.py)", "",
     "Error traces only (answer != none, not cut_gold, in-domain); n matches ft_ship_v3. Best constant step fitted on train only: " + json.dumps(CONST) + ". No model is scored here; v3 numbers are copied from results/ft_ship_v3.json.", "",
     "| source | method | n | Hit@1 | Start@2 |", "|---|---|---|---|---|"]
for s in SRC.values():
    for r in RULES: L.append(f"| {s} | {r} | {res[r][s]['n']} | {f(res[r][s]['hit1'])} | {f(res[r][s]['start2'])} |")
    L.append(f"| {s} | v3 (from ft_ship_v3) | {M[s]['n']} | {f(M[s]['hit1'])} | {f(M[s]['start2'])} |")
L += ["", "Best rule by Hit@1: " + ", ".join(f"{s} = {best[s]}" for s in best)]
open(f"{ROOT}/results/rules_test.md", "w", encoding="utf8").write("\n".join(L) + "\n"); print("\n".join(L))
