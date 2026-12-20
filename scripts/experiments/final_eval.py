"""Step 2: the test run of final model F (artifacts/tagger) -> results/final_ship.{md,json}.
In-domain test: F vs A (frozen probe, train only; results/final_test.md preds) vs TF-IDF+LR vs Jev. OOD *test halves* (ood_split.json): which-step (gate off, none removed),
gated first-error, best constant step chosen on the dev halves. python final_eval.py"""
import os, sys, json, re, collections
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import probe_final as PF, tagger as TG, eval as E
ROOT = PF.ROOT
split = json.load(open(f"{ROOT}/local/rows/ood_split.json"))
rt = PF.rows_of("test"); dt = PF.ld("test"); layers, Tte = dt["layers"], dt["traces"]
ood_all = [r for r in rt if r["_meta"]["ood"]]
assert all(split.get(r["_meta"]["trace_id"]) in ("dev", "test") for r in ood_all)
ind = [r for r in rt if not r["_meta"]["ood"]]
ood = [r for r in ood_all if split[r["_meta"]["trace_id"]] == "test"]; dev = [r for r in ood_all if split[r["_meta"]["trace_id"]] == "dev"]
SRC = ["agentprocessbench", "codetracebench", "who_and_when", "who_and_when_pro"]; OODS = SRC[2:]
fe_ok = lambda rows: [r for r in rows if r["_meta"]["qtype"] == "first_error_step" and r["_meta"]["answer"] != "none" and not r["_meta"]["cut_gold"]]
rd = lambda n: {p["id"]: p for p in map(json.loads, open(f"{ROOT}/local/preds/{n}.jsonl", encoding="utf8"))}
# ---- predictions
art = TG.load()
PF_ = {p["id"]: p for p in TG.row_preds(art, Tte, layers, ind + ood)}
PF_off = {p["id"]: p for p in TG.row_preds(art, Tte, layers, ood, gate_off=True)}
Ttr = PF.ld("train")["traces"]; states = {}
for r in rt + PF.rows_of("val") + PF.rows_of("train"): states.setdefault(r["_meta"]["trace_id"], r["state"])
pa = PF.fit(Ttr, PF.ld("train")["layers"], states)          # A, refit (deterministic) to get gate-off OOD predictions
A_file = rd("probe_final_test"); A_re = {p["id"]: p for p in pa(Tte, ood)}
dif = max(max(abs(A_re[i]["probs"][o] - A_file[i]["probs"][o]) for o in A_re[i]["probs"]) for i in A_re if "probs" in A_re[i])
print("A refit vs stored test preds, max abs diff:", dif, flush=True)
A_off = {p["id"]: p for p in pa(Tte, ood, gate_off=True)}
M = {"F": PF_, "A": A_file, "TF-IDF+LR": rd("tfidf_lr_test"), "Jev": rd("jev_test")}
OFF = {"F": PF_off, "A": A_off, "TF-IDF+LR": M["TF-IDF+LR"], "Jev": M["Jev"]}
# ---- constants chosen on dev halves
const = {s: collections.Counter(int(r["_meta"]["answer"]) for r in fe_ok(dev) if r["_meta"]["source"] == s).most_common(1)[0][0] for s in OODS}
print("dev constants", const, flush=True)
# ---- in-domain + OOD gated via eval.py
J = {"in_domain": {}, "ood_gated": {}, "ood_which_step": {}, "const": const}
for name, P in M.items():
    for r in E.evaluate(ind, P):
        if r["block"] == "headline": J["in_domain"].setdefault(name, {}).setdefault(r["source"], {})[r["qtype"]] = {k: list(map(float, v)) for k, v in r["metrics"].items()}
    for r in E.evaluate(ood, P):
        if r["block"] == "headline" and r["qtype"] == "first_error_step": J["ood_gated"].setdefault(name, {})[r["source"]] = {"n": r["n"], **{k: list(map(float, v)) for k, v in r["metrics"].items()}}
# ---- which-step (gate off, none removed): bootstrap over traces
rng = np.random.default_rng(0)
def ci(v):
    v = np.array(v, float); b = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(2000)]; return [float(v.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]
for s in OODS:
    rs = [r for r in fe_ok(ood) if r["_meta"]["source"] == s]
    for name, P in OFF.items():
        h = [float(max((o for o in P[r["_meta"]["id"]]["probs"] if o != "none"), key=P[r["_meta"]["id"]]["probs"].get) == r["_meta"]["answer"]) for r in rs]
        J["ood_which_step"].setdefault(name, {})[s] = {"n": len(rs), "hit1": ci(h)}
    h = [float(str(const[s]) == r["_meta"]["answer"]) for r in rs]
    J["ood_which_step"].setdefault("best const (dev)", {})[s] = {"n": len(rs), "hit1": ci(h)}
    J["ood_gated"].setdefault("best const (dev)", {})[s] = {"n": len(rs), "hit1": ci(h)}
# ---- leak checks: dev vs test halves, and test halves vs every other split
norm = lambda st: " ".join(st.split("\n")[0][6:].lower().split())[:300]
leak = {}
for s in OODS:
    d = {norm(r["state"]) for r in dev if r["_meta"]["source"] == s}; t = {norm(r["state"]) for r in ood if r["_meta"]["source"] == s}
    leak[f"{s}_task_text_shared_dev_test"] = len(d & t)
trs = {r["state"] for r in rt if split.get(r["_meta"]["trace_id"]) == "dev"} | {r["state"] for f in ("train", "val") for r in PF.rows_of(f)}
leak["test_half_states_identical_to_train_val_dev_states"] = len({r["state"] for r in ood + ind} & trs)
J["leak"] = leak; print("LEAK", leak, flush=True)
json.dump(J, open(f"{ROOT}/results/final_ship.json", "w"), indent=1)
# ---- markdown
f = lambda v: "-" if v is None or v[0] != v[0] else f"{v[0]:.2f} ({v[1]:.2f}-{v[2]:.2f})"
NM = {"agentprocessbench": "AgentProcessBench (in-domain)", "codetracebench": "CodeTraceBench (in-domain)", "who_and_when": "Who&When test half (OOD)", "who_and_when_pro": "Who&When Pro test half (OOD)"}
MN = ["F", "A", "TF-IDF+LR", "Jev", "best const (dev)"]
L = ["# Final model F: test results (19 Dec)\n", "F = frozen Kev-0.8B layer-12 features + TF-IDF, LR heads, trained on in-domain train + all Who&When / Who&When Pro **dev-half** traces (x7). A = same recipe, in-domain train only. Point (95% group-bootstrap CI). OOD groups are traces.\n",
     "OOD test halves contain only traces with an error, so the gate (clean-trace detection) is not tested there. Constant = best single step on the dev halves " + json.dumps(const) + ". The in-domain test was also scored earlier with the in-domain-only model (A); the OOD test halves are scored here for the first time.\n",
     "## Headline\n", "| test set | metric | " + " | ".join(MN) + " |", "|---|---|" + "---|" * len(MN)]
g = lambda d, *k: d.get(k[0], {}).get(k[1], {}) if d else {}
for s in SRC[:2]:
    L.append(f"| {NM[s]} | first-error Hit@1, error traces | " + " | ".join(f(J['in_domain'][m][s]["first_error_step"]["acc_err"]) if m in J["in_domain"] else "-" for m in MN) + " |")
    L.append(f"| {NM[s]} | first-error Hit@1, overall | " + " | ".join(f(J['in_domain'][m][s]["first_error_step"]["hit1"]) if m in J["in_domain"] else "-" for m in MN) + " |")
    L.append(f"| {NM[s]} | step AUROC | " + " | ".join(f(J['in_domain'][m][s]["step_is_error"]["auroc"]) if m in J["in_domain"] else "-" for m in MN) + " |")
for s in OODS:
    L.append(f"| {NM[s]} (n={J['ood_which_step']['F'][s]['n']}) | which-step Hit@1 (gate off) | " + " | ".join(f(J["ood_which_step"][m][s]["hit1"]) for m in MN) + " |")
    L.append(f"| {NM[s]} | gated first-error Hit@1 | " + " | ".join(f(J["ood_gated"][m][s].get("hit1")) for m in MN) + " |")
L += ["\n## In-domain detail (test; error traces / clean traces)\n", "| source | method | Hit@1 overall | acc_err | acc_clean | within ±2 | step AUROC | ECE |", "|---|---|---|---|---|---|---|---|"]
for s in SRC[:2]:
    for m in MN[:4]:
        d = J["in_domain"][m][s]; q = d["first_error_step"]
        L.append(f"| {s} | {m} | {f(q['hit1'])} | {f(q['acc_err'])} | {f(q['acc_clean'])} | {f(q['within2'])} | {f(d['step_is_error']['auroc'])} | {f(q['ece'])} |")
L += ["\n## OOD test halves, detail (gated: Hit@1, within ±2, ECE)\n", "| source | method | gated Hit@1 | within ±2 | ECE | which-step Hit@1 |", "|---|---|---|---|---|---|"]
for s in OODS:
    for m in MN[:4]:
        q = J["ood_gated"][m][s]; L.append(f"| {s} | {m} | {f(q['hit1'])} | {f(q['within2'])} | {f(q['ece'])} | {f(J['ood_which_step'][m][s]['hit1'])} |")
L += ["\n## Checks\n", f"- A refit vs stored A predictions, max abs diff: {dif:.2e}", f"- Leak checks: {json.dumps(leak)}"]
open(f"{ROOT}/results/final_ship.md", "w", encoding="utf8").write("\n".join(L) + "\n"); print("\n".join(L))
