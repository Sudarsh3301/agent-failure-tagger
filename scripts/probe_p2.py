"""Phase 2 step 1: near-domain training. 5-fold task-grouped CV over the pooled OOD *dev* halves only (test halves never read).
Variants: V1 = train + dev folds!=k; V2 = dev folds!=k only; V3 = V1 with dev traces replicated x7 (equal total weight to in-domain).
python probe_p2.py -> results/phase2_step1.md / .json"""
import os, sys, json, re, time, inspect, collections, random
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import probe_final as PF, eval as E
ROOT = PF.ROOT
REPS = 7
split = json.load(open(f"{ROOT}/local/rows/ood_split.json"))
layers, Ttr = PF.ld("train")["layers"], PF.ld("train")["traces"]
rt, rv = PF.rows_of("test"), PF.rows_of("val")
states = {}
for r in rt + rv + PF.rows_of("train"): states.setdefault(r["_meta"]["trace_id"], r["state"])
Tall = PF.ld("test")["traces"]
dev_rows = [r for r in rt if split.get(r["_meta"]["trace_id"]) == "dev"]
dev_fe = [r for r in dev_rows if r["_meta"]["qtype"] == "first_error_step" and r["_meta"]["answer"] != "none" and not r["_meta"]["cut_gold"]]
Tdev = {t: v for t, v in Tall.items() if split.get(t) == "dev"}
src_of = {t: v["source"] for t, v in Tdev.items()}
task = {t: " ".join(states[t].split("\n")[0][6:].lower().split())[:300] for t in Tdev}
# trainable dev traces: gold step visible
okt = {r["_meta"]["trace_id"] for r in dev_fe}
tids = sorted(Tdev)

# ---- folds grouped by task (union-find over task text and the source 'group' field)
par = {}
def find(x):
    par.setdefault(x, x)
    while par[x] != x: par[x] = par[par[x]]; x = par[x]
    return x
for t in tids: par[find(("t", task[t]))] = find(("g", Tdev[t]["group"]))
comp = collections.defaultdict(list)
for t in tids: comp[find(("t", task[t]))].append(t)
comps = sorted(comp.values(), key=lambda c: (-len(c), c[0])); random.Random(0).shuffle(comps)
fold, size = {}, [0] * 5
for c in sorted(comps, key=len, reverse=True):
    k = int(np.argmin(size)); size[k] += len(c)
    for t in c: fold[t] = k
leak = {"folds_trace_counts": size, "n_task_components": len(comps)}
ft = collections.defaultdict(set)
for t in tids: ft[task[t]].add(fold[t])
leak["tasks_in_multiple_folds"] = sum(len(v) > 1 for v in ft.values())
fg = collections.defaultdict(set)
for t in tids: fg[Tdev[t]["group"]].add(fold[t])
leak["groups_in_multiple_folds"] = sum(len(v) > 1 for v in fg.values())
assert leak["tasks_in_multiple_folds"] == 0 and leak["groups_in_multiple_folds"] == 0
print("GROUPING", leak, flush=True)
# rendered-text leak scan: label/answer strings in states of dev traces
pat = re.compile(r"mistake_step|mistake_agent|ground[ _]?truth|\bfirst error\b|error step|is_correct|\bmistake\b", re.I)
leak["state_label_pattern_hits"] = sum(bool(pat.search(states[t])) for t in tids)
leak["state_label_pattern_example"] = next((m.group(0) for t in tids for m in [pat.search(states[t])] if m), None)
print("LEAKSCAN", leak["state_label_pattern_hits"], leak["state_label_pattern_example"], flush=True)

# ---- V2 fit: PF.fit with the step_is_error head removed (dev has no step labels)
src = inspect.getsource(PF.fit)
a, b = src.index("    # step_is_error head"), src.index("    def predict")
fit_noA = src[:a] + "    mA = None; cat = None; XA = None\n" + src[b:]
# dev-only traces are all errors -> the gate has one class; use a constant gate (P(error)~1), so V2 gated == which-step
fit_noA = re.sub(r"mG = LogisticRegression\(C=(?:\.01|CG), max_iter=300\)\.fit\(scG\.transform\(Mg\), yg\)",
                 "mG = type('G', (), {'decision_function': lambda s, x: np.array([9.0])})()", fit_noA)
assert "'G'" in fit_noA
ns = dict(vars(PF)); exec(fit_noA, ns); fit_dev_only = ns["fit"]


def fitter(variant, train_dev):
    if variant == "V2": return fit_dev_only({t: Tdev[t] for t in train_dev}, layers, states)
    T = dict(Ttr)
    for t in train_dev:
        T[t] = Tdev[t]
        if variant == "V3":
            for i in range(REPS - 1): T[f"{t}#r{i}"] = Tdev[t]; states[f"{t}#r{i}"] = states[t]
    return PF.fit(T, layers, states)


def const_step(train_ts, s):
    c = collections.Counter(int(Tdev[t]["fe"]) for t in train_ts if src_of[t] == s and t in okt)
    return c.most_common(1)[0][0]


def argmax_nonone(p): return max((o for o in p["probs"] if o != "none"), key=p["probs"].get)


res = {}
variants = sys.argv[1:] or ["V1", "V2", "V3"]
for V in variants:
    hit_off, hit_gt, hit_const = {}, {}, {}
    t0 = time.time()
    for k in range(5):
        trn = [t for t in tids if fold[t] != k and t in okt]; tst = [t for t in tids if fold[t] == k]
        rows = [r for r in dev_fe if fold[r["_meta"]["trace_id"]] == k]
        if not rows: continue
        predict = fitter(V, trn); Tk = {t: Tdev[t] for t in tst}
        off = {p["id"]: p for p in predict(Tk, rows, gate_off=True)}; gt = {p["id"]: p for p in predict(Tk, rows)}
        cs = {s: const_step(trn, s) for s in ("who_and_when", "who_and_when_pro")}
        for r in rows:
            m = r["_meta"]; i = m["id"]
            hit_off[m["trace_id"]] = float(argmax_nonone(off[i]) == m["answer"])
            hit_gt[m["trace_id"]] = float(max(gt[i]["probs"], key=gt[i]["probs"].get) == m["answer"])
            hit_const[m["trace_id"]] = float(str(cs[m["source"]]) == m["answer"])
        print(V, "fold", k, "done", round(time.time() - t0), "s", flush=True)
    rng = np.random.default_rng(0); out = {}
    for s in ("who_and_when", "who_and_when_pro"):
        ts = [t for t in hit_off if src_of[t] == s]
        row = {"n": len(ts)}
        for name, h in (("which_step", hit_off), ("gated", hit_gt), ("const", hit_const)):
            v = np.array([h[t] for t in ts]); bs = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(2000)]
            row[name] = [float(v.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
        out[s] = row
    res[V] = out; print(V, json.dumps(out), flush=True)

# ---- in-domain val regression: V1 trained on ALL (trainable) dev traces vs A
if "V1" in variants:
    predict = fitter("V1", [t for t in tids if t in okt]); Tva = PF.ld("val")["traces"]
    pv = {p["id"]: p for p in predict(Tva, rv)}
    ev = E.evaluate(rv, pv, n_boot=200); val = {}
    for s in ("agentprocessbench", "codetracebench"):
        f = [x for x in ev if x["source"] == s and x["qtype"] == "first_error_step" and x["block"] == "headline"][0]["metrics"]
        q = [x for x in ev if x["source"] == s and x["qtype"] == "step_is_error" and x["block"] == "headline"][0]["metrics"]
        val[s] = {"hit1": f["hit1"][0], "auroc": q["auroc"][0]}
    res["val_V1_all_dev"] = val; print("VAL", val, flush=True)
res["leak_check"] = leak
json.dump(res, open(f"{ROOT}/results/phase2_step1.json", "w"), indent=1)
f3 = lambda x: f"{x[0]:.3f} [{x[1]:.2f}, {x[2]:.2f}]"
L = ["| variant | WW which-step | WW gated | WW const (train folds) | Pro which-step | Pro gated | Pro const (train folds) |", "|---|---|---|---|---|---|---|"]
for V in variants:
    a, b = res[V]["who_and_when"], res[V]["who_and_when_pro"]
    L.append(f"| {V} | {f3(a['which_step'])} | {f3(a['gated'])} | {a['const'][0]:.3f} | {f3(b['which_step'])} | {f3(b['gated'])} | {b['const'][0]:.3f} |")
L += ["| ref frozen A | .115 | .103 | .195 (step 2, dev) | .121 | .007 | .143 (step 3, dev) |", "| ref Jev | .230 | .230 | | .300 | .286 | |"]
txt = "# Phase 2 step 1: near-domain training, 5-fold task-grouped CV on OOD dev halves\n\n" + "\n".join(L) + "\n\n"
if "val_V1_all_dev" in res:
    txt += "In-domain val, V1 trained on all dev (A: APB .561 / AUROC .927; CTB .346 / .907):\n\n" + "\n".join(
        f"- {s}: first-error Hit@1 {v['hit1']:.3f}, step AUROC {v['auroc']:.3f}" for s, v in res["val_V1_all_dev"].items()) + "\n\n"
txt += "Grouping/leak check: " + json.dumps(leak) + "\n"
open(f"{ROOT}/results/phase2_step1.md", "w", encoding="utf8").write(txt); print(txt)
