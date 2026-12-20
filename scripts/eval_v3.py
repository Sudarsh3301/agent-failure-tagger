"""P1 evaluation rebuild: Flag vs Start-here metrics, current recipe (fine-tuned + frozen features) vs baselines. CPU. -> results/eval_v3.{md,json}
Never reads in-domain test, wwp2_test, t2_test. Who&W = dev fold 0 (trained on folds 1-4)."""
import os, sys, json, re, pickle, collections
sys.argv = sys.argv[:1]
D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, D)
exec(compile(open(f"{D}/probe_p2.py", encoding="utf8").read().split("res = {}")[0], "probe_p2_setup", "exec"))  # PF E ROOT REPS Ttr Tdev tids okt fold states rv
from sklearn.metrics import roc_auc_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import pandas as pd
from baselines import parse_steps
OUT = {}
SRC = {"agentprocessbench": "APB", "codetracebench": "CTB"}
KW = re.compile(r"error|fail|exception|not found|invalid|traceback|denied|cannot", re.I)
BANDS = [("<=25", 0, 25), ("26-47", 26, 47), ("48+", 48, 10**9)]
# ---------- data
Tva = PF.ld("val")["traces"]; layers = PF.ld("train")["layers"]
FEv = [r for r in rv if r["_meta"]["qtype"] == "first_error_step"]
trn_dev = [t for t in tids if t in okt and fold[t] != 0]; f0 = [t for t in tids if t in okt and fold[t] == 0]
opts_of = lambda r: [int(o) for o in r["questions"]["first_error_step"]["criteria"] if o != "none"]
# ---------- models
F = pickle.load(open(os.path.expanduser("~/afm/runs/ft_full_s0/feats_last_cap8192.pkl"), "rb"))["feats"]
ftT = lambda T, ids: {t: {**T[t], "ks": F[t][0], "X": F[t][1].astype(np.float16)[None]} for t in ids}
def build(ft):
    if ft: T = ftT(Ttr, list(Ttr)); Td = ftT(Tdev, trn_dev + f0); Tv = ftT(Tva, list(Tva)); lay = [12]
    else: T = dict(Ttr); Td = {t: Tdev[t] for t in trn_dev + f0}; Tv = Tva; lay = layers
    st = dict(states)
    for t in trn_dev:
        T[t] = Td[t]
        for i in range(REPS - 1): T[f"{t}#r{i}"] = Td[t]; st[f"{t}#r{i}"] = states[t]
    pred = PF.fit(T, lay, st, C=0.3, CG=0.003, wh=0.05)
    pv = {p["id"]: p["probs"] for p in pred(Tv, FEv)}
    f0rows = [{"_meta": {"id": f"f0/{t}", "trace_id": t, "qtype": "first_error_step"}, "questions": {"q": {"criteria": [str(k) for k in Td[t]["ks"]] + ["none"]}}} for t in f0]
    p0 = {r["_meta"]["trace_id"]: p["probs"] for r, p in zip(f0rows, pred({t: Td[t] for t in f0}, f0rows, gate_off=True))}
    return pv, p0
models = {}
for name, ft in (("model (fine-tuned feats)", True), ("model (frozen feats)", False)):
    models[name] = build(ft); print("fit", name, flush=True)
# ---------- items
meta_n = {}
for s in ("train", "val", "test"):
    for r in PF.rows_of(s): meta_n[r["_meta"]["trace_id"]] = r["_meta"]["n_steps"]
def mk(group, t, opts, gold, n, state, se, probs):
    ranked = None
    if probs: ranked = sorted(opts, key=lambda k: -probs.get(str(k), 0))
    return dict(group=group, t=t, opts=opts, gold=gold, n=n, state=state, se=se, ranked=ranked)
items = []   # model-agnostic; ranked per model added later
vitems = []
for r in FEv:
    m = r["_meta"]
    if m["answer"] == "none" or m["cut_gold"]: continue
    vitems.append(dict(group=SRC[m["source"]] + " val", t=m["trace_id"], id=m["id"], opts=opts_of(r), gold=int(m["answer"]), n=m["n_steps"], state=r["state"], se=Tva[m["trace_id"]]["se"]))
witems = [dict(group="W&W fold0", t=t, id=t, opts=list(Tdev[t]["ks"]), gold=int(Tdev[t]["fe"]), n=len(Tdev[t]["ks"]), state=states[t], se=None) for t in f0]
ITEMS = vitems + witems
# ---------- baselines (start predictors)
def best_const(gl):   # gl: [(gold, n)] -> k maximising Start@2
    return max(range(1, 61), key=lambda k: np.mean([(min(k, n) <= g and g - min(k, n) <= 2) for g, n in gl]))
cg = collections.defaultdict(list)
for t, x in Ttr.items():
    if x["fe"] not in (None, "none"): cg[SRC[x["source"]] + " val"].append((int(x["fe"]), meta_n.get(t, len(x["ks"]))))
cg["W&W fold0"] = [(int(Tdev[t]["fe"]), len(Tdev[t]["ks"])) for t in trn_dev]
CONST = {g: best_const(v) for g, v in cg.items()}; OUT["best_const"] = CONST
def kw_start(it):
    ps = parse_steps(it["state"])
    for k in it["opts"]:
        if k in ps and KW.search(ps[k][0] + " " + ps[k][1]): return k
    return it["opts"][-1]
BASE = {"first step": lambda it: it["opts"][0], "last step": lambda it: it["opts"][-1], "middle step": lambda it: it["opts"][len(it["opts"]) // 2],
        "best constant": lambda it: min(it["opts"], key=lambda k: abs(k - min(CONST[it["group"]], it["opts"][-1])) if False else abs(k - CONST[it["group"]])) if CONST[it["group"]] <= it["opts"][-1] else it["opts"][-1],
        "keyword rule": kw_start}
def metrics(rows):  # rows: list of (it, start, ranked)
    if not rows: return {}
    o = dict(n=len(rows)); g = lambda it: it["gold"]
    o["hit1"] = np.mean([s == it["gold"] for it, s, _ in rows]); o["start2"] = np.mean([s <= it["gold"] and it["gold"] - s <= 2 for it, s, _ in rows])
    o["top3"] = np.mean([it["gold"] in rk[:3] for it, s, rk in rows]) if rows[0][2] else None
    ae = [it["se"].get(s) for it, s, _ in rows if it["se"] is not None and s in it["se"]]
    o["anyerr"] = float(np.mean([bool(a) for a in ae])) if ae and all(it["se"] is not None for it, _, _ in rows) else None
    o["anyerr_cov"] = len(ae) / len(rows) if o["anyerr"] is not None else None
    o["read"] = np.mean([it["gold"] - s + 1 if s <= it["gold"] else it["n"] for it, s, _ in rows]); return {k: (None if v is None else float(v)) for k, v in o.items()}
def rows_for(method, group=None, band=None):
    out = []
    for it in ITEMS:
        if group and it["group"] != group and not (group == "val" and it["group"].endswith("val")): continue
        if band and not (band[1] <= it["n"] <= band[2]): continue
        if method in BASE: s, rk = BASE[method](it), None
        else:
            pr = models[method][0][it["id"]] if it["group"].endswith("val") else models[method][1][it["t"]]
            rk = sorted(it["opts"], key=lambda k: -pr.get(str(k), 0)); s = rk[0]
        out.append((it, s, rk))
    return out
METHODS = ["model (fine-tuned feats)", "model (frozen feats)"] + list(BASE)
GROUPS = ["APB val", "CTB val", "W&W fold0"]
RES = {m: {g: metrics(rows_for(m, g)) for g in GROUPS} for m in METHODS}
BAND = {m: {g: {b[0]: metrics(rows_for(m, g, b)) for b in BANDS} for g in ("val", "W&W fold0")} for m in METHODS}
OUT["start"] = RES; OUT["bands"] = BAND
# ---------- Flag
rawf = {}
for s in ("bfcl", "gaia_dev", "hotpotqa", "tau2"):
    for l in open(f"{ROOT}/local/data/AgentProcessBench/{s}/test.jsonl", encoding="utf8"):
        j = json.loads(l); rawf[f"apb/{s}/{j['query_index']}/{j['sample_index']}"] = int(j["final_label"])
man = pd.read_parquet(f"{ROOT}/local/data/CodeTraceBench/bench_manifest.full.parquet"); ctbf = {"ctb/" + a: (not bool(b)) for a, b in zip(man.traj_id, man.solved)}
def fail(t):
    if t.startswith("apb/"): v = rawf.get(t); return None if v is None or v == 0 else v == -1   # ponytail: label 0 (neutral) excluded
    return ctbf.get(t)
hasr = lambda T, t: None if T[t]["fe"] is None else T[t]["fe"] != "none"
lastxt = lambda t: " ".join(" ".join(parse_steps(states[t])[k]) for k in sorted(parse_steps(states[t]))[-2:])
nsteps = lambda t: meta_n[t]
vt = [t for t in Tva if Tva[t]["fe"] is not None]; trt = [t for t in Ttr if Ttr[t]["fe"] is not None]
vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=50000, sublinear_tf=True).fit([lastxt(t) for t in trt])
def tfidf_scores(lab):
    tt = [t for t in trt if lab(Ttr, t) is not None]; m = LogisticRegression(C=1, max_iter=300).fit(vec.transform([lastxt(t) for t in tt]), [bool(lab(Ttr, t)) for t in tt])
    return {t: float(m.decision_function(vec.transform([lastxt(t)]))[0]) for t in vt}
labs = {"has labelled error": hasr, "run failed": lambda T, t: fail(t)}
fm = {name: {t: 1 - models[name][0][f"{t}/first_error_step"]["none"] for t in vt} for name in METHODS[:2]}
FL = {}
for ln, lab in labs.items():
    sc = dict(fm); sc["n steps"] = {t: float(nsteps(t)) for t in vt}; sc["TF-IDF last-2 steps LR"] = tfidf_scores(lab)
    for sname, sc_ in sc.items():
        for g in ("APB", "CTB", "pooled"):
            ts = [t for t in vt if lab(Tva, t) is not None and (g == "pooled" or Tva[t]["source"] == {v: k for k, v in SRC.items()}[g])]
            y = [bool(lab(Tva, t)) for t in ts]
            FL.setdefault(ln, {}).setdefault(sname, {})[g] = (float(roc_auc_score(y, [sc_[t] for t in ts])) if len(set(y)) == 2 else None, len(ts), int(sum(y)))
OUT["flag"] = FL
# ---------- Who&W Pro rule table
def wrows(s): return [r for r in PF.rows_of(s) if r["_meta"]["qtype"] == "first_error_step" and r["_meta"]["answer"] != "none" and not r["_meta"]["cut_gold"]]
def wit(r):
    return dict(t=r["_meta"]["trace_id"], fw=r["_meta"]["subset"], opts=opts_of(r), gold=int(r["_meta"]["answer"]), n=r["_meta"]["n_steps"], state=r["state"])
wtr, wdv = [wit(r) for r in wrows("wwp2_train")], [wit(r) for r in wrows("wwp2_dev")]
def short(it):
    ps = parse_steps(it["state"]); c = [k for k in it["opts"] if k in ps]
    return min(c, key=lambda k: len(ps[k][0]) + len(ps[k][1])) if c else it["opts"][-1]
def rule(name, it, K=None):
    return {"first": lambda: it["opts"][0], "last": lambda: it["opts"][-1], "shortest": lambda: short(it), "const": lambda: min(K, it["opts"][-1])}[name]()
WW = {}
for fw in sorted({i["fw"] for i in wtr}):
    a, b = [i for i in wtr if i["fw"] == fw], [i for i in wdv if i["fw"] == fw]
    K = max(range(1, 61), key=lambda k: np.mean([rule("const", i, k) == i["gold"] for i in a])); cand = {}
    for nm in ("first", "last", "shortest", "const"): cand[nm] = np.mean([rule(nm, i, K) == i["gold"] for i in a])
    best = max(cand, key=cand.get); h = lambda i: rule(best, i, K)
    WW[fw] = dict(rule=best + (f"={K}" if best == "const" else ""), train_hit1=float(cand[best]), n_train=len(a), n_dev=len(b),
                  dev_hit1=float(np.mean([h(i) == i["gold"] for i in b])) if b else None, dev_start2=float(np.mean([h(i) <= i["gold"] and i["gold"] - h(i) <= 2 for i in b])) if b else None)
tot = sum(v["n_dev"] for v in WW.values()); WW["ALL (dev-weighted)"] = dict(rule="-", n_dev=tot, n_train=sum(v["n_train"] for k, v in WW.items() if k != "ALL (dev-weighted)"),
    dev_hit1=sum(v["dev_hit1"] * v["n_dev"] for v in WW.values() if v["dev_hit1"] is not None) / tot, dev_start2=sum(v["dev_start2"] * v["n_dev"] for v in WW.values() if v["dev_start2"] is not None) / tot, train_hit1=None)
OUT["wwp_rules"] = WW
json.dump(OUT, open(f"{ROOT}/results/eval_v3.json", "w"), indent=1, default=float)
# ---------- markdown
f = lambda x: "-" if x is None else f"{x:.3f}"
L = ["# eval_v3: P1 evaluation rebuild (scripts/eval_v3.py)", "", "Start here = argmax over steps (never 'none'), error traces only (gold != none, not cut_gold). Val and Who&W fold 0 only; no test split read. Models: head recipe C=.3 CG=.003 wh=.05, train + Who&W dev folds 1-4 x7. Best constant step fitted per source: " + json.dumps(CONST) + ".", "",
     "## Start here", "", "| source | method | n | Hit@1 | Top-3 | Start@2 | AnyErr@1 | steps read |", "|---|---|---|---|---|---|---|---|"]
for g in GROUPS:
    for m in METHODS:
        x = RES[m][g]; L.append(f"| {g} | {m} | {x['n']} | {f(x['hit1'])} | {f(x['top3'])} | {f(x['start2'])} | {f(x['anyerr'])} | {x['read']:.1f} |")
L += ["", "## Start@2 / Hit@1 by length band (n_steps)", ""]
for g in ("val", "W&W fold0"):
    L += [f"**{g}{' (APB+CTB pooled)' if g == 'val' else ''}**", "", "| method | " + " | ".join(f"{b[0]} (n={BAND[METHODS[0]][g][b[0]].get('n', 0)})" for b in BANDS) + " |", "|---|---|---|---|"]
    for m in METHODS: L.append(f"| {m} | " + " | ".join(f"{f(BAND[m][g][b[0]].get('start2'))} / {f(BAND[m][g][b[0]].get('hit1'))}" for b in BANDS) + " |")
    L.append("")
L += ["## Flag AUROC (in-domain val, all traces)", "", "run failed: APB final_label == -1 (label 0 excluded), CTB not solved. n = traces (positives).", ""]
for ln in FL:
    L += [f"**label: {ln}**", "", "| score | APB | CTB | pooled |", "|---|---|---|---|"]
    for s, v in FL[ln].items(): L.append(f"| {s} | " + " | ".join(f"{f(v[g][0])} (n={v[g][1]}, +{v[g][2]})" for g in ("APB", "CTB", "pooled")) + " |")
    L.append("")
L += ["## Who&W Pro rule table (best train-fitted rule by train Hit@1; scored on wwp2_dev)", "", "| framework | rule | n train | n dev | train Hit@1 | dev Hit@1 | dev Start@2 |", "|---|---|---|---|---|---|---|"]
for k, v in WW.items(): L.append(f"| {k} | {v['rule']} | {v['n_train']} | {v['n_dev']} | {f(v['train_hit1'])} | {f(v['dev_hit1'])} | {f(v['dev_start2'])} |")
open(f"{ROOT}/results/eval_v3.md", "w", encoding="utf8").write("\n".join(L) + "\n"); print("\n".join(L))
