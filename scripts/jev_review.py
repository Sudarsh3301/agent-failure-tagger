"""Extra v3-vs-Jev cuts from data on disk + the new timed Jev calls (scripts/jev_timed.py). Same setup and bootstrap as scripts/jev_v3_cmp.py (ft_ship_v3.py test-look code).
-> results/jev_review.json (numbers; the write-up is results/jev_review.md). Run from the WSL venv: python scripts/jev_review.py"""
import os, sys, json
D = os.path.dirname(os.path.abspath(__file__)); sys.argv = [sys.argv[0], "test"]
src = open(f"{D}/ft_ship_v3.py", encoding="utf8").read()
src = src.replace('assert os.path.exists(f"{FT}/tagger.joblib") and (MODE == "dry" or not os.path.exists(OUTJ)), "fit not run, or the test look was already taken"', "pass")
src = src.split("J = {\"mode\": MODE")[0]
__file__ = f"{D}/ft_ship_v3.py"; exec(compile(src, "ft_ship_v3_setup", "exec"))
ld = lambda p: {x["id"]: x for x in map(json.loads, open(f"{ROOT}/local/preds/{p}"))}
JEV = ld("jev_test.jsonl"); O = {}

def items(rows, P_):   # start_items (ft_ship_v3.py) + gold rank and n_steps; same tie order
    it = []
    for r in rows:
        m = r["_meta"]
        if m["qtype"] != "first_error_step" or m["answer"] == "none" or m["cut_gold"]: continue
        opts = [int(o) for o in r["questions"]["first_error_step"]["criteria"] if o != "none"]; g = int(m["answer"]); pr = P_[m["id"]]["probs"]; rk = sorted(opts, key=lambda k: -pr.get(str(k), 0)); s = rk[0]
        x = dict(id=m["id"], grp=f"{m['source']}|{m['group']}", n=m["n_steps"], hit1=float(s == g), top3=float(g in rk[:3]), start2=float(s <= g and g - s <= 2), read=float(g - s + 1 if s <= g else m["n_steps"]))
        for k in (2, 5): x[f"top{k}"] = float(g in rk[:k])
        it.append(x)
    return it
K = ("hit1", "top2", "top3", "top5", "start2", "read")
A = lambda it: {k: np.array([x[k] for x in it]) for k in K}
def cmp(a, b, keys=K):
    assert [x["id"] for x in a] == [x["id"] for x in b]; r = boot_means(np.array([x["grp"] for x in a]), {k: A(a)[k] for k in keys}, {k: A(b)[k] for k in keys})
    return dict(n=len(a), **r)

# ---- 1. in-domain Start here: per source, pooled, length bands
P3 = preds(art3, T_ind, ind); itv, itj = {}, {}
rows_j = [r for r in ind if r["_meta"]["id"] in JEV or r["_meta"]["qtype"] != "first_error_step"]
O["jev_missing_in_domain_fe_rows"] = sum(1 for r in ind if r["_meta"]["qtype"] == "first_error_step" and r["_meta"]["id"] not in JEV)
for s in SRC_IN:
    rs = [r for r in rows_j if r["_meta"]["source"] == s]; itv[s], itj[s] = items(rs, P3), items(rs, JEV); O[f"start/{NM[s]}"] = cmp(itv[s], itj[s])
pv, pj = itv[SRC_IN[0]] + itv[SRC_IN[1]], itj[SRC_IN[0]] + itj[SRC_IN[1]]; O["start/pooled APB+CTB"] = cmp(pv, pj)
for s_, (iv, ij) in {"CTB": (itv["codetracebench"], itj["codetracebench"]), "APB": (itv["agentprocessbench"], itj["agentprocessbench"]), "pooled": (pv, pj)}.items():
    ns = np.array([x["n"] for x in iv]); q = np.quantile(ns, [1 / 3, 2 / 3])
    for lab, sel in ((f"short (<= {q[0]:.0f} steps)", ns <= q[0]), (f"mid", (ns > q[0]) & (ns <= q[1])), (f"long (> {q[1]:.0f} steps)", ns > q[1])):
        ix = np.where(sel)[0]; O[f"band/{s_}/{lab}"] = cmp([iv[i] for i in ix], [ij[i] for i in ix], ("hit1", "top3", "read"))
print("start done", flush=True)
# ---- 2. step AUROC (step_is_error rows), v3 step probs vs Jev p_true
P3s = {p["id"]: p for p in TG.row_preds(art3, T_ind, LF, [r for r in ind if r["_meta"]["qtype"] == "step_is_error"])}
for gname in ("APB", "CTB", "pooled"):
    rs = [r for r in ind if r["_meta"]["qtype"] == "step_is_error" and (gname == "pooled" or NM[r["_meta"]["source"]] == gname)]
    miss = sum(r["_meta"]["id"] not in JEV for r in rs); rs = [r for r in rs if r["_meta"]["id"] in JEV]
    y = [bool(r["_meta"]["answer"]) for r in rs]; g = [f"{r['_meta']['source']}|{r['_meta']['group']}" for r in rs]
    a = [P3s[r["_meta"]["id"]]["p_true"] for r in rs]; b = [JEV[r["_meta"]["id"]]["p_true"] for r in rs]
    O[f"step_auroc/{gname}"] = dict(n=len(rs), pos=int(sum(y)), jev_missing=miss, out_of_window_v3=sum(abs(x - .5) < 1e-12 for x in a), v3=auc_ci(y, a, g), jev=auc_ci(y, b, g), diff=auc_diff_ci(y, a, b, g))
print("step auroc done", flush=True)
# ---- 3. old Who&When Pro test half (alfworld), which-step gate off; drop test traces whose task text is in the dev half (v3 trained on the dev half)
task = lambda r: r["state"].split("\n")[0][:300]
wo_all = [r for r in rt if r["_meta"]["source"] == "who_and_when_pro"]; dev_tasks = {task(r) for r in wo_all if split[r["_meta"]["trace_id"]] == "dev"}
wo = [r for r in wo_all if split[r["_meta"]["trace_id"]] == "test"]; O["wwp_old/dropped_task_in_dev"] = sum(task(r) in dev_tasks for r in wo); wo = [r for r in wo if task(r) not in dev_tasks]
FtD = Ft.get("feats", Ft) if isinstance(Ft, dict) and "feats" in Ft else Ft; have = [r for r in wo if r["_meta"]["trace_id"] in FtD]; O["wwp_old/no_features"] = len(wo) - len(have)
if have:
    Tw = ftT(Tall, sorted({r["_meta"]["trace_id"] for r in have}), FtD); have = [r for r in have if r["_meta"]["id"] in JEV]
    Pw = preds(art3, Tw, have, gate_off=True); O["start/old Who&When Pro test half"] = cmp(items(have, Pw), items(have, JEV))
# old Who&When test half with Top-2/5 too (same rows as jev_v3_cmp)
oj = [r for r in old if r["_meta"]["id"] in JEV]; O["start/old Who&When test half"] = cmp(items(oj, preds(art3, T_old, oj, gate_off=True)), items(oj, JEV))
print("old halves done", flush=True)
# ---- 4. new Who&When Pro test (wwp2_test minus exclusions), Jev called 21 Dec 2026 (local/preds/jev_wwp2_test.jsonl)
JW = ld("jev_wwp2_test.jsonl"); wrows = PF.rows_of("wwp2_test"); Zt = pickle.load(open(FW2T, "rb")); WFe = Zt["feats"]; excl = {x["trace_id"] for x in EXC["wwp2_test"]}
wr = [r for r in wrows if r["_meta"]["trace_id"] not in excl and r["_meta"]["qtype"] == "first_error_step" and r["_meta"]["answer"] != "none" and not r["_meta"]["cut_gold"] and int(r["_meta"]["answer"]) in WFe[r["_meta"]["trace_id"]][0]]
O["wwp2/jev_missing"] = sum(r["_meta"]["id"] not in JW for r in wr); wr = [r for r in wr if r["_meta"]["id"] in JW]
for r in wr: r["_meta"]["group"] = r["_meta"]["trace_id"]   # bootstrap by trace, as ft_ship_v3.py
TW = {t: {"ks": WFe[t][0], "X": np.asarray(WFe[t][1]).astype(np.float32)[None], "source": "who_and_when_pro"} for t in {r["_meta"]["trace_id"] for r in wr}}
iv, ij = items(wr, preds(art3, TW, wr, gate_off=True)), items(wr, JW); O["start/Who&When Pro (new test, pooled)"] = cmp(iv, ij)
for fw in sorted({r["_meta"]["subset"] for r in wr}):
    ix = [i for i, r in enumerate(wr) if r["_meta"]["subset"] == fw]; O[f"wwp2_fw/{fw}"] = cmp([iv[i] for i in ix], [ij[i] for i in ix], ("hit1", "top3"))
print("wwp2 done", flush=True)
# ---- 5. Jev usage: saved run tokens; new sequential timed sample latency; agreement of re-called predictions with the saved ones
U = [json.loads(l) for l in open(f"{ROOT}/local/preds/jev_test.usage.jsonl")]; tok = {}
for u in U: tok[u["trace"]] = tok.get(u["trace"], 0) + u["input_tokens"] + u["output_tokens"]
tv = np.array(list(tok.values())); O["jev_saved_tokens_per_trace"] = dict(n_traces=len(tv), mean=float(tv.mean()), median=float(np.median(tv)), p90=float(np.percentile(tv, 90)), total=int(tv.sum()))
UT = [json.loads(l) for l in open(f"{ROOT}/local/preds/jev_timed_indomain.usage.jsonl")]; lat, tk = {}, {}
for u in UT: lat[u["trace"]] = lat.get(u["trace"], 0) + u["latency_s"]; tk[u["trace"]] = tk.get(u["trace"], 0) + u["input_tokens"] + u["output_tokens"]
lv = np.array(list(lat.values())); O["jev_timed_sequential"] = dict(n_traces=len(lv), n_requests=len(UT), p50_s=float(np.median(lv)), p90_s=float(np.percentile(lv, 90)), mean_s=float(lv.mean()), traces_per_s_sequential=float(len(lv) / lv.sum()), tokens_per_trace_mean=float(np.mean(list(tk.values()))))
UW = [json.loads(l) for l in open(f"{ROOT}/local/preds/jev_wwp2_test.usage.jsonl")]; O["jev_wwp2_calls"] = dict(n_requests=len(UW), input_tokens=int(sum(u["input_tokens"] for u in UW)), output_tokens=int(sum(u["output_tokens"] for u in UW)), latency_p50_s_8_workers=float(np.median([u["latency_s"] for u in UW])))
JT = ld("jev_timed_indomain.jsonl"); ag = [(max((k for k in JT[i]["probs"] if k != "none"), key=lambda k: JT[i]["probs"][k]), max((k for k in JEV[i]["probs"] if k != "none"), key=lambda k: JEV[i]["probs"][k])) for i in JT if "probs" in JT[i] and i in JEV]
sd = [abs(JT[i]["p_true"] - JEV[i]["p_true"]) for i in JT if "p_true" in JT[i] and i in JEV]
O["jev_rerun_consistency"] = dict(n_fe=len(ag), argmax_step_agree=float(np.mean([a == b for a, b in ag])), n_step=len(sd), step_p_mean_absdiff=float(np.mean(sd)))
json.dump(O, open(f"{ROOT}/results/jev_review.json", "w"), indent=1, default=float)
f3 = lambda v: f"{v[0]:.3f} [{v[1]:.3f}, {v[2]:.3f}]"; fd = lambda v: f"{v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]"
for k, v in O.items():
    if isinstance(v, dict) and "n" in v and any(isinstance(v.get(m), dict) for m in K):
        print(k, "n", v["n"], " | ".join(f"{m}: v3 {v[m]['a'][0]:.3f} jev {v[m]['b'][0]:.3f} d {fd(v[m]['diff'])}" for m in K if m in v))
    elif isinstance(v, dict) and "diff" in v: print(k, "n", v["n"], "pos", v["pos"], "miss", v["jev_missing"], "oow", v["out_of_window_v3"], "v3", f3(v["v3"]), "jev", f3(v["jev"]), "d", fd(v["diff"]))
    else: print(k, v)
