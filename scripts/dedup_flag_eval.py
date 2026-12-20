"""dedup_flag_eval: 4 CPU-only checks (duplicate exclusion, text baseline, Flag stack, rule override). -> results/dedup_flag_eval.{md,json}, local/rows/wwp2_exclude.json
Scores wwp2_dev, in-domain val, fold 0 only. wwp2_test / test / t2_test are read for trace id + task/step text (duplicate list) and never scored."""
import os, sys, json, re, time, collections
D = os.path.dirname(os.path.abspath(__file__)); sys.argv = sys.argv[:1]
S = open(f"{D}/p2_wwp.py", encoding="utf8").read()
exec(compile(S.split("WS = [int")[0], "p2_wwp_setup", "exec"))   # prep head_sk Ttr_f Td_f Tv_f WT WD EV RB BAR failed Tva trn_dev f0 ...
from sklearn.model_selection import GroupKFold
T0 = time.time(); OUT = {}; MD = []
f3 = lambda x: "-" if x is None else f"{x:.3f}"
def ci(a, b, n=2000, seed=0):  # paired bootstrap of mean(a-b) by trace -> [mean, lo, hi]
    d = np.asarray(a, float) - np.asarray(b, float); R_ = np.random.default_rng(seed).integers(0, len(d), (n, len(d))); m = d[R_].mean(1)
    return [float(d.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]
fc = lambda c: f"{c[0]:+.3f} [{c[1]:+.3f}, {c[2]:+.3f}]"
# ======================= Part 1: duplicate exclusion list
task_ = lambda s: " ".join(s[:(s.find("\n[1]") if "\n[1]" in s else len(s))].split())
body = lambda s: " ".join(s[s.find("\n[1]"):].split()) if "\n[1]" in s else ""
Wd = lambda s: set(re.findall(r"[a-z]+ ?\d*", s.lower()))
oldd = {t: (task_(states[t]), Wd(body(states[t])), len(parse_steps(states[t]))) for t in states if t.startswith("wwp/")}
def half(t): return ("dev_fold0" if fold[t] == 0 else "dev_trained_folds1-4") if t in okt else "dev_not_trainable" if t in Tdev else "old_test_half"
EXC = {"n_old_pro_traces": len(oldd)}
for s in ("wwp2_dev", "wwp2_test"):
    seen, L_, tot = set(), [], 0
    for r in PF.rows_of(s):
        m = r["_meta"]; t = m["trace_id"]
        if t in seen: continue
        seen.add(t)
        if m["subset"] != "alfagent": continue
        tot += 1; tk = task_(r["state"]); w = Wd(body(r["state"])); n = len(parse_steps(r["state"]))
        cs = [(len(w & o[1]) / max(1, len(w | o[1])), ot) for ot, o in oldd.items() if o[0] == tk]
        if not cs: continue
        j, ot = max(cs)
        if j < .9: continue
        L_.append(dict(trace_id=t, framework="alfagent", match_old_id=ot, old_half=half(ot), jaccard=round(j, 3), same_n_steps=bool(oldd[ot][2] == n),
                       reason=f"same task text + step-text word Jaccard {j:.2f} >= .9 with old Who&When Pro trace {ot} ({half(ot)})"))
    EXC[s] = L_; EXC[s + "_alfagent_total"] = tot
EXC["counts"] = {s: dict(alfagent_total=EXC[s + "_alfagent_total"], excluded_any_old=len(EXC[s]), by_old_half=dict(collections.Counter(x["old_half"] for x in EXC[s])),
                 matched_old_dev_half_only=sum(x["old_half"].startswith("dev") for x in EXC[s])) for s in ("wwp2_dev", "wwp2_test")}
json.dump(EXC, open(f"{ROOT}/local/rows/wwp2_exclude.json", "w"), indent=1); print("exclusion", json.dumps(EXC["counts"]), flush=True)
EXD = {x["trace_id"] for x in EXC["wwp2_dev"]}
OUT["exclusion"] = EXC["counts"]
# --- score w=1 (and w=0 for fold 0) per trace
def pick(dist, t, opts, g=1 - 1e-4):
    dd = dict(zip(EV[t]["ks"], dist(t))); return sorted(opts, key=lambda k: -max(g * float(dd.get(k, 0)), 1e-6))[0]
ok2 = lambda s, g: (float(s == g), float(s <= g and g - s <= 2))
PREP[1] = prep(1); dist1 = head_sk(PREP[1]); PREP[0] = prep(0); dist0 = head_sk(PREP[0]); print("heads fit", time.time() - T0, flush=True)
M1 = {it["t"]: ok2(pick(dist1, it["t"], it["opts"]), it["gold"]) for it in WD}
def short(t, opts):
    ps = parse_steps(states[t]); c = [k for k in opts if k in ps]; return min(c, key=lambda k: len(ps[k][0]) + len(ps[k][1])) if c else opts[-1]
def rule_pick(rs, t, opts):
    if rs == "first": return opts[0]
    if rs == "last": return opts[-1]
    if rs == "shortest": return short(t, opts)
    return min(int(rs.split("=")[1]), opts[-1])
RU = {it["t"]: ok2(rule_pick(RB[it["fw"]]["rule"], it["t"], it["opts"]), it["gold"]) for it in WD}
WDC = [it for it in WD if it["t"] not in EXD]
def agg(Mx, items): return dict(n=len(items), hit1=float(np.mean([Mx[i["t"]][0] for i in items])), start2=float(np.mean([Mx[i["t"]][1] for i in items])))
fws = sorted({i["fw"] for i in WD})
# --- part 3 baseline: tf-idf step text + pos/len + framework one-hot, wwp2_train -> wwp2_dev
from sklearn.preprocessing import StandardScaler as SS
def ldb(s):
    out = []
    for r in PF.rows_of(s):
        m = r["_meta"]
        if m["qtype"] != "first_error_step" or m["answer"] == "none" or m["cut_gold"]: continue
        out.append(dict(t=m["trace_id"], fw=m["subset"], opts=[int(o) for o in r["questions"]["first_error_step"]["criteria"] if o != "none"], gold=int(m["answer"]), ps=parse_steps(r["state"]), n=m["n_steps"]))
    return out
def pf(it):
    ks = it["opts"]; n = len(ks); Ln = np.array([len(it["ps"].get(k, ("", ""))[0]) + len(it["ps"].get(k, ("", ""))[1]) for k in ks], float); rk = Ln.argsort().argsort() / max(n - 1, 1); med = np.median(Ln) + 1
    return np.array([[i / max(n - 1, 1), min(i, 30), np.log1p(n), i == 0, i == n - 1, np.log1p(Ln[i]), rk[i], Ln[i] / med, Ln[i] == Ln.min(), Ln[i] < 400] for i in range(n)], float)
btr, bdv = ldb("wwp2_train"), ldb("wwp2_dev"); FW = sorted({x["fw"] for x in btr})
btx = lambda x, k: x["ps"].get(k, ("", ""))[0] + " || " + x["ps"].get(k, ("", ""))[1]
bvec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=50000, sublinear_tf=True).fit([btx(x, k) for x in btr for k in x["opts"]])
Mp = lambda x: np.hstack([pf(x), np.tile(np.eye(len(FW))[FW.index(x["fw"])], (len(x["opts"]), 1))])
bsc = SS().fit(np.vstack([Mp(x) for x in btr]))
bmk = lambda xs: sp.hstack([bvec.transform([btx(x, k) for x in xs for k in x["opts"]]), sp.csr_matrix(bsc.transform(np.vstack([Mp(x) for x in xs])))]).tocsr()
bm = LogisticRegression(C=1, max_iter=3000).fit(bmk(btr), np.concatenate([[k == x["gold"] for k in x["opts"]] for x in btr]))
TFM = {}
for x in bdv:
    p = bm.decision_function(bmk([x])); TFM[x["t"]] = ok2(x["opts"][int(np.argmax(p))], x["gold"])
assert set(TFM) == set(M1), (len(TFM), len(M1))
print("tfidf baseline done", time.time() - T0, flush=True)
# ---- Part 1/3 tables
def tab(items, label):
    rows = [f"| {label} | n | rule bar Hit@1 / Start@2 | w=1 Hit@1 / Start@2 | TF-IDF baseline Hit@1 / Start@2 | w=1 - rule Start@2 | w=1 - TF-IDF Start@2 |", "|---|---|---|---|---|---|---|"]; J = {}
    for fw in fws + ["ALL (pooled)"]:
        its = [i for i in items if fw == "ALL (pooled)" or i["fw"] == fw]
        if not its: continue
        a, b, c = agg(RU, its), agg(M1, its), agg(TFM, its); J[fw] = dict(rule=a, model=b, tfidf=c)
        rows.append(f"| {fw} | {a['n']} | {a['hit1']:.3f} / {a['start2']:.3f} | {b['hit1']:.3f} / {b['start2']:.3f} | {c['hit1']:.3f} / {c['start2']:.3f} | {b['start2'] - a['start2']:+.3f} | {b['start2'] - c['start2']:+.3f} |")
    return rows, J
rA, JA = tab(WD, "framework (full dev, as shipped in p2)"); rC, JC = tab(WDC, "framework (de-duplicated dev)")
cl = lambda Mx, k: [Mx[i["t"]][k] for i in WDC]
OUT["fix1_3"] = dict(full=JA, dedup=JC, ci_model_minus_tfidf={k: ci(cl(M1, j), cl(TFM, j)) for j, k in enumerate(("hit1", "start2"))}, ci_model_minus_rule={k: ci(cl(M1, j), cl(RU, j)) for j, k in enumerate(("hit1", "start2"))})
OUT["fix1_3"]["ci_tfidf_minus_rule"] = {k: ci(cl(TFM, j), cl(RU, j)) for j, k in enumerate(("hit1", "start2"))}
# ---- fold 0 split
def f0eval(dist):
    r = {}
    for nm, src in (("all", None), ("Who&When", "who_and_when"), ("old Pro alfworld", "who_and_when_pro")):
        ts = [t for t in f0 if src is None or Tdev[t]["source"] == src]; v = [ok2(pick(dist, t, list(Td_f[t]["ks"]), 1 - 1e-4), int(Tdev[t]["fe"])) for t in ts]
        r[nm] = dict(n=len(ts), hit1=float(np.mean([a for a, _ in v])), start2=float(np.mean([b for _, b in v])))
    return r
F0 = {"w=0": f0eval(dist0), "w=1": f0eval(dist1)}; OUT["fold0"] = F0
# ======================= Part 4: override
tr_items = [x for x in btr if x["t"] in WT]
grp = [WT[x["t"]]["group"] for x in tr_items]; held_of = {}
for k, (_, te) in enumerate(GroupKFold(5).split(tr_items, groups=grp)):
    for i in te: held_of[tr_items[i]["t"]] = k
for t in wtrain: EV[t] = WT[t]
OOF = {}
for k in range(5):
    held = {t for t, f in held_of.items() if f == k}; Q = Prep(); Q.__dict__.update(PREP[1].__dict__); Q.ents = [e for e in PREP[1].ents if e[1] not in held]
    dq = head_sk(Q)
    for x in tr_items:
        if x["t"] in held: OOF[x["t"]] = ok2(pick(dq, x["t"], x["opts"]), x["gold"])
    print("oof fold", k, time.time() - T0, flush=True)
TRU = {x["t"]: ok2(rule_pick(RB[x["fw"]]["rule"], x["t"], x["opts"]), x["gold"]) for x in tr_items}
OV = {}; rows4 = ["| framework | rule | n train | OOF model Hit@1 / Start@2 | rule Hit@1 / Start@2 | rule - model Start@2 [95% CI] | override? |", "|---|---|---|---|---|---|---|"]
for fw in sorted({x["fw"] for x in tr_items}):
    its = [x for x in tr_items if x["fw"] == fw]; a, b = agg(OOF, its), agg(TRU, its); d = ci([TRU[x["t"]][1] for x in its], [OOF[x["t"]][1] for x in its])
    ov = b["start2"] > a["start2"] and b["hit1"] >= a["hit1"]; OV[fw] = dict(n=len(its), model=a, rule=b, diff_start2=d, override=bool(ov))
    rows4.append(f"| {fw} | {RB[fw]['rule']} | {len(its)} | {a['hit1']:.3f} / {a['start2']:.3f} | {b['hit1']:.3f} / {b['start2']:.3f} | {fc(d)} | {'**yes**' if ov else 'no'} |")
OUT["fix4_train"] = OV; ovfw = [fw for fw in ("macnet", "metagpt") if OV[fw]["override"]]
rows4d = ["| policy | n | Hit@1 | Start@2 | Start@2 delta vs w=1 [95% CI] | Hit@1 delta vs w=1 [95% CI] |", "|---|---|---|---|---|---|"]; DV = {}
for nm, fl in (("w=1 (no override)", []), ("override macnet", ["macnet"]), ("override metagpt", ["metagpt"]), ("override macnet+metagpt", ["macnet", "metagpt"]), (f"train-selected override {ovfw}", ovfw)):
    P_ = {i["t"]: (RU[i["t"]] if i["fw"] in fl else M1[i["t"]]) for i in WDC}; a = agg(P_, WDC)
    DV[nm] = dict(**a, d_start2=ci(cl(P_, 1), cl(M1, 1)), d_hit1=ci(cl(P_, 0), cl(M1, 0)))
    rows4d.append(f"| {nm} | {a['n']} | {a['hit1']:.3f} | {a['start2']:.3f} | {fc(DV[nm]['d_start2'])} | {fc(DV[nm]['d_hit1'])} |")
OUT["fix4_dev"] = DV; OUT["fix4_selected"] = ovfw
# ======================= Part 2: flag stack on the exact w=1 gate
mean_of = lambda T, t: T[t]["X"][0].astype(np.float32).mean(0)
trm = [t for t in Ttr if Ttr[t]["fe"] is not None]; vt = [t for t in Tva if Tva[t]["fe"] is not None]
lbl = lambda T, t: PF.P.gold_fe(T[t]) is not None
Xtr = np.stack([mean_of(Ttr_f, t) for t in trm]); ytr = np.array([lbl(Ttr_f, t) for t in trm])
Xd = np.stack([mean_of(Td_f, t) for t in trn_dev]); yd = np.array([lbl(Td_f, t) for t in trn_dev])
Xw = np.stack([mean_of(WT, t) for t in wtrain]); yw = np.array([lbl(WT, t) for t in wtrain])
def gate_fit(blocks):  # rows replicated like prep(); scaler and LR both see the replicated rows
    X = np.vstack([np.repeat(x, r, 0) for x, y, r in blocks]); y = np.concatenate([np.repeat(y_, r) for x, y_, r in blocks]); sc_ = StandardScaler().fit(X)
    m = LogisticRegression(C=CG, max_iter=300).fit(sc_.transform(X), y); return lambda Z: m.decision_function(sc_.transform(Z))
Xv = np.stack([mean_of(Tv_f, t) for t in vt])
grpf = [states[t].split("\n")[0][:300] for t in trm]; fid = np.zeros(len(trm), int)
for k, (_, te) in enumerate(GroupKFold(5).split(Xtr, ytr, grpf)): fid[te] = k
def gates(w):
    bl = lambda tr: [(Xtr[tr], ytr[tr], 1), (Xd, yd, REPS)] + ([(Xw, yw, w)] if w > 0 else [])
    full = gate_fit(bl(np.ones(len(trm), bool))); oof = np.zeros(len(trm))
    for k in range(5): oof[fid == k] = gate_fit(bl(fid != k))(Xtr[fid == k])
    return dict(zip(vt, full(Xv))), dict(zip(trm, oof))
gv1, go1 = gates(1)
chk = max(abs(1 / (1 + np.exp(-gv1[t])) - PREP[1].gate(t)) for t in vt); print("gate reimpl vs shipped w=1 gate max diff", chk, flush=True)
meta_n = {}
for s in ("train", "val"):
    for r in PF.rows_of(s): meta_n[r["_meta"]["trace_id"]] = r["_meta"]["n_steps"]
lastxt = lambda t: " ".join(" ".join(parse_steps(states[t])[k]) for k in sorted(parse_steps(states[t]))[-2:])
vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=50000, sublinear_tf=True).fit([lastxt(t) for t in trm])
hasr = lambda T, t: None if T[t]["fe"] is None else T[t]["fe"] != "none"
labs = {"has-error": hasr, "run-failed": lambda T, t: failed(t)}
def tf_fit_pred(lab, tr_ids, te_ids):
    tt = [t for t in tr_ids if lab(Ttr, t) is not None]; m = LogisticRegression(C=1, max_iter=300).fit(vec.transform([lastxt(t) for t in tt]), [bool(lab(Ttr, t)) for t in tt]); return m.decision_function(vec.transform([lastxt(t) for t in te_ids]))
TF = {}
for nm, lab in labs.items():
    oof = np.zeros(len(trm))
    for k in range(5): oof[fid == k] = tf_fit_pred(lab, [t for t, f in zip(trm, fid) if f != k], [t for t, f in zip(trm, fid) if f == k])
    TF[nm] = dict(val=dict(zip(vt, tf_fit_pred(lab, trm, vt))), oof=dict(zip(trm, oof)))
SRCI = lambda T, t: int(T[t]["source"] == "codetracebench")
def stack(lab, gv_, go_):   # pooled LR on [gate logit, tfidf(run-failed) logit, log n_steps, CTB one-hot]; OOF train inputs
    feat = lambda g, tf, T, t: [g[t], tf[t], np.log(meta_n[t]), SRCI(T, t)]; a = [t for t in trm if lab(Ttr, t) is not None]
    Xa = np.array([feat(go_, TF["run-failed"]["oof"], Ttr, t) for t in a]); sc_ = StandardScaler().fit(Xa); m = LogisticRegression(C=1, max_iter=500).fit(sc_.transform(Xa), [bool(lab(Ttr, t)) for t in a])
    return dict(zip(vt, m.decision_function(sc_.transform(np.array([feat(gv_, TF["run-failed"]["val"], Tva, t) for t in vt])))))
SRCV = {"APB": "agentprocessbench", "CTB": "codetracebench"}
def ids_of(lab, g): return [t for t in vt if lab(Tva, t) is not None and (g == "pooled" or Tva[t]["source"] == SRCV[g])]
def aucs(lab, sc_, g): ts = ids_of(lab, g); return float(roc_auc_score([bool(lab(Tva, t)) for t in ts], [sc_[t] for t in ts]))
def boot(lab, g, A, B, n=2000):
    ts = ids_of(lab, g); y = np.array([bool(lab(Tva, t)) for t in ts]); a = np.array([A[t] for t in ts]); b = np.array([B[t] for t in ts]); R_ = np.random.default_rng(1).integers(0, len(ts), (n, len(ts))); d = []
    for r in R_:
        if y[r].all() or not y[r].any(): continue
        d.append(roc_auc_score(y[r], a[r]) - roc_auc_score(y[r], b[r]))
    return [float(roc_auc_score(y, a) - roc_auc_score(y, b)), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]
def flag_block(gv_, go_):
    SC = {"flag (gate alone)": {ln: gv_ for ln in labs}, "TF-IDF last-2 (label-matched)": {ln: TF[ln]["val"] for ln in labs}, "stack": {ln: stack(lab, gv_, go_) for ln, lab in labs.items()}}
    R = {k: {ln: {g: aucs(lab, SC[k][ln], g) for g in ("APB", "CTB", "pooled")} for ln, lab in labs.items()} for k in SC}
    B = {ln: {g: boot(lab, g, SC["stack"][ln], gv_) for g in ("APB", "CTB", "pooled")} for ln, lab in labs.items()}; return SC, R, B
SC1, R1, B1 = flag_block(gv1, go1)
shipped = {ln: {g: aucs(lab, {t: PREP[1].gate(t) for t in vt}, g) for g in ("APB", "CTB", "pooled")} for ln, lab in labs.items()}
keep = B1["run-failed"]["pooled"][1] > 0 and B1["has-error"]["pooled"][0] >= -.01
gv0, go0 = gates(0); SC0, R0, B0 = flag_block(gv0, go0)   # extra: alternative (gate fit without wwp2 traces)
def op90(sc_):  # run-failed 90% recall operating point, pooled val
    ts = ids_of(labs["run-failed"], "pooled"); y = np.array([bool(failed(t)) for t in ts]); s = np.array([sc_[t] for t in ts]); th = np.sort(s[y])[int(np.floor(.1 * y.sum()))]; fl = s >= th
    return dict(recall=float(y[fl].sum() / y.sum()), precision=float(y[fl].mean()), flagged_frac=float(fl.mean()), prevalence=float(y.mean()))
OP = {"flag": op90(gv1), "stack": op90(SC1["stack"]["run-failed"])}
OUT["fix2"] = dict(gate_reimpl_maxdiff=float(chk), shipped_gate_auroc=shipped, auroc_w1=R1, boot_stack_minus_flag=B1, keep_stack=bool(keep), extra_gate_w0_auroc=R0, extra_gate_w0_boot=B0, op90_run_failed=OP)
# ======================= markdown
def flag_rows(R, B):
    rows = ["| score | has-error APB | CTB | pooled | run-failed APB | CTB | pooled |", "|---|---|---|---|---|---|---|"]
    for k in R: rows.append(f"| {k} | " + " | ".join(f3(R[k][ln][g]) for ln in labs for g in ("APB", "CTB", "pooled")) + " |")
    rows.append("| stack - flag [95% CI] | " + " | ".join(fc(B[ln][g]) for ln in labs for g in ("APB", "CTB", "pooled")) + " |"); return rows
cnt = EXC["counts"]
MD += ["# dedup_flag_eval: duplicate exclusion, text baseline, Flag stack, rule override (scripts/dedup_flag_eval.py, 20 Dec 2026)", "",
       "CPU only. Scored on wwp2_dev, in-domain val and fold 0 only; wwp2_test, test and t2_test were read for trace ids and task/step text (duplicate list) and never scored. Head config is the p2 w=1 recipe (C=.3, CG=.003, wh=.05).", "",
       "## Part 1: duplicate exclusion list", "",
       f"Match = same task text and step-text word Jaccard >= .9 against any of the {EXC['n_old_pro_traces']} old Who&When Pro traces (dev folds 0-4 and old test half). List: `local/rows/wwp2_exclude.json` (trace id, framework, matched old id, old half, Jaccard, same step count, reason).", "",
       "| split | alfagent traces | excluded (any old trace) | of which match old dev half | by old half |", "|---|---|---|---|---|"]
for s in cnt: MD.append(f"| {s} | {cnt[s]['alfagent_total']} | {cnt[s]['excluded_any_old']} | {cnt[s]['matched_old_dev_half_only']} | {json.dumps(cnt[s]['by_old_half'])} |")
MD += ["", "Review's counts were 21 of 29 (dev) and 32 of 61 (test), matched to the old dev half. See the table for the confirmation.", "",
       "w=1 on wwp2_dev, full dev as in p2 (Hit@1 / Start@2), for reference:", ""] + rA + ["",
       "w=1 on de-duplicated wwp2_dev (rule bar unchanged: rules fitted on wwp2_train as in eval_v3, only re-scored):", ""] + rC + ["",
       f"Pooled de-duplicated dev, paired bootstrap (trace, 2000): w=1 minus rule Hit@1 {fc(OUT['fix1_3']['ci_model_minus_rule']['hit1'])}, Start@2 {fc(OUT['fix1_3']['ci_model_minus_rule']['start2'])}.", "",
       "## Part 3: TF-IDF text baseline row", "",
       "Baseline: TF-IDF (1-2 grams) of step text + position/length features + framework one-hot, LR on wwp2_train, argmax over steps, scored on the same dev traces. Its column is in the two tables above (full dev and de-duplicated dev). Pooled de-duplicated dev:", "",
       f"- w=1 minus TF-IDF: Hit@1 {fc(OUT['fix1_3']['ci_model_minus_tfidf']['hit1'])}, Start@2 {fc(OUT['fix1_3']['ci_model_minus_tfidf']['start2'])}", f"- TF-IDF minus best rule: Hit@1 {fc(OUT['fix1_3']['ci_tfidf_minus_rule']['hit1'])}, Start@2 {fc(OUT['fix1_3']['ci_tfidf_minus_rule']['start2'])}", "",
       "## Part 2: flag stack on the shipped w=1 gate", "",
       f"- Gate re-implementation (rows replicated like prep(): scaler AND LR see dev x{REPS} and wwp2_train x1) vs the shipped w=1 gate: max |diff| = {chk:.2e}. flag_v2.py fitted its StandardScaler on un-replicated rows without sample weights and weighted only the LR; this version matches the shipped fit.",
       f"- Train-side gate inputs are 5-fold task-grouped OOF with the same w=1 recipe (held-out train traces removed; dev x{REPS} and wwp2_train x1 kept). TF-IDF last-2 is trained on run-failed (OOF the same way); stack = pooled LR on [gate logit, TF-IDF logit, log n_steps, CTB one-hot]; each label's stack is trained on that label (as in flag_v2).",
       f"- Shipped w=1 gate AUROC (check, has-error pooled / run-failed APB, CTB, pooled): {f3(shipped['has-error']['pooled'])} / {f3(shipped['run-failed']['APB'])}, {f3(shipped['run-failed']['CTB'])}, {f3(shipped['run-failed']['pooled'])}.", ""] + flag_rows(R1, B1) + ["",
       f"Verdict: **{'KEEP' if keep else 'DROP'} the stack** (rule: pooled run-failed CI lower bound > 0 [{B1['run-failed']['pooled'][1]:+.3f}] and pooled has-error change >= -.01 [{B1['has-error']['pooled'][0]:+.3f}]).", "",
       f"Operating point at 90% run-failed recall (pooled val): flag alone flags {OP['flag']['flagged_frac']:.3f} of traces at precision {OP['flag']['precision']:.3f}; stack flags {OP['stack']['flagged_frac']:.3f} at precision {OP['stack']['precision']:.3f} (prevalence {OP['flag']['prevalence']:.3f}).", "",
       "Extra (not the verdict): the same stack on a gate fitted WITHOUT wwp2_train (w=0 recipe, the alternative):", ""] + flag_rows(R0, B0) + ["",
       "## Part 4: macnet / metagpt rule override", "",
       "Rule vs model on wwp2_train, model scored out-of-fold (5-fold, grouped by task group; the head is refit per fold on in-domain train + dev x7 + the other wwp2_train folds; the TF-IDF vocabulary was fit on all text, which is unsupervised). Rule = the train-fitted rule from eval_v3. Override if the rule has higher Start@2 and no lower Hit@1.", ""] + rows4 + ["",
       f"Train-selected override: {ovfw or 'none'}. Confirmation on de-duplicated dev (pooled, n={len(WDC)}; dev macnet n={sum(i['fw']=='macnet' for i in WDC)}, metagpt n={sum(i['fw']=='metagpt' for i in WDC)}):", ""] + rows4d + ["",
       "## Fold 0, renamed: Who&When + old-Pro dev (fold 0)", "", "Trained on folds 1-4. 19 Who&When + 24 old Pro alfworld traces. Hit@1 / Start@2.", "", "| config | all (n=43) | Who&When | old Pro alfworld |", "|---|---|---|---|"]
for c, r in F0.items(): MD.append(f"| {c} | " + " | ".join(f"{r[k]['hit1']:.3f} / {r[k]['start2']:.3f} (n={r[k]['n']})" for k in ("all", "Who&When", "old Pro alfworld")) + " |")
OUT["secs"] = time.time() - T0
json.dump(OUT, open(f"{ROOT}/results/dedup_flag_eval.json", "w"), indent=1, default=float)
MD += ["", "<<PACKAGING>>"]
open(f"{ROOT}/results/dedup_flag_eval.md", "w", encoding="utf8").write("\n".join(MD) + "\n"); print("\n".join(MD)); print("done", OUT["secs"])
