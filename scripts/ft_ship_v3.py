"""Package tagger v3 (WSL venv, CPU: all features are cached).
  python ft_ship_v3.py fit   : fit the v3 heads on the fine-tuned layer-12 features (w=1 recipe of results/p2.md / fix_review.md), fit the Flag stack, save artifacts/tagger_ft/, per-source LAC thresholds
                               recalibrated on in-domain val, val checks -> results/ft_ship_v3_val.{md,json}
  python ft_ship_v3.py dry   : the whole test-look code on non-test data (in-domain val, W&W dev fold 0, wwp2_dev, val as a stand-in for Terminus2) -> local/scratch_pkg_dry.{md,json}. Numbers are not results.
  python ft_ship_v3.py test  : the one test look (in-domain test, old Who&When test half, Who&When Pro test minus local/rows/wwp2_exclude.json, Terminus2), v3 vs v2 (artifacts/tagger_ft_v2) -> results/ft_ship_v3.{md,json}
Training set (spec in results/fix_review.md, 'Packaging spec'): in-domain train + ALL Who&When dev-half traces (folds 0-4) x7 + wwp2_train x1 (minus the old-test task leaks, dropped at extraction); heads C=.3, gate C=.003, wh=.05, layer 12 of ft_full_s0 'last'.
Flag = pooled LR stack on [gate logit, TF-IDF(last 2 steps) logit trained on run-failed, log n_steps, CodeTraceBench one-hot], fitted on 5-fold task-grouped OOF train inputs."""
import os, sys, json, math, shutil, pickle, time
D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, D); MODE = sys.argv[1]; sys.argv = sys.argv[:1]
exec(compile(open(f"{D}/p2_wwp.py", encoding="utf8").read().split("WS = [int")[0], "p2_wwp_setup", "exec"))   # PF E ROOT REPS Ttr Tdev tids okt fold states rv rt Tall split WT wtrain dev_all f0 Ttr_f Td_f Tv_f Tva failed RB parse_steps ftT(T, ids, F) ...
import joblib, sklearn, warnings
from sklearn.model_selection import GroupKFold
import tagger as TG
warnings.simplefilter("ignore", RuntimeWarning); T00 = time.time()
FT, V2 = f"{ROOT}/artifacts/tagger_ft", f"{ROOT}/artifacts/tagger_ft_v2"; CK = os.path.expanduser("~/afm/runs/ft_full_s0")
FCT, FW2T, T2F = f"{CK}/feats_test_cap8192.pkl", f"{CK}/feats_last_cap8192_wwp2_test.pkl", f"{ROOT}/local/feats/t2_feats.pkl"
dev_all = [t for t in tids if t in okt]   # ALL Who&When dev-half traces (folds 0-4), as v2 was fitted
LF = [12]; HP = dict(C=.3, CG=.003, wh=.05); SRC_IN = ["agentprocessbench", "codetracebench"]
NM = {"agentprocessbench": "APB", "codetracebench": "CTB"}
fe_ok = lambda rows: [r for r in rows if r["_meta"]["qtype"] == "first_error_step" and not r["_meta"]["cut_gold"]]
nst = lambda t: max(parse_steps(states[t]))
def qhat(scores, alpha): n = len(scores); lvl = min(1.0, math.ceil((n + 1) * (1 - alpha)) / n); return float(np.quantile(scores, lvl, method="higher"))
def lac_set(p, q): return {o for o, v in p.items() if v >= 1 - q} or {max(p, key=p.get)}
def collect(preds, rows): pm = {p["id"]: p["probs"] for p in preds}; return [(pm[r["_meta"]["id"]], r["_meta"]["answer"], r["_meta"]["source"]) for r in rows]
def auc_ci(y, s, groups=None, NB=2000, seed=0):
    y, s = np.asarray(y, bool), np.asarray(s, float); pt = roc_auc_score(y, s); g = np.arange(len(y)) if groups is None else np.unique(groups, return_inverse=True)[1]
    idx = [np.where(g == i)[0] for i in range(g.max() + 1)]; rng = np.random.default_rng(seed); r = []
    for _ in range(NB):
        b = np.concatenate([idx[i] for i in rng.integers(0, len(idx), len(idx))])
        if 0 < y[b].sum() < len(b): r.append(roc_auc_score(y[b], s[b]))
    return [float(pt), *map(float, np.percentile(r, [2.5, 97.5]))]
def auc_diff_ci(y, a, b, groups=None, NB=2000, seed=0):   # paired group bootstrap of AUROC(a) - AUROC(b)
    y, a, b = np.asarray(y, bool), np.asarray(a, float), np.asarray(b, float); g = np.arange(len(y)) if groups is None else np.unique(groups, return_inverse=True)[1]
    idx = [np.where(g == i)[0] for i in range(g.max() + 1)]; rng = np.random.default_rng(seed); r = []
    for _ in range(NB):
        s = np.concatenate([idx[i] for i in rng.integers(0, len(idx), len(idx))])
        if 0 < y[s].sum() < len(s): r.append(roc_auc_score(y[s], a[s]) - roc_auc_score(y[s], b[s]))
    return [float(roc_auc_score(y, a) - roc_auc_score(y, b)), *map(float, np.percentile(r, [2.5, 97.5]))]

# ======================================================================= fit
if MODE == "fit":
    assert not os.path.exists(f"{FT}/tagger.joblib"), "artifacts/tagger_ft already exists (v2 was moved to tagger_ft_v2); not overwriting"
    assert len(Ttr) == 1322 and len(dev_all) == 227, (len(Ttr), len(dev_all)); print("train", len(Ttr), "dev folds 0-4", len(dev_all), "wwp2_train", len(wtrain), flush=True)
    T = dict(Ttr_f)
    for t in dev_all:
        T[t] = Td_f[t]
        for i in range(REPS - 1): T[f"{t}#r{i}"] = Td_f[t]; states[f"{t}#r{i}"] = states[t]
    for t in wtrain: T[t] = WT[t]
    t0 = time.time(); predict = PF.fit(T, LF, states, **HP); print("head fit s", round(time.time() - t0), flush=True)
    parts = dict(predict.parts)
    # ---- Flag stack (fix_review.py, Fix 2, w=1)
    mean_of = lambda T_, t: T_[t]["X"][0].astype(np.float32).mean(0)
    trm = [t for t in Ttr if Ttr[t]["fe"] is not None]; lbl = lambda T_, t: PF.P.gold_fe(T_[t]) is not None
    Xtr = np.stack([mean_of(Ttr_f, t) for t in trm]); ytr = np.array([lbl(Ttr_f, t) for t in trm])
    Xd = np.stack([mean_of(Td_f, t) for t in dev_all]); yd = np.array([lbl(Td_f, t) for t in dev_all]); Xw = np.stack([mean_of(WT, t) for t in wtrain]); yw = np.array([lbl(WT, t) for t in wtrain])
    def gate_fit(blocks):   # rows replicated like PF.fit; scaler and LR both see the replicated rows
        X = np.vstack([np.repeat(x, r, 0) for x, y, r in blocks]); y = np.concatenate([np.repeat(y_, r) for x, y_, r in blocks]); sc_ = StandardScaler().fit(X)
        m = LogisticRegression(C=HP["CG"], max_iter=300).fit(sc_.transform(X), y); return lambda Z: m.decision_function(sc_.transform(Z))
    bl = lambda tr: [(Xtr[tr], ytr[tr], 1), (Xd, yd, REPS), (Xw, yw, 1)]
    grpf = [states[t].split("\n")[0][:300] for t in trm]; fid = np.zeros(len(trm), int)
    for k, (_, te) in enumerate(GroupKFold(5).split(Xtr, ytr, grpf)): fid[te] = k
    go = np.zeros(len(trm))
    for k in range(5): go[fid == k] = gate_fit(bl(fid != k))(Xtr[fid == k])
    gfull = gate_fit(bl(np.ones(len(trm), bool)))(Xtr)
    glog = np.array([float(parts["mG"].decision_function(parts["scG"].transform(Xtr[i][None]))[0]) for i in range(len(trm))]); print("gate refit vs PF.fit gate logit max diff", float(np.abs(gfull - glog).max()), flush=True)
    lastx = lambda t: TG.last2_text(parse_steps(states[t])); vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=50000, sublinear_tf=True).fit([lastx(t) for t in trm])
    tl = [i for i, t in enumerate(trm) if failed(t) is not None]; yf = np.array([bool(failed(trm[i])) for i in tl]); Xl = vec.transform([lastx(trm[i]) for i in tl]); fl = fid[tl]
    tfo = np.zeros(len(trm))
    for k in range(5):
        m = LogisticRegression(C=1, max_iter=300).fit(Xl[fl != k], yf[fl != k]); te = [i for i in range(len(trm)) if fid[i] == k]; tfo[te] = m.decision_function(vec.transform([lastx(trm[i]) for i in te]))
    tfm = LogisticRegression(C=1, max_iter=300).fit(Xl, yf)
    meta_n = {}
    for s_ in ("train", "val", "test"):
        for r in PF.rows_of(s_): meta_n[r["_meta"]["trace_id"]] = r["_meta"]["n_steps"]
    print("n_steps: parse max key != meta n_steps on", sum(nst(t) != meta_n[t] for t in trm), "of", len(trm), "train traces", flush=True)
    Xs = np.array([[go[i], tfo[i], np.log(nst(t)), float(Ttr[t]["source"] == "codetracebench")] for i, t in enumerate(trm)])
    def stk(y_ids, y): sc_ = StandardScaler().fit(Xs[y_ids]); return (sc_, LogisticRegression(C=1, max_iter=500).fit(sc_.transform(Xs[y_ids]), y))
    ri = tl; he = [i for i in range(len(trm))]
    parts["flag"] = dict(vec=vec, tf=tfm, run_failed=stk(ri, yf), has_error=stk(he, np.array([Ttr[t]["fe"] != "none" for t in trm])),
                         inputs="[gate logit (heads fitted on all train data), TF-IDF(last 2 steps) LR logit trained on run-failed, log n_steps, is CodeTraceBench] -> StandardScaler -> LR(C=1); fitted on 5-fold task-grouped out-of-fold train inputs",
                         n_train_run_failed=len(tl), n_train_has_error=len(he))
    os.makedirs(FT, exist_ok=True); joblib.dump(parts, f"{FT}/tagger.joblib", compress=3); shutil.copyfile(f"{CK}/last/lora.pt", f"{FT}/lora.pt")
    cfg = json.load(open(f"{V2}/config.json")); nsrc = {s: sum(Tdev[t]["source"] == s for t in dev_all) for s in ("who_and_when", "who_and_when_pro")}
    cfg.update(version="v3", hidden_weight=HP["wh"], head_C=HP["C"], gate_C=HP["CG"], sklearn=sklearn.__version__,
               heads="which-step LR(C=.3) and step_is_error LR(C=.3) on TF-IDF(1-2gram, 50k) + scaled hidden*0.05; gate LR(C=.003) on mean-pooled hidden; P(none)=1-gate, P(k)=gate*first-error dist",
               flag="Flag = pooled LR stack on [gate logit, TF-IDF(last 2 steps) logit trained on run-failed, log n_steps, CodeTraceBench one-hot]; apply() returns 'flag' (P run failed) and 'flag_has_error'; has_error stays the gate",
               training=dict(in_domain_train_traces=len(Ttr), ood_dev_traces=nsrc, ood_dev_weight=REPS, ood_dev_note="Who&When + old Who&When Pro alfworld dev, all folds 0-4", who_and_when_pro_train_traces=len(wtrain), who_and_when_pro_weight=1,
                             who_and_when_pro_note="wwp2_train minus the traces sharing a task with the old test set (221 dropped at extraction)", source="scripts/ft_ship_v3.py fit (w=1 recipe, results/p2.md, results/fix_review.md)"))
    json.dump(cfg, open(f"{FT}/config.json", "w"), indent=1)
    art = TG.load(FT); assert art["flag"]; d = 0.0
    p1 = {p["id"]: p for p in predict(Tv_f, rv)}; p2 = {p["id"]: p for p in TG.row_preds(art, Tv_f, LF, rv)}
    d = max(abs(p1[i]["p_true"] - p2[i]["p_true"]) if "p_true" in p1[i] else max(abs(p1[i]["probs"][o] - p2[i]["probs"][o]) for o in p1[i]["probs"]) for i in p1)
    print("max |PF.predict - tagger.row_preds| on val:", d); assert d < 1e-6   # float32 rounding (7e-8 observed)
    # conformal (per-source LAC on val, same as ft_ship)
    cal = collect(TG.row_preds(art, Tv_f, LF, fe_ok(rv)), fe_ok(rv)); src = {}
    for s in SRC_IN:
        c = [x for x in cal if x[2] == s]; src[s] = {"domain": "in_domain", "calibration_set": "val, first-error rows of this source (v3 predictions incl. 'none')", "n_calibration": len(c), "thresholds": {}}
        for cv, al in (("0.8", .2), ("0.9", .1)): q = qhat([1 - p[g] for p, g, _ in c], al); src[s]["thresholds"][cv] = {"qhat": q, "p_min": 1 - q}
    for s in ("who_and_when", "who_and_when_pro"): src[s] = {"domain": "ood", "thresholds": None, "note": "unavailable for the fine-tuned model: out-of-fold calibration needs refits of its heads; use the frozen model for OOD candidate sets"}
    json.dump({"method": "LAC split conformal on the model's first-error distribution. Include option o iff p(o) >= 1 - qhat; if empty, include the top-1 option only.", "qhat": "same as artifacts/tagger/conformal.json",
               "options": "in-domain: {none, step 1..n} with p(none)=1-gate.", "target_coverages": [0.8, 0.9], "sources": src,
               "caveats": ["Recalibrated on in-domain val for v3 (val is not in training; the head settings were also chosen on val).", "OOD candidate sets are not available for the fine-tuned model."]}, open(f"{FT}/conformal.json", "w"), indent=1)
    if not os.path.exists(f"{ROOT}/local/feats/val_ft.pkl"): pickle.dump({"traces": {t: (Fo[t][0], Fo[t][1]) for t in Tva}}, open(f"{ROOT}/local/feats/val_ft.pkl", "wb"))
    # ---- val checks of the Flag (live artefact path) vs fix_review.md
    vt = [t for t in Tva if Tva[t]["fe"] is not None]; O = {t: TG.apply(art, states[t], Tv_f[t]["ks"], Tv_f[t]["X"][0].astype(np.float32), source=Tva[t]["source"]) for t in vt}
    labs = {"has_error": lambda t: Tva[t]["fe"] != "none", "run_failed": failed}; V = {}
    for ln, lab in labs.items():
        for gname in ("APB", "CTB", "pooled"):
            ts = [t for t in vt if lab(t) is not None and (gname == "pooled" or NM[Tva[t]["source"]] == gname)]; y = [bool(lab(t)) for t in ts]
            V.setdefault(ln, {})[gname] = dict(n=len(ts), pos=int(sum(y)), gate=float(roc_auc_score(y, [O[t]["gate_logit"] for t in ts])), stack=float(roc_auc_score(y, [O[t]["flag" if ln == "run_failed" else "flag_has_error"] for t in ts])))
    ref = json.load(open(f"{ROOT}/results/fix_review.json"))["fix2"]["auroc_w1"]; rk = {"has_error": "has-error", "run_failed": "run-failed"}
    dif = max(max(abs(V[ln][g]["stack"] - ref["stack"][rk[ln]][g]), abs(V[ln][g]["gate"] - ref["flag (gate alone)"][rk[ln]][g])) for ln in V for g in V[ln])
    print("val Flag AUROC, artefact vs fix_review.json: max abs diff", dif, flush=True)
    res = dict(max_diff_equiv=d, flag_val=V, flag_val_vs_fix_review_maxdiff=float(dif), n_steps_mismatch_train=int(sum(nst(t) != meta_n[t] for t in trm)), fit_secs=time.time() - t0, sizes={x: os.path.getsize(f"{FT}/{x}") for x in sorted(os.listdir(FT))})
    json.dump(res, open(f"{ROOT}/results/ft_ship_v3_val.json", "w"), indent=1)
    f3_ = lambda x: f"{x:.3f}"
    L = ["# v3 fit and val checks (scripts/ft_ship_v3.py fit, 20 Dec 2026)", "", f"Heads: C=.3, gate C=.003, wh=.05, layer 12 of ft_full_s0 'last'. Train: {len(Ttr)} in-domain + {len(dev_all)} Who&When dev (all folds 0-4, x{REPS}) + {len(wtrain)} Who&When Pro train (x1, old-test task leaks already dropped). Head fit {res['fit_secs']:.0f} s. Saved artefact vs PF.fit predict on val: max |diff| {d:.1e}.", "",
         "## Flag AUROC on val (artefact, live path). Variant picked on this val set, so optimistic.", "", "| label | group | n (positives) | gate alone | stack (shipped) |", "|---|---|---|---|---|"]
    for ln in V:
        for g in V[ln]: L.append(f"| {ln} | {g} | {V[ln][g]['n']} ({V[ln][g]['pos']}) | {f3_(V[ln][g]['gate'])} | {f3_(V[ln][g]['stack'])} |")
    L += ["", f"Max abs AUROC difference vs fix_review.json (same recipe, fit inside fix_review.py): {dif:.4f}.", f"Artefact sizes (bytes): {json.dumps(res['sizes'])}"]
    open(f"{ROOT}/results/ft_ship_v3_val.md", "w", encoding="utf8").write("\n".join(L) + "\n"); print("\n".join(L)); sys.exit()

# ======================================================================= test look (and its dry run on non-test data)
assert MODE in ("dry", "test"), MODE
OUTJ, OUTM = (f"{ROOT}/local/scratch_pkg_dry.json", f"{ROOT}/local/scratch_pkg_dry.md") if MODE == "dry" else (f"{ROOT}/results/ft_ship_v3.json", f"{ROOT}/results/ft_ship_v3.md")
assert os.path.exists(f"{FT}/tagger.joblib") and (MODE == "dry" or not os.path.exists(OUTJ)), "fit not run, or the test look was already taken"
art3, art2 = TG.load(FT), TG.load(V2); assert art3["flag"] and not art2.get("flag")
EXC = json.load(open(f"{ROOT}/local/rows/wwp2_exclude.json"))
T2K = lambda F_: {t: {"ks": v[0], "X": np.asarray(v[1]).astype(np.float32)[None]} for t, v in F_.items()}
# ---- data per mode
if MODE == "dry":
    ind = list(rv); T_ind = Tv_f; f0s = set(f0); old = [r for r in rt if r["_meta"]["source"] == "who_and_when" and r["_meta"]["trace_id"] in f0s]; T_old = Td_f
    wrows = PF.rows_of("wwp2_dev"); WFe = WF; excl = {x["trace_id"] for x in EXC["wwp2_dev"]}; wsplit = "wwp2_dev"
    t2rows = [dict(r, _meta={**r["_meta"], "seen_task": r["_meta"]["trace_id"].endswith("0")}) for r in rv]; T_t2 = Tv_f; T_t2_art = None
else:
    Ft = pickle.load(open(FCT, "rb")); ind = [r for r in rt if not r["_meta"]["ood"]]; old = [r for r in rt if r["_meta"]["ood"] and r["_meta"]["source"] == "who_and_when" and split[r["_meta"]["trace_id"]] == "test"]
    need = sorted({r["_meta"]["trace_id"] for r in ind + old}); T_ind = T_old = ftT(Tall, need, Ft); print("test traces", len(need), flush=True)
    wrows = PF.rows_of("wwp2_test"); Zt = pickle.load(open(FW2T, "rb")); WFe = Zt["feats"]; excl = {x["trace_id"] for x in EXC["wwp2_test"]}; wsplit = "wwp2_test"
    t2rows = [json.loads(l) for l in open(f"{ROOT}/local/rows/t2_test.jsonl")]; T_t2 = T2K(pickle.load(open(T2F, "rb"))["ft"])
assert MODE == "dry" or not (excl & set(WFe)), "excluded traces have features"
preds = lambda art, T_, rows, gate_off=False: {p["id"]: p for p in TG.row_preds(art, T_, LF, rows, gate_off=gate_off)}
art3a = TG.load(f"{ROOT}/artifacts/tagger_ft_v3a"); ART = {"v3": art3, "v2": art2, "v3a": art3a}   # v3a = first v3 (dev folds 1-4 only), kept for comparison
# ---- paired group bootstrap on per-row arrays (means)
def boot_means(grp, A, B, NB=2000, seed=0):
    ug, inv = np.unique(grp, return_inverse=True); G = len(ug); cnt = np.bincount(inv, minlength=G).astype(float); rng = np.random.default_rng(seed)
    W = np.stack([np.bincount(rng.integers(0, G, G), minlength=G) for _ in range(NB)]).astype(float); den = W @ cnt; out = {}
    for k in A:
        sa, sb = (np.bincount(inv, weights=np.asarray(X[k], float), minlength=G) for X in (A, B)); ma, mb = (W @ sa) / den, (W @ sb) / den; ci = lambda x: [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]
        out[k] = dict(a=[float(sa.sum() / cnt.sum()), *ci(ma)], b=[float(sb.sum() / cnt.sum()), *ci(mb)], diff=[float((sa.sum() - sb.sum()) / cnt.sum()), *ci(ma - mb)])
    return out
def paired_fn(grp, A, B, fn, NB=2000, seed=0):   # fn(arrays) -> {metric: value}; paired group bootstrap of fn(A) - fn(B)
    ug, inv = np.unique(grp, return_inverse=True); idx = [np.where(inv == i)[0] for i in range(len(ug))]; rng = np.random.default_rng(seed); pa, pb = fn(A), fn(B); runs = []
    for _ in range(NB):
        s = np.concatenate([idx[i] for i in rng.integers(0, len(ug), len(ug))]); a, b = fn({k: v[s] for k, v in A.items()}), fn({k: v[s] for k, v in B.items()}); runs.append({k: (a[k], b[k]) for k in a})
    ci = lambda k, j: [float(np.nanpercentile([r[k][j] for r in runs], 2.5)), float(np.nanpercentile([r[k][j] for r in runs], 97.5))]
    return {k: dict(a=[float(pa[k]), *ci(k, 0)], b=[float(pb[k]), *ci(k, 1)], diff=[float(pa[k] - pb[k]), *map(float, np.nanpercentile([r[k][0] - r[k][1] for r in runs], [2.5, 97.5]))]) for k in pa}
# ---- Start here (error traces only, argmax over steps, never 'none'; eval_v3.py definitions)
def start_items(rows, P_, grp_key):
    it = []
    for r in rows:
        m = r["_meta"]
        if m["qtype"] != "first_error_step" or m["answer"] == "none" or m["cut_gold"]: continue
        opts = [int(o) for o in r["questions"]["first_error_step"]["criteria"] if o != "none"]; g = int(m["answer"]); pr = P_[m["id"]]["probs"]; rk = sorted(opts, key=lambda k: -pr.get(str(k), 0)); s = rk[0]
        it.append(dict(id=m["id"], grp=f"{m['source']}|{m[grp_key]}", hit1=float(s == g), top3=float(g in rk[:3]), start2=float(s <= g and g - s <= 2), read=float(g - s + 1 if s <= g else m["n_steps"])))
    return it
arr = lambda it: {k: np.array([x[k] for x in it]) for k in ("hit1", "top3", "start2", "read")}
def start_cmp(rows, grp_key, gate_off=False, ref="v2"):
    P = {k: preds(a, T_ind if rows is ind else T_old if rows is old else T_ind, rows, gate_off) for k, a in ART.items() if k in ("v3", ref)}; it = {k: start_items(rows, P[k], grp_key) for k in P}
    assert [x["id"] for x in it["v3"]] == [x["id"] for x in it[ref]]
    return dict(n=len(it["v3"]), **boot_means(np.array([x["grp"] for x in it["v3"]]), arr(it["v3"]), arr(it[ref])))
J = {"mode": MODE, "in_domain_start": {}, "flag": {}, "wwp": {}, "old_ww": {}, "t2": {}, "conformal_in_domain": {}}
# ---- 1. in-domain Start here
for s in SRC_IN: J["in_domain_start"][s] = start_cmp([r for r in ind if r["_meta"]["source"] == s], "group")
print("in-domain start done", round(time.time() - T00), flush=True)
# ---- 2. in-domain Flag AUROC
traces = {}
for r in ind: m = r["_meta"]; traces.setdefault(m["trace_id"], (m["source"], f"{m['source']}|{m['group']}", r["state"]))
OA = {k: {t: TG.apply(a, st, T_ind[t]["ks"], T_ind[t]["X"][0].astype(np.float32), source=src) for t, (src, _, st) in traces.items()} for k, a in ART.items()}
labs = {"has_error": lambda t: None if T_ind[t]["fe"] is None else T_ind[t]["fe"] != "none", "run_failed": lambda t: failed(t)}
for ln, lab in labs.items():
    for gname in ("APB", "CTB", "pooled"):
        ts = [t for t in traces if lab(t) is not None and (gname == "pooled" or NM[traces[t][0]] == gname)]; y = [bool(lab(t)) for t in ts]; g = [traces[t][1] for t in ts]
        sv2 = [OA["v2"][t]["gate_logit"] for t in ts]; sg = [OA["v3"][t]["gate_logit"] for t in ts]; sst = [OA["v3"][t]["flag" if ln == "run_failed" else "flag_has_error"] for t in ts]
        J["flag"].setdefault(ln, {})[gname] = dict(n=len(ts), pos=int(sum(y)), v2_gate=auc_ci(y, sv2, g), v3_gate=auc_ci(y, sg, g), v3_stack=auc_ci(y, sst, g), stack_minus_v2=auc_diff_ci(y, sst, sv2, g), gate_minus_v2=auc_diff_ci(y, sg, sv2, g), stack_minus_gate=auc_diff_ci(y, sst, sg, g))
print("flag done", round(time.time() - T00), flush=True)
# ---- 3. in-domain conformal coverage (v3 thresholds from val)
cj = json.load(open(f"{FT}/conformal.json")); rows_in = fe_ok(ind); tp = collect(list(TG.row_preds(art3, T_ind, LF, rows_in)), rows_in)
for s in SRC_IN:
    for cv in ("0.8", "0.9"):
        q = cj["sources"][s]["thresholds"][cv]["qhat"]; S_ = [(lac_set(p, q), g) for p, g, ss in tp if ss == s]; c = np.array([g in x for x, g in S_], float); z = np.array([len(x) for x, _ in S_], float)
        J["conformal_in_domain"].setdefault(s, {})[cv] = dict(coverage=float(c.mean()), mean_size=float(z.mean()), median_size=float(np.median(z)), singleton=float((z == 1).mean()), n_test=len(S_))
# ---- 4. old Who&When test half: which-step (gate off)
J["old_ww"] = start_cmp(old, "trace_id", gate_off=True); J["old_ww_vs_v3a"] = start_cmp(old, "trace_id", gate_off=True, ref="v3a"); print("old W&W done", flush=True)
# ---- 5. Who&W Pro test minus exclusions: model vs best train-fitted rule vs TF-IDF text baseline (fix_review.py definitions)
def short(t, opts):
    ps = parse_steps(states[t]); c = [k for k in opts if k in ps]; return min(c, key=lambda k: len(ps[k][0]) + len(ps[k][1])) if c else opts[-1]
def rule_pick(rs, t, opts):
    if rs == "first": return opts[0]
    if rs == "last": return opts[-1]
    if rs == "shortest": return short(t, opts)
    return min(int(rs.split("=")[1]), opts[-1])
ok2 = lambda s, g: (float(s == g), float(s <= g and g - s <= 2))
def ldb(rows):
    out = []
    for r in rows:
        m = r["_meta"]
        if m["qtype"] != "first_error_step" or m["answer"] == "none" or m["cut_gold"]: continue
        out.append(dict(id=m["id"], t=m["trace_id"], fw=m["subset"], opts=[int(o) for o in r["questions"]["first_error_step"]["criteria"] if o != "none"], gold=int(m["answer"]), ps=parse_steps(r["state"]), n=m["n_steps"]))
        states[m["trace_id"]] = r["state"]
    return out
def pf(it):
    ks = it["opts"]; n = len(ks); Ln = np.array([len(it["ps"].get(k, ("", ""))[0]) + len(it["ps"].get(k, ("", ""))[1]) for k in ks], float); rk = Ln.argsort().argsort() / max(n - 1, 1); med = np.median(Ln) + 1
    return np.array([[i / max(n - 1, 1), min(i, 30), np.log1p(n), i == 0, i == n - 1, np.log1p(Ln[i]), rk[i], Ln[i] / med, Ln[i] == Ln.min(), Ln[i] < 400] for i in range(n)], float)
btr = ldb(PF.rows_of("wwp2_train")); FW = sorted({x["fw"] for x in btr}); btx = lambda x, k: x["ps"].get(k, ("", ""))[0] + " || " + x["ps"].get(k, ("", ""))[1]
bvec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=50000, sublinear_tf=True).fit([btx(x, k) for x in btr for k in x["opts"]])
Mp = lambda x: np.hstack([pf(x), np.tile(np.eye(len(FW))[FW.index(x["fw"])] if x["fw"] in FW else np.zeros(len(FW)), (len(x["opts"]), 1))])
bsc = StandardScaler().fit(np.vstack([Mp(x) for x in btr]))
bmk = lambda xs: sp.hstack([bvec.transform([btx(x, k) for x in xs for k in x["opts"]]), sp.csr_matrix(bsc.transform(np.vstack([Mp(x) for x in xs])))]).tocsr()
bm = LogisticRegression(C=1, max_iter=3000).fit(bmk(btr), np.concatenate([[k == x["gold"] for k in x["opts"]] for x in btr]))
wb = [x for x in ldb(wrows) if x["t"] not in excl]; n_all = len(wb); wb = [x for x in wb if x["gold"] in WFe[x["t"]][0]]
TW = {t: {"ks": WFe[t][0], "X": np.asarray(WFe[t][1]).astype(np.float32)[None], "source": "who_and_when_pro"} for t in {x["t"] for x in wb}}
wr = [r for r in wrows if r["_meta"]["trace_id"] in TW and r["_meta"]["qtype"] == "first_error_step" and r["_meta"]["answer"] != "none" and not r["_meta"]["cut_gold"]]
PW = {k: preds(a, TW, wr, gate_off=True) for k, a in ART.items()}; wit = {k: {x["id"]: x for x in start_items(wr, PW[k], "trace_id")} for k in PW}
miss_fw = sorted({x["fw"] for x in wb if x["fw"] not in RB}); print("frameworks without a train-fitted rule:", miss_fw, "n scored", len(wb), "of", n_all, flush=True)
M = {"v3": {}, "v2": {}, "rule": {}, "tfidf": {}}
for x in wb:
    M["v3"][x["id"]] = (wit["v3"][x["id"]]["hit1"], wit["v3"][x["id"]]["start2"]); M["v2"][x["id"]] = (wit["v2"][x["id"]]["hit1"], wit["v2"][x["id"]]["start2"])
    M["rule"][x["id"]] = ok2(rule_pick(RB[x["fw"]]["rule"] if x["fw"] in RB else "first", x["t"], x["opts"]), x["gold"]); M["tfidf"][x["id"]] = ok2(x["opts"][int(np.argmax(bm.decision_function(bmk([x]))))], x["gold"])
agg = lambda k, its: dict(n=len(its), hit1=float(np.mean([M[k][i["id"]][0] for i in its])), start2=float(np.mean([M[k][i["id"]][1] for i in its])))
W = {"frameworks": {}}
for fw in sorted({x["fw"] for x in wb}) + ["ALL (pooled)"]:
    its = [x for x in wb if fw == "ALL (pooled)" or x["fw"] == fw]; W["frameworks"][fw] = dict(n=len(its), rule_name=(RB[fw]["rule"] if fw in RB else "first (no train rule)") if fw != "ALL (pooled)" else "-", **{k: agg(k, its) for k in M})
grp = np.array([x["t"] for x in wb]); col = lambda k: {"hit1": np.array([M[k][x["id"]][0] for x in wb]), "start2": np.array([M[k][x["id"]][1] for x in wb])}
W["pooled_cmp"] = {f"v3 - {o}": boot_means(grp, col("v3"), col(o)) for o in ("rule", "tfidf", "v2")}; W["pooled_cmp"]["tfidf - rule"] = boot_means(grp, col("tfidf"), col("rule"))
W.update(n_scored=len(wb), n_after_exclusion=n_all, n_excluded=sum(1 for r in wrows if r["_meta"]["trace_id"] in excl and r["_meta"]["qtype"] == "first_error_step"), frameworks_missing_rule=miss_fw, split=wsplit)
J["wwp"] = W; print("wwp done", round(time.time() - T00), flush=True)
# ---- 6. Terminus2 zero-shot (t2_eval.py metrics), v3 vs v2
subsets = {"all": t2rows, "tasks seen with other agents": [r for r in t2rows if r["_meta"]["seen_task"]], "new tasks": [r for r in t2rows if not r["_meta"]["seen_task"]]}
t2P = {k: {go_: preds(a, T_t2, t2rows, gate_off=go_) for go_ in (False, True)} for k, a in ART.items()}; R2 = {}
for k in ART:
    for sn, rs in subsets.items():
        if not rs: continue
        for go_ in (False, True):
            for r in E.evaluate(rs, t2P[k][go_]):
                if r["block"] == "headline": R2.setdefault(k, {}).setdefault(sn, {})[f"{r['qtype']}{'_gate_off' if go_ else ''}"] = {"n": r["n"], **{a: list(map(float, v)) for a, v in r["metrics"].items()}}
def t2arrs(rs, P_, qt):
    sel = [r for r in rs if r["_meta"]["qtype"] == qt and not r["_meta"]["cut_gold"]]; st = [E.row_stats(r, P_[r["_meta"]["id"]]) for r in sel]; return np.array([r["_meta"]["group"] for r in sel]), {k: np.array([s[k] for s in st]) for k in st[0]}
T2D, T2A = {}, {}
for sn, rs in subsets.items():
    if not rs: continue
    d = {}; da = {}
    for nm, qt, go_, fn in (("hit1_gate_on", "first_error_step", False, lambda a: {"v": float(a["hit"].mean())}), ("hit1_gate_off", "first_error_step", True, lambda a: {"v": float(a["hit"].mean())}), ("step_auroc", "step_is_error", False, lambda a: {"v": E.noul_metrics(a)["auroc"]})):
        g3, A_ = t2arrs(rs, t2P["v3"][go_], qt); g2, B_ = t2arrs(rs, t2P["v2"][go_], qt); assert (g3 == g2).all(); d[nm] = paired_fn(g3, A_, B_, fn)["v"]
        ga, C_ = t2arrs(rs, t2P["v3a"][go_], qt); da[nm] = paired_fn(g3, A_, C_, fn)["v"]
    T2D[sn] = d; T2A[sn] = da
J["t2"] = dict(metrics=R2, paired=T2D, paired_vs_v3a=T2A, n_rows={sn: len(rs) for sn, rs in subsets.items()}); print("t2 done", round(time.time() - T00), flush=True)
# ---- 7. is v2 reproduced by this code? (stored numbers, test mode only; not a gate)
if MODE == "test":
    try:
        ref = json.load(open(f"{ROOT}/results/ft_ship_v2.json")); P2 = preds(art2, T_ind, ind); ev = E.evaluate(ind, P2); chk = {}
        for r in ev:
            if r["block"] == "headline" and r["qtype"] == "first_error_step": chk[r["source"]] = abs(r["metrics"]["hit1"][0] - ref["in_domain"]["F-ft"][r["source"]]["first_error_step"]["hit1"][0])
        t2ref = json.load(open(f"{ROOT}/results/t2_eval.json"))["fine-tuned"]; chk["t2_all_hit1_gate_on"] = abs(R2["v2"]["all"]["first_error_step"]["hit1"][0] - t2ref["all"]["first_error_step"]["hit1"][0])
        chk["t2_all_step_auroc"] = abs(R2["v2"]["all"]["step_is_error"]["auroc"][0] - t2ref["all"]["step_is_error"]["auroc"][0]); J["v2_reproduction_absdiff"] = chk
    except Exception as e: J["v2_reproduction_absdiff"] = f"check failed: {e!r}"
J["secs"] = time.time() - T00; json.dump(J, open(OUTJ, "w"), indent=1, default=float)
# ---- markdown
f3 = lambda v: f"{v[0]:.3f} [{v[1]:.3f}, {v[2]:.3f}]"; fd = lambda v: f"{v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]"
def verdict(v, up=True): return ("better" if v[1] > 0 else "worse" if v[2] < 0 else "no change") if up else ("better" if v[2] < 0 else "worse" if v[1] > 0 else "no change")
SN = {"agentprocessbench": "AgentProcessBench (APB)", "codetracebench": "CodeTraceBench (CTB)"}
L = [f"# v3 one-shot test look ({'DRY RUN on non-test data, not results' if MODE == 'dry' else '20 Dec 2026, scripts/ft_ship_v3.py test'})", "",
     "v3 = fine-tuned layer-12 features, heads C=.3 / gate C=.003 / wh=.05, trained on in-domain train + ALL Who&When dev-half traces (folds 0-4) x7 + Who&When Pro train x1; Flag = model flag + last-2-steps text classifier (stack). v2 = the model shipped before (artifacts/tagger_ft_v2), same metric code. Differences are v3 minus v2 with 95% paired group bootstrap CIs (2000 resamples; groups = task group in-domain, trace for Who&When, task for Terminus2). 'no change' = CI includes 0.", "",
     "## In-domain test, Start here (post-selection, 6th look)", "", "Error traces only (gold step is not 'none' and visible), argmax over steps. Steps read = steps to read from the pick to the gold step (n_steps if the pick is after it); lower is better.", "",
     "| source | n | metric | v2 | v3 | v3 - v2 [95% CI] | verdict |", "|---|---|---|---|---|---|---|"]
for s in SRC_IN:
    x = J["in_domain_start"][s]
    for lab, k, up in (("Hit@1", "hit1", True), ("Top-3", "top3", True), ("Start@2", "start2", True), ("steps read", "read", False)): L.append(f"| {SN[s]} | {x['n']} | {lab} | {f3(x[k]['b'])} | {f3(x[k]['a'])} | {fd(x[k]['diff'])} | {verdict(x[k]['diff'], up)} |")
L += ["", "## In-domain test, Flag AUROC (post-selection, 6th look)", "", "v2 = gate alone. v3 stack = gate logit + TF-IDF on the last 2 steps + log n_steps + source one-hot (the shipped Flag; the stack variant was picked on val). Stack is trained per label.", "",
      "| label | group | n (positives) | v2 gate | v3 gate alone | v3 stack | stack - v2 [95% CI] | verdict | stack - v3 gate [95% CI] |", "|---|---|---|---|---|---|---|---|---|"]
for ln in J["flag"]:
    for g, x in J["flag"][ln].items(): L.append(f"| {ln} | {g} | {x['n']} ({x['pos']}) | {f3(x['v2_gate'])} | {f3(x['v3_gate'])} | {f3(x['v3_stack'])} | {fd(x['stack_minus_v2'])} | {verdict(x['stack_minus_v2'])} | {fd(x['stack_minus_gate'])} |")
L += ["", "## Who&When Pro test (alfagent excluded); matches a text baseline, not claimed as model skill", "",
      f"{W['n_scored']} traces scored ({W['n_excluded']} excluded duplicates of old Who&When Pro traces from local/rows/wwp2_exclude.json; {W['n_after_exclusion'] - W['n_scored']} more dropped because the gold step is outside the 8192-token window). Rule = best train-fitted rule per framework (wwp2_train); TF-IDF = step-text TF-IDF + position/length + framework LR fitted on wwp2_train. Cells are Hit@1 / Start@2. v2 is context only (not trained on Who&When Pro train).", "",
      "| framework | n | rule | rule | TF-IDF baseline | v3 | v2 (context) |", "|---|---|---|---|---|---|---|"]
for fw, x in W["frameworks"].items(): L.append(f"| {fw} | {x['n']} | {x['rule_name']} | " + f"{x['rule']['hit1']:.3f} / {x['rule']['start2']:.3f} | " + " | ".join(f"{x[k]['hit1']:.3f} / {x[k]['start2']:.3f}" for k in ("tfidf", "v3", "v2")) + " |")
L += ["", "Pooled paired differences (bootstrap by trace):", "", "| comparison | Hit@1 diff [95% CI] | verdict | Start@2 diff [95% CI] | verdict |", "|---|---|---|---|---|"]
for c, x in W["pooled_cmp"].items(): L.append(f"| {c} | {fd(x['hit1']['diff'])} | {verdict(x['hit1']['diff'])} | {fd(x['start2']['diff'])} | {verdict(x['start2']['diff'])} |")
x = J["old_ww"]; L += ["", "## Old Who&When test half (which-step, gate off)", "", "| n | metric | v2 | v3 | v3 - v2 [95% CI] | verdict |", "|---|---|---|---|---|---|"]
for lab, k, up in (("Hit@1", "hit1", True), ("Top-3", "top3", True), ("Start@2", "start2", True), ("steps read", "read", False)): L.append(f"| {x['n']} | {lab} | {f3(x[k]['b'])} | {f3(x[k]['a'])} | {fd(x[k]['diff'])} | {verdict(x[k]['diff'], up)} |")
L += ["", "## Terminus2, zero-shot (never trained or tuned on)", "", f"Rows per subset: {J['t2']['n_rows']}. Same metrics as results/t2_eval.md. Point (95% CI).", "", "| model | subset | first-error Hit@1 (gate on) | which-step Hit@1 (gate off) | first-error NLL | step AUROC |", "|---|---|---|---|---|---|"]
g_ = lambda v: f"{v[0]:.2f} ({v[1]:.2f}-{v[2]:.2f})"
for k in ("v2", "v3"):
    for sn in R2.get(k, {}):
        d = R2[k][sn]; fe, fo, se = d.get("first_error_step", {}), d.get("first_error_step_gate_off", {}), d.get("step_is_error", {})
        L.append(f"| {k} | {sn} | {g_(fe['hit1']) if fe else '-'} | {g_(fo['hit1']) if fo else '-'} | {fe['nll'][0]:.3f} | {g_(se['auroc']) if se.get('auroc') else '-'} |")
L += ["", "Paired v3 - v2 [95% CI]:", "", "| subset | metric | v3 - v2 | verdict |", "|---|---|---|---|"]
for sn, d in T2D.items():
    for nm, v in d.items(): L.append(f"| {sn} | {nm} | {fd(v['diff'])} | {verdict(v['diff'])} |")
x = J["old_ww_vs_v3a"]; L += ["", "## v3 vs v3a (first v3, dev folds 1-4 only): old Who&When test half (which-step) and Terminus2", "", "| set | metric | v3a | v3 | v3 - v3a [95% CI] | verdict |", "|---|---|---|---|---|---|"]
for lab, k, up in (("Hit@1", "hit1", True), ("Top-3", "top3", True), ("Start@2", "start2", True), ("steps read", "read", False)): L.append(f"| old Who&When (n={x['n']}) | {lab} | {f3(x[k]['b'])} | {f3(x[k]['a'])} | {fd(x[k]['diff'])} | {verdict(x[k]['diff'], up)} |")
for sn, d in T2A.items():
    for nm, v in d.items(): L.append(f"| Terminus2 {sn} | {nm} | {v['b'][0]:.3f} | {v['a'][0]:.3f} | {fd(v['diff'])} | {verdict(v['diff'])} |")
L += ["", "## In-domain conformal coverage on test (v3 thresholds recalibrated on val)", "", "| source | target | coverage | mean size | median | singleton | n |", "|---|---|---|---|---|---|---|"]
for s in SRC_IN:
    for cv in ("0.8", "0.9"): r = J["conformal_in_domain"][s][cv]; L.append(f"| {s} | {cv} | {r['coverage']:.3f} | {r['mean_size']:.2f} | {r['median_size']:.0f} | {r['singleton']:.2f} | {r['n_test']} |")
if MODE == "test": L += ["", f"v2 reproduced by this code (abs diff vs stored ft_ship_v2.json / t2_eval.json): {json.dumps(J.get('v2_reproduction_absdiff'), default=float)}"]
open(OUTM, "w", encoding="utf8").write("\n".join(L) + "\n"); print("\n".join(L)); print("secs", round(time.time() - T00))
