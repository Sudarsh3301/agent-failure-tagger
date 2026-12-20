"""Flag v2: rank-average / stacked Flag variants vs baseline model flag. CPU. -> results/flag_v2.{md,json}
Reuses eval_v3.py by exec (fine-tuned model only; frozen variant skipped). Val only; no test read."""
import os, sys
sys.argv = sys.argv[:1]
D = os.path.dirname(os.path.abspath(__file__))
S = open(f"{D}/eval_v3.py", encoding="utf8").read()
head = S.split("# ---------- items")[0].replace('(("model (fine-tuned feats)", True), ("model (frozen feats)", False))', '(("model (fine-tuned feats)", True),)')
assert 'frozen feats", False)' not in head
exec(compile(head, "eval_v3_head", "exec"))
METHODS = ["model (fine-tuned feats)"]
meta_n = {}
for s in ("train", "val", "test"):
    for r in PF.rows_of(s): meta_n[r["_meta"]["trace_id"]] = r["_meta"]["n_steps"]
seg = S[S.index("rawf = {}"):S.index("fm = {")]
exec(compile(seg, "eval_v3_flag", "exec"))      # rawf ctbf fail hasr lastxt nsteps vt trt vec tfidf_scores labs
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_curve
from scipy.stats import rankdata
base = {t: 1 - models[METHODS[0]][0][f"{t}/first_error_step"]["none"] for t in vt}
# ---- model flag = 1 - P(none) = gate (LR on mean-pooled layer-12 feats). Re-implement to get OOF train scores.
Ttf = ftT(Ttr, list(Ttr)); Tdf = ftT(Tdev, trn_dev); Tvf = ftT(Tva, list(Tva))
mp = lambda T, t: T[t]["X"][0].astype(np.float32).mean(0)
trm = [t for t in Ttr if Ttr[t]["fe"] is not None]
Xtr = np.stack([mp(Ttf, t) for t in trm]); ytr = np.array([PF.P.gold_fe(Ttr[t]) is not None for t in trm])
Xd = np.stack([mp(Tdf, t) for t in trn_dev]); yd = np.ones(len(trn_dev), bool)   # dev traces: gold step visible -> has error
def gate_fit(X, y, w):
    sc = StandardScaler().fit(X); m = LogisticRegression(C=0.003, max_iter=300).fit(sc.transform(X), y, sample_weight=w)
    return lambda Z: m.decision_function(sc.transform(Z))
g_full = gate_fit(np.vstack([Xtr, Xd]), np.r_[ytr, yd], np.r_[np.ones(len(ytr)), np.full(len(yd), REPS)])
Xv = np.stack([mp(Tvf, t) for t in vt]); gv = g_full(Xv)
chk = float(np.max(np.abs(1 / (1 + np.exp(-gv)) - np.array([base[t] for t in vt])))); print("gate reimpl max |diff| vs eval_v3 flag:", chk, flush=True)
# ---- OOF on train (5-fold grouped by task text)
grp = [states[t].split("\n")[0][:300] for t in trm]; fid = np.zeros(len(trm), int)
for k, (_, te) in enumerate(GroupKFold(5).split(Xtr, ytr, grp)): fid[te] = k
oof_m = np.zeros(len(trm))
for k in range(5):
    tr = fid != k; f = gate_fit(np.vstack([Xtr[tr], Xd]), np.r_[ytr[tr], yd], np.r_[np.ones(tr.sum()), np.full(len(yd), REPS)]); oof_m[~tr] = f(Xtr[~tr])
# ---- TF-IDF last-2 LR: val scores (full train fit) + train OOF, per label
def tf_fit_pred(lab, tr_ids, te_ids):
    tt = [t for t in tr_ids if lab(Ttr, t) is not None]; m = LogisticRegression(C=1, max_iter=300).fit(vec.transform([lastxt(t) for t in tt]), [bool(lab(Ttr, t)) for t in tt])
    return m.decision_function(vec.transform([lastxt(t) for t in te_ids]))
TF = {}
for nm, lab in labs.items():
    oof = np.zeros(len(trm))
    for k in range(5): oof[fid == k] = tf_fit_pred(lab, [t for t, f in zip(trm, fid) if f != k], [t for t, f in zip(trm, fid) if f == k])
    TF[nm] = dict(val=dict(zip(vt, tf_fit_pred(lab, trt, vt))), oof=dict(zip(trm, oof)))
SRCI = lambda T, t: int(T[t]["source"] == "codetracebench")
oofm = dict(zip(trm, oof_m)); valm = dict(zip(vt, gv))
# ---- variants
def rk(d, ids): r = rankdata([d[t] for t in ids]) / len(ids); return dict(zip(ids, r))
def stack(lab, tfk, mode):   # LR on [model flag logit, tfidf logit, log n_steps]; train rows have labels for `lab`
    feat = lambda mm, tf, T, t: [mm[t], tf[t], np.log(nsteps(t))] + ([SRCI(T, t)] if mode == "pooled" else [])
    tf = TF[tfk]; out = {}
    ids_tr = [t for t in trm if lab(Ttr, t) is not None]
    groups = [("all", None)] if mode == "pooled" else [("apb", "agentprocessbench"), ("ctb", "codetracebench")]
    for _, src in groups:
        a = [t for t in ids_tr if src is None or Ttr[t]["source"] == src]; b = [t for t in vt if src is None or Tva[t]["source"] == src]
        Xa = np.array([feat(oofm, tf["oof"], Ttr, t) for t in a]); sc = StandardScaler().fit(Xa)
        m = LogisticRegression(C=1, max_iter=500).fit(sc.transform(Xa), [bool(lab(Ttr, t)) for t in a])
        out.update(dict(zip(b, m.decision_function(sc.transform(np.array([feat(valm, tf["val"], Tva, t) for t in b]))))))
    return out
def auc(lab, sc, g):
    ts = [t for t in vt if lab(Tva, t) is not None and (g == "pooled" or Tva[t]["source"] == {"APB": "agentprocessbench", "CTB": "codetracebench"}[g])]
    y = [bool(lab(Tva, t)) for t in ts]; return float(roc_auc_score(y, [sc[t] for t in ts]))
VAR = {}
rb = rk(base, vt)
VAR["1 baseline model flag"] = {ln: base for ln in labs}
for tfk, tag in (("has labelled error", "TFhas"), ("run failed", "TFfail")):
    rt_ = rk(TF[tfk]["val"], vt)
    for w in (.5, .7):
        VAR[f"2 rank avg {w}/{1-w:.1f} ({tag})"] = {ln: {t: w * rb[t] + (1 - w) * rt_[t] for t in vt} for ln in labs}
    for mode in ("per-source", "pooled"):
        VAR[f"3 stack {mode} ({tag})"] = {ln: stack(lab, tfk, mode) for ln, lab in labs.items()}
VAR["TF-IDF last-2 LR (has-error label)"] = {ln: TF["has labelled error"]["val"] for ln in labs}
VAR["TF-IDF last-2 LR (run-failed label)"] = {ln: TF["run failed"]["val"] for ln in labs}
R = {v: {ln: {g: auc(labs[ln], VAR[v][ln], g) for g in ("APB", "CTB", "pooled")} for ln in labs} for v in VAR}
# ---- threshold effect at 80% recall of has-error (pooled val)
def thr(sc, lab):
    ts = [t for t in vt if lab(Tva, t) is not None]; y = np.array([bool(lab(Tva, t)) for t in ts]); s = np.array([sc[t] for t in ts])
    fpr, tpr, th = roc_curve(y, s); i = int(np.argmax(tpr >= .8)); fl = s >= th[i]
    return dict(recall=float(y[fl].sum() / y.sum()), precision=float(y[fl].mean()), flagged_frac=float(fl.mean()), prevalence=float(y.mean()))
cand = [v for v in VAR if v[0] in "23"]
best = max(cand, key=lambda v: np.mean([R[v][ln]["pooled"] for ln in labs]))
TH = {v: thr(VAR[v]["has labelled error"], hasr) for v in ("1 baseline model flag", best)}
OUT = dict(auroc=R, best=best, threshold_80recall_has_error=TH, gate_reimpl_maxdiff=chk, n_val=len(vt))
json.dump(OUT, open(f"{ROOT}/results/flag_v2.json", "w"), indent=1)
f = lambda x: f"{x:.3f}"
L = ["# flag_v2: Flag variants (scripts/flag_v2.py)", "", "Val AUROC, in-domain. Fine-tuned features only. Stacks fit on train with 5-fold task-grouped OOF inputs (model gate re-fit per fold with dev x7 as in eval_v3; TF-IDF LR per fold); stack trained on the label it is scored on. Rank average uses ranks over pooled val.", f"Reproduction check: gate re-implementation vs eval_v3 flag max |diff| = {chk:.2e}; baseline row is eval_v3's own model flag.", "",
     "| variant | has-error APB | CTB | pooled | run-failed APB | CTB | pooled |", "|---|---|---|---|---|---|---|"]
for v in VAR: L.append(f"| {v} | " + " | ".join(f(R[v][ln][g]) for ln in labs for g in ("APB", "CTB", "pooled")) + " |")
L += ["", f"Best (mean pooled AUROC over both labels, variants 2-3): **{best}**", "", "## Threshold at 80% has-error recall (pooled val)", "", "| variant | recall | precision | flagged fraction | prevalence |", "|---|---|---|---|---|"]
for v, x in TH.items(): L.append(f"| {v} | {f(x['recall'])} | {f(x['precision'])} | {f(x['flagged_frac'])} | {f(x['prevalence'])} |")
open(f"{ROOT}/results/flag_v2.md", "w", encoding="utf8").write("\n".join(L) + "\n"); print("\n".join(L))
