"""Package the fine-tuned tagger F-ft (WSL venv, GPU for `test`).
  python ft_ship.py fit   : fit F-ft (final_fit.py recipe on the fine-tuned layer-12 features: train + all dev-half traces x7), save artifacts/tagger_ft/
                            (heads, config, LoRA adapter copy), per-source LAC thresholds from in-domain val, val numbers F-ft vs F -> results/ft_ship_val.{md,json}
  python ft_ship.py test  : the one test look. Fine-tuned features for in-domain test + OOD test halves, final_eval.py metrics, paired group-bootstrap F-ft - F,
                            in-domain conformal coverage -> results/ft_ship.{md,json}
Decision rule (fixed before the test run): F-ft becomes the default unless it is worse than F by a 95% CI that excludes zero on Hit@1 (in-domain overall first-error, OOD which-step)
or on step AUROC, on any of the four test sets."""
import os, sys, json, math, shutil, pickle, time
D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, D); MODE = sys.argv[1]; sys.argv = sys.argv[:1]
exec(compile(open(f"{D}/probe_p2.py", encoding="utf8").read().split("res = {}")[0], "probe_p2_setup", "exec"))   # PF, E, ROOT, REPS, Ttr, layers, rt, rv, rtr, states, Tall, split, Tdev, okt, tids
import joblib, sklearn, torch
from sklearn.metrics import roc_auc_score
import tagger as TG
FT = os.path.join(ROOT, "artifacts", "tagger_ft"); CK = os.path.expanduser("~/afm/runs/ft_full_s0"); FC = f"{CK}/feats_last_cap8192.pkl"; FCT = f"{CK}/feats_test_cap8192.pkl"
SRC_IN, SRC_OOD = ["agentprocessbench", "codetracebench"], ["who_and_when", "who_and_when_pro"]
fe_ok = lambda rows: [r for r in rows if r["_meta"]["qtype"] == "first_error_step" and not r["_meta"]["cut_gold"]]
ftT = lambda T, F, ids: {t: {**T[t], "ks": F[t][0], "X": F[t][1].astype(np.float16)[None]} for t in ids}
LF = [12]


def qhat(scores, alpha):   # = conformal.qhat
    n = len(scores); lvl = min(1.0, math.ceil((n + 1) * (1 - alpha)) / n); return float(np.quantile(scores, lvl, method="higher"))


def lac_set(p, q): return {o for o, v in p.items() if v >= 1 - q} or {max(p, key=p.get)}


def collect(preds, rows):
    pm = {p["id"]: p["probs"] for p in preds}; return [(pm[r["_meta"]["id"]], r["_meta"]["answer"], r["_meta"]["source"]) for r in rows]


def cov_size(cal, tst, alpha):
    q = qhat([1 - p[g] for p, g, _ in cal], alpha); S = [(lac_set(p, q), g) for p, g, _ in tst]
    c = np.array([g in s for s, g in S], float); z = np.array([len(s) for s, _ in S], float)
    return q, dict(coverage=float(c.mean()), mean_size=float(z.mean()), median_size=float(np.median(z)), singleton=float((z == 1).mean()), n_test=len(S))


Z = pickle.load(open(FC, "rb")); F = Z["feats"]; Tva = PF.ld("val")["traces"]
art_F = TG.load()
HP = json.load(open(f"{ROOT}/results/head_sweep.json"))["best"]; HP = {k: HP[k] for k in ("C", "CG", "wh")}   # head settings chosen on val (scripts/head_sweep.py)
# ======================================================================= fit
if MODE == "fit":
    dev_ids = sorted(t for t in tids if t in okt); assert len(Ttr) == 1322 and len(dev_ids) == 227 and all(t in F for t in dev_ids + list(Ttr) + list(Tva))
    Ttr_f, Tdev_f, Tva_f = ftT(Ttr, F, list(Ttr)), ftT(Tdev, F, dev_ids), ftT(Tva, F, list(Tva))
    T = dict(Ttr_f)
    for t in dev_ids:
        T[t] = Tdev_f[t]
        for i in range(REPS - 1): T[f"{t}#r{i}"] = Tdev_f[t]; states[f"{t}#r{i}"] = states[t]
    t0 = time.time(); predict = PF.fit(T, LF, states, **HP); print("fit s", round(time.time() - t0), flush=True)
    os.makedirs(FT, exist_ok=True); joblib.dump(predict.parts, f"{FT}/tagger.joblib", compress=3)
    shutil.copyfile(f"{CK}/last/lora.pt", f"{FT}/lora.pt")
    nsrc = {s: sum(Tdev[t]["source"] == s for t in dev_ids) for s in SRC_OOD}
    cfg = json.load(open(f"{TG.ART}/config.json")); cfg.update(
        backbone="jaredpalmer/kev-0.8b + LoRA adapter lora.pt", backbone_note="Kev-0.8B cut to its first 12 layers, LoRA r16/alpha32 on all linear projections of those layers (unmerged, loaded with peft); adapter = ft_full_s0 'last' checkpoint (2 passes, 3,380 traces, seed 0); run on raw rendered text, no Kev heads",
        adapter="lora.pt", adapter_source="seed-0 fine-tune, 2 full passes (scripts/run_ft_full.sh)", conv="fla_triton", hidden_weight=HP["wh"], head_C=HP["C"], gate_C=HP["CG"], pooling="mean of step token hidden states (output of layer 12 of 24, fine-tuned)",
        training=dict(in_domain_train_traces=len(Ttr), ood_dev_traces=nsrc, ood_dev_weight=REPS, source="final_fit.py recipe on fine-tuned features (scripts/ft_ship.py fit)"), sklearn=sklearn.__version__)
    json.dump(cfg, open(f"{FT}/config.json", "w"), indent=1)
    art = TG.load(FT); rv_ = rv
    p1 = {p["id"]: p for p in predict(Tva_f, rv_)}; p2 = {p["id"]: p for p in TG.row_preds(art, Tva_f, LF, rv_)}
    d = max(abs(p1[i]["p_true"] - p2[i]["p_true"]) if "p_true" in p1[i] else max(abs(p1[i]["probs"][o] - p2[i]["probs"][o]) for o in p1[i]["probs"]) for i in p1)
    print("max |PF.predict - tagger.row_preds| on val:", d); assert d < 1e-9
    # val: F-ft vs F
    pf = {p["id"]: p for p in TG.row_preds(art_F, Tva, layers, rv)}; pt = {p["id"]: p for p in p2.values()}
    res = {"max_diff_equiv": d, "val": {}}
    for nm, P_ in (("F", pf), ("F-ft", pt)):
        for r in E.evaluate(rv, P_):
            if r["block"] != "headline": continue
            res["val"].setdefault(nm, {}).setdefault(r["source"], {})[r["qtype"]] = {k: list(map(float, v)) for k, v in r["metrics"].items()}
    # conformal (in-domain per-source LAC on val; OOD unavailable without refits)
    cal = collect(TG.row_preds(art, Tva_f, LF, fe_ok(rv)), fe_ok(rv)); src = {}
    for s in SRC_IN:
        c = [x for x in cal if x[2] == s]; src[s] = {"domain": "in_domain", "calibration_set": "val, first-error rows of this source (F-ft predictions incl. 'none')", "n_calibration": len(c), "thresholds": {}}
        for cv, al in (("0.8", .2), ("0.9", .1)): q = qhat([1 - p[g] for p, g, _ in c], al); src[s]["thresholds"][cv] = {"qhat": q, "p_min": 1 - q}
    for s in SRC_OOD: src[s] = {"domain": "ood", "thresholds": None, "note": "unavailable for F-ft: out-of-fold calibration needs refits of the fine-tuned model's heads; use the frozen model for OOD candidate sets"}
    json.dump({"method": "LAC split conformal on F-ft's first-error distribution. Include option o iff p(o) >= 1 - qhat; if empty, include the top-1 option only.", "qhat": "same as artifacts/tagger/conformal.json",
               "options": "in-domain: {none, step 1..n} with p(none)=1-gate.", "target_coverages": [0.8, 0.9], "sources": src,
               "caveats": ["Calibrated on in-domain val (which the fine-tune's checkpoint choice and harm rule looked at); in-domain test coverage was measured after calibration.", "OOD candidate sets are not available for F-ft."]},
              open(f"{FT}/conformal.json", "w"), indent=1)
    # cached val features for tag_trace --selfcheck (git-ignored local/)
    pickle.dump({"traces": {t: F[t] for t in Tva}}, open(f"{ROOT}/local/feats/val_ft.pkl", "wb"))
    json.dump(res, open(f"{ROOT}/results/ft_ship_val.json", "w"), indent=1)
    f = lambda v: f"{v[0]:.3f} [{v[1]:.3f}, {v[2]:.3f}]"
    L = ["# F-ft vs F on val (19 Dec, scripts/ft_ship.py fit)", "", "F-ft = F recipe (hidden + TF-IDF, LR heads, gate, dev x7, all dev traces) on the fine-tuned layer-12 features. Head settings and the checkpoint were chosen on val (head_sweep.py, ft_full_refit*.md), so these val numbers are optimistic. 95% group-bootstrap CIs (eval.py, 1000 resamples).", "",
         "| source | metric | F | F-ft |", "|---|---|---|---|"]
    for s in SRC_IN:
        for lab, qt, k in (("Hit@1 overall", "first_error_step", "hit1"), ("Hit@1 error traces", "first_error_step", "acc_err"), ("first-error NLL", "first_error_step", "nll"), ("none-rate", "first_error_step", "none_pred"), ("step AUROC", "step_is_error", "auroc")):
            L.append(f"| {s} | {lab} | {f(res['val']['F'][s][qt][k])} | {f(res['val']['F-ft'][s][qt][k])} |")
    L += ["", f"Equivalence check, saved artefact vs PF.predict on val: max |diff| {d:.1e}.", f"Artefact sizes (bytes): {json.dumps({x: os.path.getsize(f'{FT}/{x}') for x in sorted(os.listdir(FT))})}"]
    open(f"{ROOT}/results/ft_ship_val.md", "w", encoding="utf8").write("\n".join(L) + "\n"); print("\n".join(L)); sys.exit()

# ======================================================================= test (the one look)
assert MODE == "test" and os.path.exists(f"{FT}/tagger.joblib") and not os.path.exists(f"{ROOT}/results/ft_ship.json"), "test already run (or fit not run)"
art_ft = TG.load(FT)
ood_all = [r for r in rt if r["_meta"]["ood"]]; ind = [r for r in rt if not r["_meta"]["ood"]]
ood = [r for r in ood_all if split[r["_meta"]["trace_id"]] == "test"]
need = sorted({r["_meta"]["trace_id"] for r in ind + ood})
if os.path.exists(FCT): Ft = pickle.load(open(FCT, "rb"))
else:
    import ft_backbone as FB, fla_conv; fla_conv.patch()   # same conv path the adapter was trained and its features extracted with
    tok, plm = FB.load(f"{FT}/lora.pt"); Ft = {}; t0 = time.time()
    for n, t in enumerate(need):
        Ft[t] = FB.featurize(plm, tok, states[t])
        if n % 100 == 0: print(f"test feats {n}/{len(need)} {time.time()-t0:.0f}s", flush=True)
    pickle.dump(Ft, open(FCT, "wb")); del plm; torch.cuda.empty_cache()
Tte_f = ftT(Tall, Ft, need); print("test traces", len(need), "ks mismatches vs frozen", sum(Ft[t][0] != Tall[t]["ks"] for t in need), flush=True)
PFz = {"F": {p["id"]: p for p in TG.row_preds(art_F, Tall, layers, ind + ood)}, "F-ft": {p["id"]: p for p in TG.row_preds(art_ft, Tte_f, LF, ind + ood)}}
OFF = {"F": {p["id"]: p for p in TG.row_preds(art_F, Tall, layers, ood, gate_off=True)}, "F-ft": {p["id"]: p for p in TG.row_preds(art_ft, Tte_f, LF, ood, gate_off=True)}}
J = {"in_domain": {}, "ood_gated": {}, "ood_which_step": {}, "paired": {}, "conformal_in_domain": {}}
ref = json.load(open(f"{ROOT}/results/final_ship.json"))
for nm in PFz:
    for r in E.evaluate(ind, PFz[nm]):
        if r["block"] == "headline": J["in_domain"].setdefault(nm, {}).setdefault(r["source"], {})[r["qtype"]] = {k: list(map(float, v)) for k, v in r["metrics"].items()}
    for r in E.evaluate(ood, PFz[nm]):
        if r["block"] == "headline" and r["qtype"] == "first_error_step": J["ood_gated"].setdefault(nm, {})[r["source"]] = {"n": r["n"], **{k: list(map(float, v)) for k, v in r["metrics"].items()}}
for s in SRC_IN:   # recomputed F must equal the stored one (final_ship.json)
    assert abs(J["in_domain"]["F"][s]["first_error_step"]["hit1"][0] - ref["in_domain"]["F"][s]["first_error_step"]["hit1"][0]) < 1e-9
    assert abs(J["in_domain"]["F"][s]["step_is_error"]["auroc"][0] - ref["in_domain"]["F"][s]["step_is_error"]["auroc"][0]) < 1e-9
NB = 2000
def arrs(rows, P_, qt):
    st = [E.row_stats(r, P_[r["_meta"]["id"]]) for r in rows]; a = {k: np.array([s[k] for s in st]) for k in st[0]}
    if qt == "first_error_step": a["gate"] = np.array([1 - P_[r["_meta"]["id"]]["probs"]["none"] for r in rows])
    return a
def gauc(a): return roc_auc_score(a["has_err"], a["gate"]) if 0 < a["has_err"].sum() < len(a["has_err"]) else np.nan
def paired(grp, A, B, fn):
    """fn(arrays)->{metric: value}; paired group bootstrap of fn(A)-fn(B)."""
    ug, inv = np.unique(grp, return_inverse=True); idx = [np.where(inv == i)[0] for i in range(len(ug))]; rng = np.random.default_rng(0); pa, pb = fn(A), fn(B); runs = []
    for _ in range(NB):
        s = np.concatenate([idx[i] for i in rng.integers(0, len(ug), len(ug))]); a, b = fn({k: v[s] for k, v in A.items()}), fn({k: v[s] for k, v in B.items()}); runs.append({k: a[k] - b[k] for k in a})
    return {k: [float(pa[k] - pb[k]), *map(float, np.nanpercentile([r[k] for r in runs], [2.5, 97.5]))] for k in pa}
def fe_fn(a): m = E.choice_metrics(a); return dict(hit1=m["hit1"], acc_err=m["acc_err"], acc_clean=m["acc_clean"], nll=m["nll"], none_pred=m["none_pred"], gate_auroc=gauc(a))
se_fn = lambda a: {"step_auroc": E.noul_metrics(a)["auroc"]}
import warnings; warnings.simplefilter("ignore", RuntimeWarning)
for s in SRC_IN:
    fe = [r for r in ind if r["_meta"]["source"] == s and r["_meta"]["qtype"] == "first_error_step" and not r["_meta"]["cut_gold"]]
    se = [r for r in ind if r["_meta"]["source"] == s and r["_meta"]["qtype"] == "step_is_error" and not r["_meta"]["cut_gold"]]
    g = lambda rows: np.array([r["_meta"]["group"] for r in rows])
    J["paired"][s] = {**paired(g(fe), arrs(fe, PFz["F-ft"], "first_error_step"), arrs(fe, PFz["F"], "first_error_step"), fe_fn), **paired(g(se), arrs(se, PFz["F-ft"], "step_is_error"), arrs(se, PFz["F"], "step_is_error"), se_fn)}
J["const"] = ref["const"]
for s in SRC_OOD:
    rs = [r for r in fe_ok(ood) if r["_meta"]["source"] == s and r["_meta"]["answer"] != "none"]; grp = np.array([r["_meta"]["trace_id"] for r in rs]); H = {}
    for nm in OFF:
        h = np.array([float(max((o for o in OFF[nm][r["_meta"]["id"]]["probs"] if o != "none"), key=OFF[nm][r["_meta"]["id"]]["probs"].get) == r["_meta"]["answer"]) for r in rs]); H[nm] = {"hit": h}
    J["paired"][s] = paired(grp, H["F-ft"], H["F"], lambda a: {"which_step_hit1": a["hit"].mean()})
    for nm in OFF:
        v = H[nm]["hit"]; rng = np.random.default_rng(0); bs = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(2000)]
        J["ood_which_step"].setdefault(nm, {})[s] = {"n": len(rs), "hit1": [float(v.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]}
# conformal on in-domain test (F-ft thresholds from artifacts/tagger_ft/conformal.json)
cj = json.load(open(f"{FT}/conformal.json")); rows_in = [r for r in fe_ok(ind)]
tp = collect([PFz["F-ft"][r["_meta"]["id"]] for r in rows_in], rows_in)
for s in SRC_IN:
    for cv in ("0.8", "0.9"):
        q = cj["sources"][s]["thresholds"][cv]["qhat"]; S = [(lac_set(p, q), g) for p, g, ss in tp if ss == s]
        c = np.array([g in x for x, g in S], float); z = np.array([len(x) for x, _ in S], float)
        r_ = dict(coverage=float(c.mean()), mean_size=float(z.mean()), median_size=float(np.median(z)), singleton=float((z == 1).mean()), n_test=len(S)); J["conformal_in_domain"].setdefault(s, {})[cv] = r_; cj["sources"][s].setdefault("test_reference", {})[cv] = r_
json.dump(cj, open(f"{FT}/conformal.json", "w"), indent=1)
# decision
checks = [(s, k, J["paired"][s][k]) for s in SRC_IN for k in ("hit1", "step_auroc")] + [(s, "which_step_hit1", J["paired"][s]["which_step_hit1"]) for s in SRC_OOD]
worse = [(s, k, v) for s, k, v in checks if v[2] < 0]; J["decision"] = {"ship_ft_as_default": not worse, "worse_by_excluding_ci": worse}
json.dump(J, open(f"{ROOT}/results/ft_ship.json", "w"), indent=1, default=float)
f = lambda v: f"{v[0]:.2f} ({v[1]:.2f}-{v[2]:.2f})"; d_ = lambda v: f"{v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]"
NM = {"agentprocessbench": "AgentProcessBench", "codetracebench": "CodeTraceBench", "who_and_when": "Who&When test half", "who_and_when_pro": "Who&When Pro test half"}
L = ["# F-ft one-shot test (19 Dec, scripts/ft_ship.py test)", "", f"F-ft = F recipe on the fine-tuned layer-12 features (LoRA ft_full_s0 last, seed 0; heads C={HP['C']}, gate C={HP['CG']}, hidden weight {HP['wh']}). Same test rows and metrics as final_ship.md; F recomputed and checked equal to its stored numbers. Differences are F-ft minus F, 95% paired group-bootstrap CI (2000 resamples, same resamples for both models; groups = task group in-domain, trace OOD). Point (95% CI) elsewhere.", "",
     "## Points", "", "| test set | metric | F | F-ft |", "|---|---|---|---|"]
for s in SRC_IN:
    for lab, qt, k in (("first-error Hit@1, overall", "first_error_step", "hit1"), ("first-error Hit@1, error traces", "first_error_step", "acc_err"), ("step AUROC", "step_is_error", "auroc"), ("first-error NLL", "first_error_step", "nll")):
        L.append(f"| {NM[s]} | {lab} | " + " | ".join(f(J["in_domain"][m][s][qt][k]) if k != "nll" else f"{J['in_domain'][m][s][qt][k][0]:.3f}" for m in ("F", "F-ft")) + " |")
for s in SRC_OOD:
    L.append(f"| {NM[s]} (n={J['ood_which_step']['F'][s]['n']}) | which-step Hit@1 (gate off) | " + " | ".join(f(J["ood_which_step"][m][s]["hit1"]) for m in ("F", "F-ft")) + " |")
    L.append(f"| {NM[s]} | gated first-error Hit@1 | " + " | ".join(f(J["ood_gated"][m][s]["hit1"]) for m in ("F", "F-ft")) + " |")
L += ["", "## Paired differences F-ft - F", "", "| test set | metric | difference [95% CI] |", "|---|---|---|"]
LAB = dict(hit1="first-error Hit@1 overall", acc_err="Hit@1 error traces", acc_clean="Hit@1 clean traces (gate)", nll="first-error NLL (lower is better)", none_pred="none-rate", gate_auroc="gate AUROC", step_auroc="step AUROC", which_step_hit1="which-step Hit@1")
for s in SRC_IN + SRC_OOD:
    for k, v in J["paired"][s].items(): L.append(f"| {NM[s]} | {LAB[k]} | {d_(v)} |")
L += ["", "## Conformal coverage and size on in-domain test, F-ft thresholds (calibrated on val)", "", "| source | target | coverage | mean size | median | singleton | n |", "|---|---|---|---|---|---|---|"]
for s in SRC_IN:
    for cv in ("0.8", "0.9"): r = J["conformal_in_domain"][s][cv]; L.append(f"| {s} | {cv} | {r['coverage']:.3f} | {r['mean_size']:.2f} | {r['median_size']:.0f} | {r['singleton']:.2f} | {r['n_test']} |")
L += ["", "## Decision", "", f"Rule: ship F-ft as default unless worse than F with a CI excluding zero on Hit@1 or step AUROC on any test set. Result: **{'F-ft is the default' if not worse else 'F stays the default'}**." + (f" Worse: {worse}" if worse else "")]
open(f"{ROOT}/results/ft_ship.md", "w", encoding="utf8").write("\n".join(L) + "\n"); print("\n".join(L))
