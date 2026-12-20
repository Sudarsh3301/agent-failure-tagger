# exec'd by cv_v3.py report (inherits the p2_wwp setup namespace). -> results/cv_v3.{md,json}
from sklearn.metrics import roc_auc_score
R = {t: pickle.load(open(SCR(t), "rb")) for t in ("ft", "frozen", "ml3", "ml4") if os.path.exists(SCR(t))}; print("stages", list(R), flush=True)
NB = 2000; SN = {"agentprocessbench": "APB", "codetracebench": "CTB", "who_and_when": "W&W", "who_and_when_pro": "oldPro"}; SRCS = ["APB", "CTB", "W&W", "oldPro"]
# ---------------- items (error traces with visible gold, as eval_v3 / ft_ship_v3)
items = []
for s in ("train", "val"):
    for r in PF.rows_of(s):
        m = r["_meta"]
        if m["qtype"] != "first_error_step" or m["answer"] == "none" or m["cut_gold"]: continue
        items.append(dict(t=m["trace_id"], src=SN[m["source"]], gold=int(m["answer"]), opts=[int(o) for o in r["questions"]["first_error_step"]["criteria"] if o != "none"], grp=f"c{gid[m['trace_id']]}"))
for r in dev_fe:
    m = r["_meta"]; items.append(dict(t=m["trace_id"], src=SN[m["source"]], gold=int(m["answer"]), opts=[int(o) for o in r["questions"]["first_error_step"]["criteria"] if o != "none"], grp=f"w{task[m['trace_id']]}"))
assert len({i["t"] for i in items}) == len(items), "duplicate trace rows"
nsrc = {s: sum(i["src"] == s for i in items) for s in SRCS}; print("n error traces", nsrc, flush=True)
def score(dm, its=items):
    o = {k: [] for k in ("hit1", "top3", "start2", "read")}
    for it in its:
        d = dm[it["t"]]; rk = sorted(it["opts"], key=lambda k: -d.get(k, 0)); s, g = rk[0], it["gold"]
        o["hit1"].append(s == g); o["top3"].append(g in rk[:3]); o["start2"].append(s <= g and g - s <= 2); o["read"].append(g - s + 1 if s <= g else len(it["opts"]))
    return {k: np.array(v, float) for k, v in o.items()}
mix = lambda a, b, al: {t: {k: al * a[t].get(k, 0) + (1 - al) * b[t].get(k, 0) for k in set(a[t]) | set(b[t])} for t in a}
SEL = {"pooled": np.array([i["src"] in ("APB", "CTB") for i in items]), **{s: np.array([i["src"] == s for i in items]) for s in SRCS}}
isval = np.array([i["t"] in Tva for i in items]); SEL["clean"] = SEL["pooled"] & isval; SEL["clean_APB"] = SEL["APB"] & isval; SEL["clean_CTB"] = SEL["CTB"] & isval
SL = ["pooled", "clean", "clean_APB", "clean_CTB"] + SRCS; NN = {s_: int(SEL[s_].sum()) for s_ in SL}
GRP = np.array([i["grp"] for i in items])
def cmp(A, B, key, mask):   # paired group bootstrap of mean(A) - mean(B) on rows in mask
    g = GRP[mask]; ug, inv = np.unique(g, return_inverse=True); G = len(ug); cnt = np.bincount(inv, minlength=G).astype(float); rng = np.random.default_rng(0)
    W = np.stack([np.bincount(rng.integers(0, G, G), minlength=G) for _ in range(NB)]).astype(float); den = W @ cnt
    sa, sb = (np.bincount(inv, weights=X[key][mask], minlength=G) for X in (A, B)); d = (W @ (sa - sb)) / den
    return dict(a=float(sa.sum() / cnt.sum()), b=float(sb.sum() / cnt.sum()), diff=float((sa.sum() - sb.sum()) / cnt.sum()), lo=float(np.percentile(d, 2.5)), hi=float(np.percentile(d, 97.5)), n=int(mask.sum()))
f3 = lambda x: f"{x:.3f}"; fd = lambda c: f"{c['diff']:+.3f} [{c['lo']:+.3f}, {c['hi']:+.3f}]"
J = dict(n_error_traces=nsrc, folds={"in_domain_traces_per_fold": [sum(pfold[t] == k for t in pfold) for k in range(5)], "dev_traces_per_fold": [sum(dfold[t] == k for t in dfold) for k in range(5)], "n_groups_in_domain": len(set(gid.values()))})
SC = {k: score(R[k]["dist"]) for k in R}; Z = {k: np.zeros(len(items)) for k in SC["ft"]}
def table(name_cmp):   # rows: source x (metric) for each named score vs ft baseline
    pass
def blk(A, B):         # per source + pooled: Hit@1 and Start@2 diff with CI
    return {s: {m: cmp(A, B, m, SEL[s]) for m in ("hit1", "start2")} for s in SL}
VAL = {"APB": (.609, .754), "CTB": (.545, .564), "W&W": (.279, .442)}   # results/p2.md, w=1 recipe, val and W&W fold 0 (different n and fewer train traces)
MD = ["# cv_v3: 5-fold task-grouped CV of the v3 recipe, and three CPU bets (scripts/cv_v3.py)", "",
      f"In-domain train+val pooled ({sum(len(v) for v in [list(poolf)])} traces) in 5 folds grouped by union(source group, task text); {J['folds']['n_groups_in_domain']} groups. Who&When dev-half traces use the existing 5 task-grouped dev folds, held out together with the in-domain fold. Each fold trains on the other in-domain folds + the other Who&When dev traces x{REPS} + wwp2_train x1 (fine-tuned model). Heads C=.3, gate C=.003, wh=.05, layer 12. Start here = argmax over steps, error traces with visible gold; Start@2 = pick is at or before the gold step and within 2. Bootstrap = paired, resampling groups, {NB} resamples. Test splits never read.", "",
      f"n error traces: {nsrc} (pooled in-domain {nsrc['APB'] + nsrc['CTB']}). oldPro = old Who&When Pro alfworld dev traces.", ""]
# ---------------- baseline
base = {s: {m: cmp(SC["ft"], Z, m, SEL[s]) for m in ("hit1", "top3", "start2", "read")} for s in SL}; J["baseline"] = base
MD += ["## v3 CV baseline vs v3 val numbers", "", "**Contamination caveat.** The fine-tuned backbone (LoRA, ft_full_s0) was trained on all in-domain train traces and the Who&When dev traces (results/ft_full_refit.md section 5: it saw them). Fine-tuned-feature CV numbers on those traces are therefore optimistic (CV Hit@1 ~.75 vs ~.55-.62 on val), while the frozen features are clean. Only the pooled val traces (rows `clean*`; not seen by the LoRA) are an honest out-of-sample check for the fine-tuned model: use them for verdicts that involve it. The per-fold heads and the Flag stack are fold-correct; the features are not. Bet b (frozen only) is unaffected.", "", "Val numbers are results/p2.md (w=1, scored on a single held-out val set / W&W fold 0, trained without val; Hit@1 / Start@2). CV rows use 4/5 of train+val for in-domain, so the in-domain fits see ~equal data; CIs are for the CV mean.", "",
       "| source | n (CV) | CV Hit@1 [95% CI] | CV Top-3 | CV Start@2 [95% CI] | val n | val Hit@1 / Start@2 |", "|---|---|---|---|---|---|---|"]
for s in SRCS + ["pooled", "clean", "clean_APB", "clean_CTB"]:
    b = base[s]; vv = VAL.get(s.replace("clean_", ""))  if s.startswith("clean_") else VAL.get(s); MD.append(f"| {s} | {b['hit1']['n']} | {f3(b['hit1']['a'])} [{b['hit1']['lo']:.3f}, {b['hit1']['hi']:.3f}] | {f3(b['top3']['a'])} | {f3(b['start2']['a'])} [{b['start2']['lo']:.3f}, {b['start2']['hi']:.3f}] | " + (f"{ {'APB': 69, 'CTB': 55, 'W&W': 43}[s.replace('clean_', '')] } | {vv[0]:.3f} / {vv[1]:.3f} |" if vv else "- | - |"))
# wwp2_dev guard (ft only)
EXD = {x["trace_id"] for x in json.load(open(f"{ROOT}/local/rows/wwp2_exclude.json"))["wwp2_dev"]}
WDC = [it for it in WD if it["t"] not in EXD]; wd = R["ft"]["wwp_dev"]
def wsc(its): return {m: float(np.mean([(lambda rk: {"hit1": rk[0] == it["gold"], "start2": rk[0] <= it["gold"] and it["gold"] - rk[0] <= 2}[m])(sorted(it["opts"], key=lambda k: -wd[it["t"]].get(k, 0))) for it in its])) for m in ("hit1", "start2")}
G = wsc(WDC); G_full = wsc(WD); J["wwp2_dev_guard"] = dict(n_dedup=len(WDC), dedup=G, n_full=len(WD), full=G_full)
MD += ["", f"wwp2_dev guard (fit on all folds, v3 recipe): de-duplicated n={len(WDC)} Hit@1 {G['hit1']:.3f}, Start@2 {G['start2']:.3f}; full dev n={len(WD)} Hit@1 {G_full['hit1']:.3f}, Start@2 {G_full['start2']:.3f} (p2.md w=1 full dev: .808 / .883). The frozen model has no wwp2 features, so bets a and b cannot be scored on wwp2_dev; any ft-only change is unaffected there by construction."]
fa = {}
for lab, fl in (("has_error", lambda t: poolf[t]["fe"] != "none"), ("run_failed", lambda t: failed(t))):
    for g in ("pooled", "APB", "CTB", "clean"):
        ts = [t for t in R["ft"]["flag"] if fl(t) is not None and (g == "pooled" or (g == "clean" and t in Tva) or SN[poolf[t]["source"]] == g)]; y = np.array([bool(fl(t)) for t in ts])
        fa[(lab, g)] = (ts, y)
def aucs_boot(lab, g, names):
    ts, y = fa[(lab, g)]; S = {nm: np.array([R["ft"]["flag"][t][nm] for t in ts]) for nm in names}; grp = np.array([gid[t] for t in ts]); ug, inv = np.unique(grp, return_inverse=True); idx = [np.where(inv == i)[0] for i in range(len(ug))]; rng = np.random.default_rng(0)
    pt = {nm: float(roc_auc_score(y, S[nm])) for nm in names}; bs = {nm: [] for nm in names}
    for _ in range(NB):
        b = np.concatenate([idx[i] for i in rng.integers(0, len(ug), len(ug))])
        if 0 < y[b].sum() < len(b):
            for nm in names: bs[nm].append(roc_auc_score(y[b], S[nm][b]))
        else:
            for nm in names: bs[nm].append(np.nan)
    return len(ts), int(y.sum()), pt, {nm: np.array(v) for nm, v in bs.items()}
def dci(bs, a, b): d = bs[a] - bs[b]; return [float(np.nanpercentile(d, 2.5)), float(np.nanpercentile(d, 97.5))]
CG_ = (.1, .3, 1, 3); FL = {}
for lab, fam in (("run_failed", ["rf"]), ("has_error", ["he_old", "he_new"])):
    names = ["gate"] + [f"{f}_C{c}" for f in fam for c in CG_]
    for g in ("pooled", "APB", "CTB", "clean"):
        n, pos, pt, bs = aucs_boot(lab, g, names); base_nm = "rf_C1" if lab == "run_failed" else "he_old_C1"
        FL[f"{lab}/{g}"] = dict(n=n, pos=pos, auroc=pt, ci={nm: [float(np.nanpercentile(bs[nm], 2.5)), float(np.nanpercentile(bs[nm], 97.5))] for nm in names},
                                diff_vs_v3={nm: [pt[nm] - pt[base_nm], *dci(bs, nm, base_nm)] for nm in names if nm != base_nm})
        if lab == "has_error": FL[f"{lab}/{g}"]["new_minus_old_same_C"] = {c: [pt[f"he_new_C{c}"] - pt[f"he_old_C{c}"], *dci(bs, f"he_new_C{c}", f"he_old_C{c}")] for c in CG_}
J["flag"] = FL; print("flag boot done", flush=True)
# ---------------- bet a
ALS = (.3, .5, .7); A_ = {}; ENS = {}
if "frozen" in R:
    fr_alone = SC["frozen"]; ENS = {al: score(mix(R["ft"]["dist"], R["frozen"]["dist"], al)) for al in ALS}
    A_ = {"frozen alone": blk(SC["frozen"], SC["ft"]), **{f"alpha={al}": blk(ENS[al], SC["ft"]) for al in ALS}}
    cvm = {al: float(ENS[al]["start2"][SEL["pooled"]].mean()) for al in ALS}; best = max(cvm, key=cvm.get); J["bet_a"] = dict(cv_mean_pooled_start2=cvm, selected_alpha=best, blocks=A_)
    MD += ["", "## Bet a: frozen + fine-tuned ensemble", "", "p = alpha * p_ft + (1-alpha) * p_frozen over step probabilities. Frozen model = same recipe on frozen layer-12 features, trained WITHOUT wwp2 (no frozen wwp2 features exist). Cells: Start@2 / Hit@1 point values; diff = model minus fine-tuned-alone with 95% CI (Start@2 | Hit@1).", "",
           "| model | " + " | ".join(f"{s} (n={NN[s]})" for s in SL) + " | pooled Start@2 diff [CI] | clean Start@2 diff [CI] |", "|---|" + "---|" * (len(SL) + 2)]
    pts = lambda S: " | ".join(f"{S['start2'][SEL[s]].mean():.3f} / {S['hit1'][SEL[s]].mean():.3f}" for s in SL)
    MD.append(f"| fine-tuned alone (v3) | {pts(SC['ft'])} | - | - |")
    for nm, S in (("frozen alone", SC["frozen"]), *((f"alpha={al}", ENS[al]) for al in ALS)): MD.append(f"| {nm} | {pts(S)} | {fd(A_[nm]['pooled']['start2'])} | {fd(A_[nm]['clean']['start2'])} |")
    MD += ["", f"CV-mean pick: alpha={best} (pooled in-domain Start@2 {cvm[best]:.3f}; picked on the same folds, so optimistic). Unselected check: alpha=.5.", ""]
    def verdict_a(nm):
        d = A_[nm]; srcloss = {s: d[s]["start2"]["diff"] for s in ("clean_APB", "clean_CTB", "W&W", "oldPro")}; ok = d["clean"]["start2"]["lo"] > 0 and all(srcloss[s] >= -.02 for s in ("clean_APB", "clean_CTB")); return ok, srcloss
    vs = {}
    for nm in (f"alpha={best}", "alpha=0.5"):
        ok, sl = verdict_a(nm); vs[nm] = dict(pass_=bool(ok), per_source_start2_diff=sl); MD.append(f"- {nm}: clean (val-only) pooled Start@2 diff {A_[nm]['clean']['start2']['diff']:+.3f}, CI lower bound {A_[nm]['clean']['start2']['lo']:+.3f}; full-CV pooled lower bound {A_[nm]['pooled']['start2']['lo']:+.3f}; per-source Start@2 diff " + ", ".join(f"{s} {v:+.3f}" for s, v in sl.items()) + f" -> {'passes' if ok else 'fails'} the rules (decided on the clean subset; W&W/oldPro features were seen by the LoRA so they are listed but cannot decide); wwp2_dev guard not measurable (no frozen wwp2 features).")
    keep_a = all(v["pass_"] for v in vs.values()); J["bet_a"].update(verdicts=vs, keep=bool(keep_a)); MD += ["", f"**Verdict a: {'KEEP (needs the frozen model run on every trace at inference; wwp2 guard unverified)' if keep_a else 'DROP'}** (keep requires both the selected alpha and alpha=.5 to pass)."]
# ---------------- bet b
if "ml3" in R:
    B_ = {k: blk(SC[k], SC["frozen"]) for k in ("ml3", "ml4") if k in SC}; J["bet_b"] = dict(layers_in_cache=layers, blocks=B_)
    MD += ["", "## Bet b: multi-layer features on frozen features", "", f"Frozen cache holds layers {layers}; layers 6 and 9 do not exist, so concatenations are ml3 = {{12,16,20}} and ml4 = {{12,16,20,24}} (hidden weight wh scaled by 1/sqrt(#layers); gate C unchanged). Frozen layer 12 alone is the reference. Start@2 / Hit@1.", "",
           "| features | " + " | ".join(SL) + " | pooled Start@2 diff vs L12 [CI] | pooled Hit@1 diff [CI] |", "|---|" + "---|" * (len(SL) + 2), f"| frozen L12 | {pts(SC['frozen'])} | - | - |"]
    for k, nm in (("ml3", "frozen {12,16,20}"), ("ml4", "frozen {12,16,20,24}")):
        if k in B_: MD.append(f"| {nm} | {pts(SC[k])} | {fd(B_[k]['pooled']['start2'])} | {fd(B_[k]['pooled']['hit1'])} |")
    helps = {k: bool(B_[k]["pooled"]["start2"]["lo"] > 0 and all(B_[k][s]["start2"]["diff"] >= -.02 for s in SRCS + ["clean_APB", "clean_CTB"])) for k in B_}; J["bet_b"]["helps"] = helps
    MD += ["", "**Verdict b: " + ("HELPS on frozen features: " + ", ".join(k for k, v in helps.items() if v) if any(helps.values()) else "does not help (pooled Start@2 CI includes 0 or a source loses > .02)") + ".** wwp2_dev guard not measurable (frozen only). The fine-tuned model has only layer 12 (ft_full_s0 'last' features), so a win would need a GPU re-extraction (step 3b)."]
# ---------------- bet c
MD += ["", "## Bet c: Flag stack tuning (fine-tuned model, fold-correct stack, in-domain OOF)", "", "AUROC point [95% group-bootstrap CI]; diff vs v3 stack (C=1, has-error stack = old: gate + TF-IDF(run-failed) + log n_steps + CTB). 'he_new' = second has-error stack with the TF-IDF last-2 logit trained on has-error.", ""]
for lab in ("run_failed", "has_error"):
    fam = ["rf"] if lab == "run_failed" else ["he_old", "he_new"]
    MD += [f"**{lab}**", "", "| score | " + " | ".join(f"{g} (n={FL[f'{lab}/{g}']['n']}, pos={FL[f'{lab}/{g}']['pos']})" for g in ("pooled", "APB", "CTB", "clean")) + " | pooled diff vs v3 [CI] | clean diff vs v3 [CI] |", "|---|---|---|---|---|---|---|"]
    for nm in ["gate"] + [f"{f}_C{c}" for f in fam for c in CG_]:
        cells = " | ".join(f"{FL[f'{lab}/{g}']['auroc'][nm]:.3f} [{FL[f'{lab}/{g}']['ci'][nm][0]:.3f}, {FL[f'{lab}/{g}']['ci'][nm][1]:.3f}]" for g in ("pooled", "APB", "CTB", "clean")); dd = FL[f"{lab}/pooled"]["diff_vs_v3"].get(nm); dc = FL[f"{lab}/clean"]["diff_vs_v3"].get(nm)
        MD.append(f"| {nm}{' (v3)' if nm in ('rf_C1', 'he_old_C1') else ''} | {cells} | {('%+.3f [%+.3f, %+.3f]' % tuple(dd)) if dd else '-'} | {('%+.3f [%+.3f, %+.3f]' % tuple(dc)) if dc else '-'} |")
    MD.append("")
bestC = {}; vc = {}
for lab, fam in (("run_failed", "rf"), ("has_error", "he_old"), ("has_error_new", "he_new")):
    L_ = lab.replace("_new", ""); bc = max(CG_, key=lambda c: FL[f"{L_}/pooled"]["auroc"][f"{fam}_C{c}"]); bestC[lab] = bc; b0 = "rf_C1" if fam == "rf" else "he_old_C1"; nm = f"{fam}_C{bc}"
    d = {g: ([FL[f"{L_}/{g}"]["auroc"][nm] - FL[f"{L_}/{g}"]["auroc"][b0]] + (FL[f"{L_}/{g}"]["diff_vs_v3"].get(nm, [0, 0, 0])[1:])) for g in ("pooled", "APB", "CTB")}
    ok = d["pooled"][1] > 0 and all(d[g][0] >= -.02 for g in ("APB", "CTB")); vc[lab] = dict(best_C=bc, diffs=d, pass_=bool(ok))
    MD.append(f"- {lab}: best C by CV mean = {bc}; vs v3 (rf_C1 / he_old_C1) pooled {d['pooled'][0]:+.3f} [{d['pooled'][1]:+.3f}, {d['pooled'][2]:+.3f}], APB {d['APB'][0]:+.3f}, CTB {d['CTB'][0]:+.3f} -> {'KEEP' if ok else 'DROP (CI includes 0 or a source loses > .02)'}")
J["bet_c"] = dict(best_C=bestC, verdicts=vc)
x = FL["has_error/CTB"]; MD += ["", f"CTB has-error check: gate alone {x['auroc']['gate']:.3f}, old stack C=1 {x['auroc']['he_old_C1']:.3f}, new stack C=1 {x['auroc']['he_new_C1']:.3f}. New minus old on CTB (C=1): {x['new_minus_old_same_C'][1][0]:+.3f} [{x['new_minus_old_same_C'][1][1]:+.3f}, {x['new_minus_old_same_C'][1][2]:+.3f}]; pooled: {FL['has_error/pooled']['new_minus_old_same_C'][1][0]:+.3f} [{FL['has_error/pooled']['new_minus_old_same_C'][1][1]:+.3f}, {FL['has_error/pooled']['new_minus_old_same_C'][1][2]:+.3f}]. (Val reference, ft_ship_v3_val.md: has-error CTB gate .743 -> stack .728; run-failed pooled gate .729 -> stack .797.)", "",
       f"Flag changes do not touch Start here, so the wwp2_dev guard is unaffected."]
keep_any = [k for k, v in vc.items() if v["pass_"]]
ship = "keep v3" if not (J.get("bet_a", {}).get("keep") or any(J.get("bet_b", {}).get("helps", {}).values()) or keep_any) else "see verdicts"
J["ship_candidate"] = ship; MD += ["", "## Decision", "", f"Ship candidate: **{ship}**" + ("" if ship == "keep v3" else f" (a keep={J.get('bet_a', {}).get('keep')}, b helps={J.get('bet_b', {}).get('helps')}, c keeps={keep_any}; best C {bestC})")]
json.dump(J, open(f"{ROOT}/results/cv_v3.json", "w"), indent=1, default=float); open(f"{ROOT}/results/cv_v3.md", "w", encoding="utf8").write("\n".join(MD) + "\n"); print("\n".join(MD)); print("secs", round(time.time() - T00))
