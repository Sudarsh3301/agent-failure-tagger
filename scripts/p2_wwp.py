"""P2: add Who&When Pro (wwp2_train, minus old-test task leaks) to the head fit, then cheap head variants on cached fine-tuned features. CPU.
Val / W&W fold 0 / wwp2_dev only; test.jsonl rows are read only for the leak check (task text), never scored. -> results/p2.{md,json}"""
import os, sys, json, re, time, pickle, argparse, collections
ap = argparse.ArgumentParser(); ap.add_argument("--wpkl", default="~/afm/runs/ft_full_s0/feats_last_cap8192_wwp2.pkl"); ap.add_argument("--out", default="p2")
ap.add_argument("--ws", default="0,1,3"); ap.add_argument("--base-w", type=int, default=-1); ARGS = ap.parse_args(); sys.argv = sys.argv[:1]
D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, D)
exec(compile(open(f"{D}/probe_p2.py", encoding="utf8").read().split("res = {}")[0], "probe_p2_setup", "exec"))  # PF E ROOT REPS Ttr Tdev tids okt fold states rv np
import torch, scipy.sparse as sp, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from baselines import parse_steps
torch.set_num_threads(max(1, (os.cpu_count() or 4) - 1)); T00 = time.time()
SRC = {"agentprocessbench": "APB", "codetracebench": "CTB"}; SIDX = {"agentprocessbench": 0, "codetracebench": 1, "who_and_when": 2, "who_and_when_pro": 3}
sig = lambda z: 1 / (1 + np.exp(-z)); WH, C, CG = 0.05, 0.3, 0.003
# ---------- data
Tva = PF.ld("val")["traces"]
Fo = pickle.load(open(os.path.expanduser("~/afm/runs/ft_full_s0/feats_last_cap8192.pkl"), "rb"))["feats"]
Zw = pickle.load(open(os.path.expanduser(ARGS.wpkl), "rb")); WF = Zw["feats"]
ftT = lambda T, ids, F: {t: {**T[t], "ks": F[t][0], "X": F[t][1].astype(np.float16)[None]} for t in ids}
trn_dev = [t for t in tids if t in okt and fold[t] != 0]; f0 = [t for t in tids if t in okt and fold[t] == 0]
Ttr_f = ftT(Ttr, list(Ttr), Fo); Td_f = ftT(Tdev, trn_dev + f0, Fo); Tv_f = ftT(Tva, list(Tva), Fo)
FEv = [r for r in rv if r["_meta"]["qtype"] == "first_error_step"]
opts_of = lambda r: [int(o) for o in r["questions"]["first_error_step"]["criteria"] if o != "none"]
WT, WD = {}, []
for s in ("wwp2_train", "wwp2_dev"):
    for r in PF.rows_of(s):
        m = r["_meta"]; t = m["trace_id"]
        if t not in WF or m["answer"] == "none" or m["cut_gold"] or int(m["answer"]) not in WF[t][0]: continue
        WT[t] = dict(ks=WF[t][0], X=WF[t][1].astype(np.float16)[None], fe=int(m["answer"]), se={}, source="who_and_when_pro", group=m["group"], split=s); states[t] = r["state"]
        if s == "wwp2_dev": WD.append(dict(group="WWP dev", t=t, opts=opts_of(r), gold=int(m["answer"]), n=m["n_steps"], fw=m["subset"]))
wtrain = [t for t in WT if WT[t]["split"] == "wwp2_train"]; print("wwp train", len(wtrain), "dev", len(WD), flush=True)
for r in PF.rows_of("val"): states.setdefault(r["_meta"]["trace_id"], r["state"])
SRCN = {"agentprocessbench": "APB", "codetracebench": "CTB"}
ITEMS = []
for r in FEv:
    m = r["_meta"]
    if m["answer"] == "none" or m["cut_gold"]: continue
    ITEMS.append(dict(group=SRCN[m["source"]] + " val", t=m["trace_id"], opts=opts_of(r), gold=int(m["answer"]), n=m["n_steps"]))
ITEMS += [dict(group="W&W fold0", t=t, opts=list(Td_f[t]["ks"]), gold=int(Tdev[t]["fe"]), n=len(Td_f[t]["ks"])) for t in f0] + WD
GROUPS = ["APB val", "CTB val", "W&W fold0", "WWP dev"]
EV = {**Tv_f, **{t: Td_f[t] for t in f0}, **{t: WT[t] for t in WT if WT[t]["split"] == "wwp2_dev"}}
for t in f0: EV[t] = Td_f[t]
# ---------- prep(w): training set, tf-idf, gate
ctxf = lambda X: (lambda n, pad: np.hstack([X, pad[0:n], pad[2:n + 2], pad[3:n + 3]]))(len(X), np.vstack([np.zeros((1, X.shape[1]), X.dtype), X, np.zeros((2, X.shape[1]), X.dtype)]))
class Prep: pass
def prep(w):
    P_ = Prep(); P_.w = w; ents = [(t, t) for t in Ttr_f]; TB = dict(Ttr_f)
    for t in trn_dev: TB[t] = Td_f[t]; ents += [(t, t)] + [(f"{t}#r{i}", t) for i in range(REPS - 1)]
    if w > 0:
        for t in wtrain: TB[t] = WT[t]; ents += [(t, t)] + [(f"{t}#w{i}", t) for i in range(w - 1)]
    P_.ents, P_.TB = ents, TB; P_.PS = {b: parse_steps(states[b]) for b in TB}
    P_.txt = lambda b, k: (P_.PS[b][k][0] + " || " + P_.PS[b][k][1]) if k in P_.PS[b] else ""
    P_.vs = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=50000, sublinear_tf=True).fit([P_.txt(b, k) for _, b in ents for k in TB[b]["ks"]])
    P_.Sb = {b: P_.vs.transform([P_.txt(b, k) for k in TB[b]["ks"]]) for b in TB}
    for t in EV:
        if t not in P_.Sb:
            ps = parse_steps(states[t]); P_.Sb[t] = P_.vs.transform([(ps[k][0] + " || " + ps[k][1]) if k in ps else "" for k in EV[t]["ks"]])
    gt = [(k, b) for k, b in ents if TB[b]["fe"] is not None]; yg = np.array([PF.P.gold_fe(TB[b]) is not None for _, b in gt])
    Mg = np.stack([TB[b]["X"][0].astype(np.float32).mean(0) for _, b in gt]); P_.scG = StandardScaler().fit(Mg); P_.mG = LogisticRegression(C=CG, max_iter=300).fit(P_.scG.transform(Mg), yg)
    P_.gate = lambda t: float(sig(P_.mG.decision_function(P_.scG.transform(EV[t]["X"][0].astype(np.float32).mean(0)[None]))[0]))
    return P_
def rows_idx(T, b, softmax):  # steps used for training from base trace b
    ks, fe = T[b]["ks"], T[b]["fe"]
    if softmax: return [i for i in range(len(ks))], ks.index(int(fe))
    ii = [i for i, k in enumerate(ks) if fe == "none" or k <= int(fe)]
    return ii, [int(fe != "none" and ks[i] == int(fe)) for i in ii]
oh_of = lambda src: np.eye(4, dtype=np.float32)[SIDX[src]]
# ---------- heads: each returns dist(t) -> P(first=k) over EV[t]["ks"]
def head_sk(P_, oh=False):   # exact PF.fit first-error head (sklearn LR on tf-idf + scaled hidden), optional per-source one-hot intercepts
    h, s, y, o = [], [], [], []
    for key, b in P_.ents:
        if P_.TB[b]["fe"] is None: continue
        ii, yy = rows_idx(P_.TB, b, False); h.append(P_.TB[b]["X"][0].astype(np.float32)[ii]); s.append(P_.Sb[b][ii]); y += yy; o.append(np.tile(oh_of(P_.TB[b]["source"]), (len(ii), 1)))
    h, s, y, o = np.concatenate(h), sp.vstack(s).tocsr(), np.array(y), np.concatenate(o); sc = StandardScaler().fit(h)
    mk = lambda S, H, O: sp.hstack([S, sp.csr_matrix(sc.transform(H) * WH)] + ([sp.csr_matrix(O)] if oh else [])).tocsr()
    m = LogisticRegression(C=C, max_iter=300).fit(mk(s, h, o), y)
    def dist(t):
        H = EV[t]["X"][0].astype(np.float32); d = PF.P.first_dist(m.decision_function(mk(P_.Sb[t], H, np.tile(oh_of(EV[t]["source"]), (len(H), 1)))), None); return d / d.sum()
    return dist
def head_torch(P_, softmax=False, ctx=False):   # same objective in torch (weights instead of replicates); softmax = listwise over all steps of error traces, no 'none'
    wt = collections.Counter(b for _, b in P_.ents); Xs, S, Y, W, G = [], [], [], [], []; g0 = 0
    for b, c in wt.items():
        if P_.TB[b]["fe"] is None or (softmax and P_.TB[b]["fe"] == "none"): continue
        ii, yy = rows_idx(P_.TB, b, softmax); X = P_.TB[b]["X"][0].astype(np.float32); X = ctxf(X) if ctx else X
        Xs.append(X[ii]); S.append(P_.Sb[b][ii]); W += [c] * len(ii); G += [g0] * len(ii); Y += ([0] * len(ii)) if softmax else yy
        if softmax: Y[-len(ii) + yy] = 1
        g0 += 1
    H = np.concatenate(Xs); S = sp.vstack(S).tocsr(); Y = np.array(Y, np.float32); W = np.array(W, np.float32); G = np.array(G); del Xs
    mu = np.average(H, 0, W); sd = np.sqrt(np.average((H - mu) ** 2, 0, W)); sd[sd == 0] = 1; H -= mu; H /= sd; H *= WH
    tS = lambda S_: (lambda c: torch.sparse_coo_tensor(np.vstack([c.row, c.col]), c.data.astype(np.float32), c.shape).coalesce())(S_.tocoo())
    St, Ht, Yt, Wt, Gt = tS(S), torch.from_numpy(H), torch.from_numpy(Y), torch.from_numpy(W), torch.from_numpy(G)
    ws = torch.zeros(S.shape[1], requires_grad=True); wh_ = torch.zeros(H.shape[1], requires_grad=True); b0 = torch.zeros(1, requires_grad=True); ps = [ws, wh_, b0]
    sc = lambda St_, Ht_: torch.sparse.mm(St_, ws[:, None])[:, 0] + Ht_ @ wh_ + b0
    Wsum = Wt.sum() if not softmax else None; ng = int(G.max()) + 1
    gw = torch.zeros(ng).scatter_add_(0, Gt, Wt) / torch.bincount(Gt, minlength=ng).float() if softmax else None   # per-trace weight
    def loss():
        z = sc(St, Ht)
        if softmax:
            m = torch.full((ng,), -1e30).scatter_reduce(0, Gt, z, "amax"); lse = torch.log(torch.zeros(ng).scatter_add(0, Gt, torch.exp(z - m[Gt]))) + m
            data = (gw * (lse - torch.zeros(ng).scatter_add(0, Gt, z * Yt))).sum() / gw.sum()
        else: data = (Wt * torch.nn.functional.binary_cross_entropy_with_logits(z, Yt, reduction="none")).sum() / Wsum
        return data + (ws ** 2).sum() / (2 * C * (gw.sum() if softmax else Wsum)) + (wh_ ** 2).sum() / (2 * C * (gw.sum() if softmax else Wsum))
    opt = torch.optim.LBFGS(ps, lr=1, max_iter=150, history_size=10, line_search_fn="strong_wolfe", tolerance_grad=1e-6, tolerance_change=1e-9)
    def cl(): opt.zero_grad(); l = loss(); l.backward(); return l
    opt.step(cl); print("  torch head final loss", float(loss()), flush=True)
    def dist(t):
        X = EV[t]["X"][0].astype(np.float32); X = ctxf(X) if ctx else X; Xn = (X - mu) / sd * WH
        with torch.no_grad(): z = sc(tS(P_.Sb[t]), torch.from_numpy(Xn.astype(np.float32))).numpy()
        if softmax: e = np.exp(z - z.max()); return e / e.sum()
        d = PF.P.first_dist(z, None); return d / d.sum()
    return dist
# ---------- evaluation
rawf = {}
for s in ("bfcl", "gaia_dev", "hotpotqa", "tau2"):
    for l in open(f"{ROOT}/local/data/AgentProcessBench/{s}/test.jsonl", encoding="utf8"):
        j = json.loads(l); rawf[f"apb/{s}/{j['query_index']}/{j['sample_index']}"] = int(j["final_label"])
man = pd.read_parquet(f"{ROOT}/local/data/CodeTraceBench/bench_manifest.full.parquet"); ctbf = {"ctb/" + a: (not bool(b)) for a, b in zip(man.traj_id, man.solved)}
def failed(t):
    if t.startswith("apb/"): v = rawf.get(t); return None if v is None or v == 0 else v == -1
    return ctbf.get(t)
def evaluate(P_, dist):
    res = {}; per = {"hit1": [], "top3": [], "start2": [], "read": []}
    for it in ITEMS:
        t = it["t"]; d = dist(t); ks = EV[t]["ks"]; dd = dict(zip(ks, d))
        g = min(max(P_.gate(t), 1e-4), 1 - 1e-4) if it["group"].endswith("val") else 1 - 1e-4
        rk = sorted(it["opts"], key=lambda k: -max(g * float(dd.get(k, 0)), 1e-6)); s = rk[0]; go = it["gold"]
        per["hit1"].append(s == go); per["top3"].append(go in rk[:3]); per["start2"].append(s <= go and go - s <= 2); per["read"].append(go - s + 1 if s <= go else it["n"])
    per = {k: np.array(v, float) for k, v in per.items()}; gi = lambda g: np.array([it["group"] == g for it in ITEMS])
    for g in GROUPS + ["val"]:
        mk = np.array([it["group"].endswith("val") for it in ITEMS]) if g == "val" else gi(g); res[g] = {"n": int(mk.sum()), **{k: float(v[mk].mean()) for k, v in per.items()}}
    res["wwp_fw"] = {}
    for fw in sorted({it["fw"] for it in WD}):
        mk = np.array([it.get("fw") == fw for it in ITEMS]); res["wwp_fw"][fw] = {"n": int(mk.sum()), "hit1": float(per["hit1"][mk].mean()), "start2": float(per["start2"][mk].mean())}
    vt = [t for t in Tva if Tva[t]["fe"] is not None]; sc_ = {t: P_.gate(t) for t in vt}; res["flag"] = {}
    for ln, lab in (("has_error", lambda t: Tva[t]["fe"] != "none"), ("run_failed", failed)):
        for gname in ("APB", "CTB", "pooled"):
            ts = [t for t in vt if lab(t) is not None and (gname == "pooled" or SRC[Tva[t]["source"]] == gname)]; y = [bool(lab(t)) for t in ts]
            res["flag"][f"{ln}/{gname}"] = float(roc_auc_score(y, [sc_[t] for t in ts])) if len(set(y)) == 2 else None
    return res, per["start2"]
CFG, S2, PREP = {}, {}, {}
def run(name, w, mkhead):
    t0 = time.time()
    if w not in PREP: PREP[w] = prep(w)
    P_ = PREP[w]; dist = mkhead(P_); r, s2 = evaluate(P_, dist); r["secs"] = time.time() - t0; r["w"] = w; CFG[name], S2[name] = r, s2
    print(f"{name}: " + " | ".join(f"{g} {r[g]['hit1']:.3f}/{r[g]['start2']:.3f}" for g in GROUPS) + f"  flag {r['flag']['run_failed/pooled']:.3f}  ({r['secs']:.0f}s)", flush=True)
RB = json.load(open(f"{ROOT}/results/eval_v3.json"))["wwp_rules"]; BAR = RB["ALL (dev-weighted)"]["dev_start2"]
def keep(name, ref):   # keep rule: no >.02 Start@2 loss vs ref on APB val, CTB val, fold 0; WWP dev pooled Start@2 beats the rule bar
    lo = {g: CFG[name][g]["start2"] - CFG[ref][g]["start2"] for g in GROUPS[:3]}; return all(v >= -.02 for v in lo.values()) and CFG[name]["WWP dev"]["start2"] > BAR, lo
WS = [int(x) for x in ARGS.ws.split(",")]
for w in WS: run(f"w={w}", w, head_sk)
ok = [w for w in WS if w > 0 and keep(f"w={w}", "w=0")[0]]; cand = ok or [w for w in WS if w > 0]
bw = ARGS.base_w if ARGS.base_w >= 0 else max(cand, key=lambda w: CFG[f"w={w}"]["WWP dev"]["start2"]); BASE = f"w={bw}"; print("base config", BASE, "keep-rule passers", ok, flush=True)
run(f"{BASE} torch control", bw, lambda P_: head_torch(P_))
run(f"{BASE} +(a) softmax error-only", bw, lambda P_: head_torch(P_, softmax=True))
run(f"{BASE} +(b) neighbour ctx", bw, lambda P_: head_torch(P_, ctx=True))
run(f"{BASE} +(c) source intercepts", bw, lambda P_: head_sk(P_, oh=True))
helps = [v for v in "abc" if CFG[[n for n in CFG if f"+({v})" in n][0]]["WWP dev"]["start2"] - CFG[BASE]["WWP dev"]["start2"] >= .01 and keep([n for n in CFG if f"+({v})" in n][0], BASE)[0] or False]
helps = []
for v in "abc":
    n = [n for n in CFG if f"+({v})" in n][0]; gain = CFG[n]["WWP dev"]["start2"] - CFG[BASE]["WWP dev"]["start2"]; ok_, _ = keep(n, BASE)
    if gain >= .01 and ok_: helps.append(v)
print("variants that help:", helps, flush=True)
if len(helps) >= 2 and "c" not in helps or len(helps) >= 2:
    hh = [v for v in helps if v != "c"] or helps   # (c) only matters for the sklearn survival head; torch combos use a/b
    if len(hh) >= 2: run(f"{BASE} +(" + "+".join(hh) + ") combined", bw, lambda P_: head_torch(P_, softmax="a" in hh, ctx="b" in hh))
# ---------- bootstrap (paired by trace, 2000 resamples)
rng = np.random.default_rng(0); gidx = {"val (APB+CTB pooled)": np.array([i for i, it in enumerate(ITEMS) if it["group"].endswith("val")]), "W&W fold 0": np.array([i for i, it in enumerate(ITEMS) if it["group"] == "W&W fold0"])}
CI = {}
for gn, ix in gidx.items():
    R_ = rng.integers(0, len(ix), (2000, len(ix)))
    for refn in ("w=0", BASE):
        for n in CFG:
            if n == refn: continue
            dv = (S2[n][ix] - S2[refn][ix])[R_].mean(1); CI.setdefault(gn, {})[f"{n} vs {refn}"] = [float((S2[n][ix] - S2[refn][ix]).mean()), float(np.percentile(dv, 2.5)), float(np.percentile(dv, 97.5))]
# ---------- verdict: best config = highest WWP dev Start@2 among those passing keep rule vs w=0
passers = [n for n in CFG if n != "w=0" and "torch control" not in n and keep(n, "w=0")[0]]
best = max(passers, key=lambda n: CFG[n]["WWP dev"]["start2"]) if passers else "w=0"
out = dict(leak_dropped=Zw.get("leak_dropped"), extract_secs=Zw.get("secs"), extract_n=Zw.get("n"), n_wwp_train=len(wtrain), n_wwp_dev=len(WD), bar=BAR, base=BASE, best=best, helps=helps, cfg=CFG, ci=CI, rule_bar=RB, total_secs=time.time() - T00)
json.dump(out, open(f"{ROOT}/results/{ARGS.out}.json", "w"), indent=1, default=float)
f = lambda x: "-" if x is None else f"{x:.3f}"; cell = lambda n, g: f"{CFG[n][g]['hit1']:.3f} / {CFG[n][g]['start2']:.3f}"
L = [f"# P2: Who&When Pro training data + cheap head variants (scripts/p2_wwp.py, 20 Dec 2026)", "",
     f"Features: fine-tuned backbone `ft_full_s0` (tag last, cap 8192, fla conv, default render), layer 12 mean-pooled. Head recipe C=.3, CG=.003, wh=.05; train = in-domain train + Who&When dev folds 1-4 x7 + wwp2_train x w (replication). Scored on in-domain val, W&W fold 0, wwp2_dev only; `test.jsonl` read for task text only (leak check). Start here = argmax over steps, error traces only; cells are Hit@1 / Start@2.", "",
     "## Leak check and timing", "",
     f"- Old Who&When Pro test traces: 311 (alfworld, 119 distinct task texts). Exact TASK-text matches: **{Zw.get('leak_dropped')} of 4,486 wwp2_train traces dropped** (all alfagent: every alfagent train trace shares a task with the old test set); wwp2_dev has 29 alfagent matches, kept for scoring only (never trained on). Training used {len(wtrain)} wwp2_train traces, scored {len(WD)} dev traces.",
     f"- Extraction: {Zw.get('n')} traces (wwp2_train minus leaks + wwp2_dev) in {Zw.get('secs', 0):.0f} s ({Zw.get('secs', 0) / max(Zw.get('n', 1), 1):.3f} s/trace); no subsetting needed (smoke test 50 traces: 0.148 s/trace, projected 12 min).",
     f"- Head fits + eval: {out['total_secs']:.0f} s total; per config seconds in the json.", "",
     f"## Configurations (Hit@1 / Start@2; WWP rule bar: pooled dev Start@2 = {BAR:.3f}, Hit@1 = {RB['ALL (dev-weighted)']['dev_hit1']:.3f})", "",
     "| config | n steps read APB/CTB/WW0/WWP | APB val | CTB val | W&W fold 0 | WWP dev pooled | Flag AUROC run-failed pooled (APB/CTB) | keep rule vs w=0 |", "|---|---|---|---|---|---|---|---|"]
for n in CFG:
    r = CFG[n]; kp = keep(n, "w=0")[0] if n != "w=0" else "-"
    L.append(f"| {n} | " + " / ".join(f"{r[g]['read']:.1f}" for g in GROUPS) + f" | {cell(n,'APB val')} | {cell(n,'CTB val')} | {cell(n,'W&W fold0')} | {cell(n,'WWP dev')} | {f(r['flag']['run_failed/pooled'])} ({f(r['flag']['run_failed/APB'])}/{f(r['flag']['run_failed/CTB'])}) | {kp} |")
L += ["", "Top-3 (APB val / CTB val / W&W fold 0 / WWP dev): " + "; ".join(f"{n}: " + " / ".join(f"{CFG[n][g]['top3']:.3f}" for g in GROUPS) for n in CFG), "",
      f"n items: APB val {CFG['w=0']['APB val']['n']}, CTB val {CFG['w=0']['CTB val']['n']}, fold 0 {CFG['w=0']['W&W fold0']['n']}, WWP dev {CFG['w=0']['WWP dev']['n']}. Keep rule: Start@2 loss <= .02 vs the reference on APB val, CTB val and fold 0, and WWP dev pooled Start@2 above the rule bar. Variants are judged against `{BASE}` (sklearn head); the torch control is the same objective in torch, the right reference for (a)/(b). A variant 'helps' if WWP dev Start@2 gains >= .01 over `{BASE}` and the keep rule holds. Helps: {helps or 'none'}.", "",
      f"## WWP dev per framework, best config: `{best}` vs best train-fitted rule", "", "| framework | n dev | rule | rule Hit@1 | rule Start@2 | model Hit@1 | model Start@2 | model - rule Start@2 |", "|---|---|---|---|---|---|---|---|"]
for fw, v in CFG[best]["wwp_fw"].items():
    rb = RB[fw]; L.append(f"| {fw} | {v['n']} | {rb['rule']} | {f(rb['dev_hit1'])} | {f(rb['dev_start2'])} | {f(v['hit1'])} | {f(v['start2'])} | {v['start2'] - rb['dev_start2']:+.3f} |")
L.append(f"| ALL (pooled) | {CFG[best]['WWP dev']['n']} | - | {f(RB['ALL (dev-weighted)']['dev_hit1'])} | {f(BAR)} | {f(CFG[best]['WWP dev']['hit1'])} | {f(CFG[best]['WWP dev']['start2'])} | {CFG[best]['WWP dev']['start2'] - BAR:+.3f} |")
L += ["", "## Paired bootstrap on Start@2 (by trace, 2000 resamples): delta [95% CI]", ""]
for gn in CI:
    L += [f"**{gn}** (n={len(gidx[gn])})", "", "| comparison | delta Start@2 [95% CI] |", "|---|---|"] + [f"| {k} | {v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}] |" for k, v in CI[gn].items()] + [""]
open(f"{ROOT}/results/{ARGS.out}.md", "w", encoding="utf8").write("\n".join(L) + "\n"); print("\n".join(L))
