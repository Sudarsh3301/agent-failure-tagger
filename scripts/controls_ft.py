"""Fine-tune controls on cached layer-12 features (no backbone forward pass). python controls_ft.py -> results/ft_controls.{md,json}
Training data = train_p3.py's: in-domain train + dev folds 1-4. Fold 0 = OOD monitor. Val (all 180) per source + fold 0.
(a) hidden-only LR heads (train_p3 head init = fine-tune step 0); (b) F-recipe (hidden+TF-IDF, dev x7) minus fold 0;
(c) heads-only: train_p3's loss/optimiser on cached features, planned-run schedule, seeds 0,1,2. Test halves are never scored."""
import os, sys, json, time, math, random, collections
import numpy as np, torch, torch.nn as nn
D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, D); sys.argv = sys.argv[:1]
exec(compile(open(f"{D}/probe_p2.py", encoding="utf8").read().split("res = {}")[0], "probe_p2_setup", "exec"))  # Tdev, fold, okt, states, tids, src_of, PF, E, ROOT, Ttr, layers, REPS, rv, dev_fe
import probe as P
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
WH = PF.WH; li = layers.index(PF.LAYER); sig = lambda z: 1 / (1 + np.exp(-z)); T0 = time.time()
Tva = PF.ld("val")["traces"]; SRCS = ("agentprocessbench", "codetracebench"); NB = 2000
trn_dev = [t for t in tids if t in okt and fold[t] != 0]; ood_dev = [t for t in tids if t in okt and fold[t] == 0]
print(f"train {len(Ttr)} dev-train {len(trn_dev)} fold0 {len(ood_dev)} val traces {len(Tva)}", flush=True)

# ---------------- (a) head init, identical to train_p3.py
def fold_lr(X, y, C, scale, w=None):
    sc = StandardScaler().fit(X); m = LogisticRegression(C=C, max_iter=300).fit(sc.transform(X) * scale, y, sample_weight=w)
    W = m.coef_[0] * scale / sc.scale_; return W.astype(np.float32), float(m.intercept_[0] - (W * sc.mean_).sum())

def fit_heads(Tall, perm=None):
    base = lambda t: t.split("#")[0]; wt = lambda t: REPS if base(t) in Tdev else 1
    A, B = P.step_table(Tall, li); XA, yA, tA, _ = P.arr(A); XB, yB, tB, _ = P.arr(B)
    gt = [t for t in Tall if Tall[t]["fe"] is not None]; Mg = np.stack([Tall[t]["X"][li].astype(np.float32).mean(0) for t in gt]); yg = np.array([P.gold_fe(Tall[t]) is not None for t in gt])
    wB_ = np.array([wt(t) for t in tB], float); wG_ = np.array([wt(t) for t in gt], float)
    if perm is not None:
        r = np.random.default_rng(perm); pa, pb, pg = r.permutation(len(yA)), r.permutation(len(yB)), r.permutation(len(yg))
        XA, yA, XB, yB, wB_, Mg, yg, wG_ = XA[pa], yA[pa], XB[pb], yB[pb], wB_[pb], Mg[pg], yg[pg], wG_[pg]
    wA, bA = fold_lr(XA, yA, 1, WH); wB, bB = fold_lr(XB, yB, 1, WH, wB_); wG, bG = fold_lr(Mg, yg, .01, 1.0, wG_)
    return dict(Wstep=np.stack([wA, wB]), bstep=np.array([bA, bB], np.float32), wG=wG, bG=bG, pos_w=float((1 - yA.mean()) / yA.mean()))

Tall = {**Ttr, **{t: Tdev[t] for t in trn_dev}}
t0 = time.time(); H_A = fit_heads(Tall); print("(a) fit", round(time.time() - t0), "s pos_w", round(H_A["pos_w"], 2), flush=True)

# ---------------- prediction plumbing (same clipping/flooring as probe_final.predict)
def np_fn(h, T):
    def fn(t):
        V = T[t]["X"][li].astype(np.float32); S = V @ h["Wstep"].T + h["bstep"]; d = P.first_dist(S[:, 1], None); d = d / d.sum()
        return T[t]["ks"], S[:, 0], d, float(sig(V.mean(0) @ h["wG"] + h["bG"]))
    return fn

def make_preds(T, rows, fn):
    cache, out = {}, {}
    for r in rows:
        m = r["_meta"]; t = m["trace_id"]; q = next(iter(r["questions"].values()))
        if t not in cache: cache[t] = fn(t)
        ks, e, dist, g = cache[t]
        if m["qtype"] == "step_is_error":
            k = int(m["id"].rsplit("/", 1)[1]); out[m["id"]] = {"id": m["id"], "p_true": float(sig(e[ks.index(k)])) if k in ks else .5}; continue
        g = min(max(g, 1e-4), 1 - 1e-4); pr = {str(k): g * float(v) for k, v in zip(ks, dist)}; pr["none"] = 1 - g
        p = {o: max(pr.get(o, 0.0), 1e-6) for o in q["criteria"]}; z = sum(p.values()); out[m["id"]] = {"id": m["id"], "probs": {o: v / z for o, v in p.items()}}
    return out

FE = [r for r in rv if r["_meta"]["qtype"] == "first_error_step" and not r["_meta"]["cut_gold"]]
SE = [r for r in rv if r["_meta"]["qtype"] == "step_is_error" and not r["_meta"]["cut_gold"]]
fe_src = np.array([r["_meta"]["source"] for r in FE]); se_src = np.array([r["_meta"]["source"] for r in SE])
gid = {g: i for i, g in enumerate(sorted({r["_meta"]["group"] for r in FE + SE}))}; G = len(gid)
fe_gi = np.array([gid[r["_meta"]["group"]] for r in FE]); se_gi = np.array([gid[r["_meta"]["group"]] for r in SE])
fe_y = np.array([next(iter(r["questions"].values()))["label"] != "none" for r in FE]); se_y = np.array([bool(next(iter(r["questions"].values()))["label"]) for r in SE])
print("val rows: first-error", len(FE), {s: int((fe_src == s).sum()) for s in SRCS}, "step", len(SE), {s: int((se_src == s).sum()) for s in SRCS}, "groups", G, flush=True)

def arrays(preds):
    st = [E.row_stats(r, preds[r["_meta"]["id"]]) for r in FE]
    return dict(nll=np.array([s["nll"] for s in st]), hit=np.array([s["hit"] for s in st], float), pn=np.array([s["pred_none"] for s in st], float),
                gate=np.array([1 - preds[r["_meta"]["id"]]["probs"]["none"] for r in FE]), sp=np.array([preds[r["_meta"]["id"]]["p_true"] for r in SE]))

def auc(y, p, w):
    k = w > 0
    return roc_auc_score(y[k], p[k], sample_weight=w[k]) if 0 < y[k].sum() < k.sum() else np.nan

def metrics(a, wf, ws, full=True):
    o = {}
    for s in SRCS + ("all",):
        mf = (fe_src == s) if s != "all" else np.ones(len(FE), bool); ms = (se_src == s) if s != "all" else np.ones(len(SE), bool); w = wf * mf
        o[f"nll_{s}"] = (a["nll"] * w).sum() / w.sum(); o[f"hit_{s}"] = (a["hit"] * w).sum() / w.sum(); o[f"none_{s}"] = (a["pn"] * w).sum() / w.sum()
        o[f"sauc_{s}"] = auc(se_y[ms], a["sp"][ms], ws[ms])
        if s != "all": o[f"gauc_{s}"] = auc(fe_y[mf], a["gate"][mf], wf[mf])
    return o

ONE_F, ONE_S = np.ones(len(FE)), np.ones(len(SE))
KEYS = [f"{m}_{s}" for m in ("nll", "hit", "sauc") for s in SRCS + ("all",)] + [f"gauc_{s}" for s in SRCS] + [f"none_{s}" for s in SRCS]

# ---------------- arms
arms, folds0 = {}, {}   # name -> arrays ; name -> {trace: hit}
cs = {s: collections.Counter(int(Tdev[t]["fe"]) for t in trn_dev if src_of[t] == s).most_common(1)[0][0] for s in ("who_and_when", "who_and_when_pro")}
f0_const = {t: float(cs[src_of[t]] == int(Tdev[t]["fe"])) for t in ood_dev}

def fold0_np(h):
    out = {}
    for t in ood_dev:
        ks, e, d, g = np_fn(h, Tdev)(t); out[t] = float(ks[int(np.argmax(d))] == int(Tdev[t]["fe"])) if int(Tdev[t]["fe"]) in ks else np.nan
    return out

def add_np(name, h):
    arms[name] = arrays(make_preds(Tva, rv, np_fn(h, Tva))); folds0[name] = fold0_np(h)

add_np("a", H_A)

# (b) F-recipe minus fold 0
t0 = time.time(); Tb = dict(Ttr)
for t in trn_dev:
    Tb[t] = Tdev[t]
    for i in range(REPS - 1): Tb[f"{t}#r{i}"] = Tdev[t]; states[f"{t}#r{i}"] = states[t]
predB = PF.fit(Tb, layers, states); pvB = {p["id"]: p for p in predB(Tva, rv)}; arms["b"] = arrays(pvB)
rows0 = [r for r in dev_fe if fold[r["_meta"]["trace_id"]] == 0]; p0 = {p["id"]: p for p in predB({t: Tdev[t] for t in ood_dev}, rows0, gate_off=True)}
folds0["b"] = {r["_meta"]["trace_id"]: float(max((o for o in p0[r["_meta"]["id"]]["probs"] if o != "none"), key=p0[r["_meta"]["id"]]["probs"].get) == r["_meta"]["answer"]) for r in rows0}
print("(b) fit+pred", round(time.time() - t0), "s", flush=True)

# (c) heads-only, train_p3 loss/optimiser, planned-run schedule
class Heads(nn.Module):
    def __init__(s, h):
        super().__init__(); d = h["Wstep"].shape[1]; s.step = nn.Linear(d, 2); s.gate = nn.Linear(d, 1)
        with torch.no_grad(): s.step.weight.copy_(torch.tensor(h["Wstep"])); s.step.bias.copy_(torch.tensor(h["bstep"])); s.gate.weight.copy_(torch.tensor(h["wG"])[None]); s.gate.bias.fill_(h["bG"])
    def forward(s, V): return s.step(V), s.gate(V.mean(0))[0]
def hazard(f):
    p = torch.sigmoid(f); surv = torch.cat([p.new_ones(1), torch.cumprod(1 - p, 0)[:-1]]); q = p * surv; return q / q.sum().clamp_min(1e-9)
XC = {}
def feats(t):
    if t not in XC: XC[t] = torch.from_numpy((Tdev[t] if t in Tdev else Ttr[t])["X"][li].astype(np.float32))
    return XC[t]
def loss_of(heads, t, pos_w):
    tr = Tdev[t] if t in Tdev else Ttr[t]; ks = tr["ks"]; V = feats(t); S, g = heads(V); fe = P.gold_fe(tr); L = 0.
    se = [(i, tr["se"][k]) for i, k in enumerate(ks) if k in tr["se"]]
    if se:
        ix = torch.tensor([i for i, _ in se]); y = torch.tensor([float(v) for _, v in se]); L = L + nn.functional.binary_cross_entropy_with_logits(S[ix, 0], y, pos_weight=torch.tensor(pos_w))
    if t not in Tdev: L = L + nn.functional.binary_cross_entropy_with_logits(g, torch.tensor(float(fe is not None)))   # Who&When family: listwise CE only, no gate loss (finding 10)
    if fe is not None and fe in ks: L = L - torch.log(hazard(S[:, 1])[ks.index(fe)].clamp_min(1e-9))
    return L

def train_heads(h, seed, dev_reps=3, lr=1e-4, ACC=8, WARM=20, FREEZE=150):
    torch.manual_seed(seed); heads = Heads(h); opt = torch.optim.AdamW(heads.parameters(), lr=lr, weight_decay=0.0)
    stream = list(Ttr) + [t for t in trn_dev for _ in range(dev_reps)]; random.Random(1 + seed).shuffle(stream); total = len(stream) // ACC; losses = []
    for n, t in enumerate(stream, 1):
        L = loss_of(heads, t, h["pos_w"]); losses.append(float(L))
        if n > FREEZE: (L / ACC).backward()          # heads frozen for the first FREEZE traces (as in the planned run)
        if n % ACC == 0:
            st = n // ACC; m = min(1., st / WARM) if st <= WARM else .5 * (1 + math.cos(math.pi * (st - WARM) / max(total - WARM, 1)))
            for g_ in opt.param_groups: g_["lr"] = lr * m
            if n > FREEZE + ACC:
                torch.nn.utils.clip_grad_norm_(heads.parameters(), 1.0); opt.step()
            opt.zero_grad(set_to_none=True)
    sd = {k: v.detach().numpy() for k, v in heads.state_dict().items()}
    return dict(Wstep=sd["step.weight"], bstep=sd["step.bias"], wG=sd["gate.weight"][0], bG=float(sd["gate.bias"][0]), pos_w=h["pos_w"]), dict(stream=len(stream), steps=total, loss_first150=float(np.mean(losses[:150])), loss_last300=float(np.mean(losses[-300:])))

info = {}
for s in (0, 1, 2):
    t0 = time.time(); h, inf = train_heads(H_A, s); add_np(f"c{s}", h); info[f"c{s}"] = inf; print(f"(c) seed {s}", inf, round(time.time() - t0), "s", flush=True)

# ---------------- null spread of (a): row-permuted refit + 3 trace-bootstrap refits (LR is deterministic, so permutation alone ~ 0)
nullp = {}
t0 = time.time(); add_np("a_perm", fit_heads(Tall, perm=7)); nullp["a_perm"] = "same data, shuffled row order"
keys_all = list(Tall)
for i in range(3):
    r = np.random.default_rng(100 + i); Tn = {f"{keys_all[j]}#b{n}": Tall[keys_all[j]] for n, j in enumerate(r.integers(0, len(keys_all), len(keys_all)))}
    add_np(f"a_boot{i}", fit_heads(Tn)); nullp[f"a_boot{i}"] = "refit on trace-bootstrap resample of train data"
print("null refits", round(time.time() - t0), "s", flush=True)

# ---------------- point estimates, paired group bootstrap vs (a)
pt = {n: metrics(a, ONE_F, ONE_S) for n, a in arms.items()}
rng = np.random.default_rng(0); boots = {n: [] for n in ("a", "b", "c0", "c1", "c2")}; t0 = time.time()
for _ in range(NB):
    c = np.bincount(rng.integers(0, G, G), minlength=G).astype(float); wf, ws = c[fe_gi], c[se_gi]
    for n in boots: boots[n].append(metrics(arms[n], wf, ws))
print("bootstrap", round(time.time() - t0), "s", flush=True)
def ci(n, k, ref=None):
    v = np.array([b[k] - (boots[ref][i][k] if ref else 0) for i, b in enumerate(boots[n])]); v = v[~np.isnan(v)]; return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
res = {"n_val_rows": dict(first_error=len(FE), step=len(SE), groups=G), "point": pt, "ci": {}, "delta": {}, "delta_ci": {}, "null_refit": {}, "head_train": info, "null_desc": nullp}
for n in boots:
    res["ci"][n] = {k: ci(n, k) for k in KEYS}
    if n != "a": res["delta"][n] = {k: pt[n][k] - pt["a"][k] for k in KEYS}; res["delta_ci"][n] = {k: ci(n, k, "a") for k in KEYS}
for n in ("a_perm", "a_boot0", "a_boot1", "a_boot2"): res["null_refit"][n] = {k: pt[n][k] - pt["a"][k] for k in KEYS}
# fold 0 (which-step Hit@1, vs best constant), group bootstrap by trace group, paired vs (a)
f0t = [t for t in ood_dev if not np.isnan(folds0["a"].get(t, np.nan)) and t in folds0["b"]]; grp0 = np.array([Tdev[t]["group"] for t in f0t]); ug0 = sorted(set(grp0)); gi0 = np.array([ug0.index(g) for g in grp0])
H0 = {n: np.array([folds0[n][t] for t in f0t]) for n in ("a", "b", "c0", "c1", "c2")}; H0["const"] = np.array([f0_const[t] for t in f0t]); r0 = np.random.default_rng(1); cs0 = [np.bincount(r0.integers(0, len(ug0), len(ug0)), minlength=len(ug0)) for _ in range(NB)]
res["fold0"] = {"n": len(f0t), "const_by_source": {k: int(v) for k, v in cs.items()}}
for n, h in H0.items():
    bs = [(h * c[gi0]).sum() / c[gi0].sum() for c in cs0]; d = [((h - H0["a"]) * c[gi0]).sum() / c[gi0].sum() for c in cs0]
    res["fold0"][n] = {"hit1": float(h.mean()), "ci": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], "delta_vs_a": float((h - H0["a"]).mean()), "delta_ci": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]}
res["runtime_s"] = round(time.time() - T0)
json.dump(res, open(f"{ROOT}/results/ft_controls.json", "w"), indent=1, default=float)

# ---------------- markdown
f3 = lambda x: f"{x:.3f}"; fc = lambda p, c: f"{p:.3f} [{c[0]:.3f}, {c[1]:.3f}]"; fd = lambda p, c: f"{p:+.4f} [{c[0]:+.4f}, {c[1]:+.4f}]"
names = {"a": "(a) hidden-only LR (= step 0)", "b": "(b) F-recipe minus fold 0", "c0": "(c) heads-only seed 0", "c1": "(c) heads-only seed 1", "c2": "(c) heads-only seed 2"}
L = ["# Fine-tune controls on cached layer-12 features (19 Dec)", "",
     f"Data: in-domain train {len(Ttr)} + dev folds 1-4 ({len(trn_dev)} trainable dev traces); val = all {len(Tva)} traces ({len(FE)} first-error rows, {len(SE)} step rows, {G} groups); fold 0 = {len(ood_dev)} dev traces. Cached features (cap 8192). Test halves not scored.",
     "Primary = first-error NLL (log-loss of {none, step 1..n}, probs floored 1e-6 as in probe_final). 95% CIs: group bootstrap on `_meta.group`, 2000 resamples; paired deltas use the same resamples. Positive dNLL = worse.", "",
     "## Absolute values (point [95% CI])", "", "| arm | NLL APB | NLL CTB | NLL pooled | Hit@1 APB | Hit@1 CTB | step AUROC APB | step AUROC CTB | gate AUROC APB | gate AUROC CTB | none-rate APB / CTB |", "|---|---|---|---|---|---|---|---|---|---|---|"]
for n in boots:
    c = res["ci"][n]; p = pt[n]
    L.append(f"| {names[n]} | " + " | ".join(fc(p[k], c[k]) for k in ("nll_agentprocessbench", "nll_codetracebench", "nll_all", "hit_agentprocessbench", "hit_codetracebench", "sauc_agentprocessbench", "sauc_codetracebench", "gauc_agentprocessbench", "gauc_codetracebench")) + f" | {p['none_agentprocessbench']:.2f} / {p['none_codetracebench']:.2f} |")
L += ["", f"Pooled step AUROC (a) = {pt['a']['sauc_all']:.4f}, pooled Hit@1 (a) = {pt['a']['hit_all']:.3f} over {len(FE)} first-error rows (pilot live step 0: AUROC .8907 / Hit@1 .443 on 176; cached frozen ref in pilot: .8972 / .449).", "",
      "## Paired deltas vs (a) (point [95% group-bootstrap CI]); dNLL < 0 is better", "", "| arm | dNLL pooled | dNLL APB | dNLL CTB | dHit@1 pooled | dStepAUROC APB | dStepAUROC CTB | dGateAUROC APB | dGateAUROC CTB |", "|---|---|---|---|---|---|---|---|---|"]
for n in boots:
    if n == "a": continue
    d, c = res["delta"][n], res["delta_ci"][n]
    L.append(f"| {names[n]} | " + " | ".join(fd(d[k], c[k]) for k in ("nll_all", "nll_agentprocessbench", "nll_codetracebench", "hit_all", "sauc_agentprocessbench", "sauc_codetracebench", "gauc_agentprocessbench", "gauc_codetracebench")) + " |")
L += ["", "## Null spread of (a): refit (a), point dNLL / dHit@1 / dStepAUROC vs the original (a)", "", "LR (lbfgs) is deterministic, so the row-permuted refit only tests solver noise; the trace-bootstrap refits show how far (a) moves from resampling its own training data.", "",
      "| refit | dNLL pooled | dNLL APB | dNLL CTB | dHit@1 pooled | dStepAUROC APB | dStepAUROC CTB |", "|---|---|---|---|---|---|---|"]
for n, d in res["null_refit"].items(): L.append(f"| {n} ({nullp[n]}) | " + " | ".join(f"{d[k]:+.4f}" for k in ("nll_all", "nll_agentprocessbench", "nll_codetracebench", "hit_all", "sauc_agentprocessbench", "sauc_codetracebench")) + " |")
L += ["", f"## Fold 0 (OOD monitor), which-step Hit@1, n={len(f0t)}", "", "| arm | Hit@1 [95% CI] | delta vs (a) [CI] |", "|---|---|---|"]
for n in ("a", "b", "c0", "c1", "c2", "const"):
    r = res["fold0"][n]; L.append(f"| {names.get(n, 'best constant (train folds, per source)')} | {fc(r['hit1'], r['ci'])} | {fd(r['delta_vs_a'], r['delta_ci'])} |")
L += ["", "## (c) heads-only training", "", "Same loss as train_p3 (step BCE with pos_weight + gate BCE + listwise CE on hazard-normalised first-error dist; Who&When-family traces listwise CE only), AdamW lr 1e-4 wd 0, accumulation 8, warmup 20 steps (160 traces), cosine to 0, clip 1.0, heads frozen for first 150 traces, one pass, dev x3, init from (a). Seed s shuffles the stream with Random(1+s) (seed 0 = train_p3's order); with a frozen backbone there is no other randomness.", ""]
for k, v in info.items(): L.append(f"- {k}: stream {v['stream']} traces, {v['steps']} accumulation steps, mean train loss first 150 {v['loss_first150']:.3f}, last 300 {v['loss_last300']:.3f}")
L.append(f"\nRuntime {res['runtime_s']} s.")
open(f"{ROOT}/results/ft_controls.md", "w", encoding="utf8").write("\n".join(L) + "\n"); print("\n".join(L))
