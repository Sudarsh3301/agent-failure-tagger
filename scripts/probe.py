"""Probes on cached frozen Kev-0.8B step vectors (seconds). python probe.py  -> results/probes_val.md
Selection (layer, C, spectral band) by group-wise CV on the train cache only; val is scored only after selection; test is never read.
Metrics are point estimates with 95% group-bootstrap CIs (groups = _meta.group, 300 resamples)."""
import os, re, json, pickle, collections, warnings
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.feature_extraction.text import TfidfVectorizer
import scipy.sparse as sp
from baselines import parse_steps
warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRCS = ["agentprocessbench", "codetracebench"]
rng = np.random.default_rng(0)


def load(split):
    d = pickle.load(open(f"{ROOT}/local/feats/{split}.pkl", "rb"))
    return d["layers"], d["traces"]


def step_table(T, li):
    """rows for step_is_error: (trace, k, x, y); and for first-error head B: steps <= first error (1 at it) / all steps of clean traces."""
    A, B = [], []
    for tid, t in T.items():
        ks = t["ks"]; X = t["X"][li].astype(np.float32)
        for i, k in enumerate(ks):
            if k in t["se"]: A.append((tid, k, X[i], int(t["se"][k])))
            if t["fe"] is None: pass
            elif t["fe"] == "none": B.append((tid, k, X[i], 0))
            elif k <= int(t["fe"]): B.append((tid, k, X[i], int(k == int(t["fe"]))))
    return A, B


def arr(rows):
    return (np.stack([r[2] for r in rows]), np.array([r[3] for r in rows]), np.array([r[0] for r in rows]), np.array([r[1] for r in rows]))


def fit_lr(X, y, C):
    sc = StandardScaler().fit(X); m = LogisticRegression(C=C, max_iter=300).fit(sc.transform(X), y)
    return lambda Z: m.decision_function(sc.transform(Z))


def cv_auc(X, y, g, C, n=5):
    s = np.zeros(len(y))
    for tr, te in GroupKFold(n).split(X, y, g): s[te] = fit_lr(X[tr], y[tr], C)(X[te])
    return roc_auc_score(y, s)


def first_dist(score_by_k, ks):
    """product rule on logit scores -> P(first=k) over visible steps (no 'none')."""
    p = 1 / (1 + np.exp(-np.asarray(score_by_k))); surv = np.concatenate([[1], np.cumprod(1 - p)[:-1]])
    return p * surv


def boot(vals, groups, fn, n=300):
    """vals: list of per-row tuples; fn(list)->float; resample groups."""
    vals = list(vals); G = collections.defaultdict(list)
    for v, g in zip(vals, groups): G[g].append(v)
    keys = list(G); pt = fn(vals); out = []
    for _ in range(n):
        s = [v for k in rng.choice(len(keys), len(keys)) for v in G[keys[k]]]
        try: out.append(fn(s))
        except ValueError: pass
    return pt, np.percentile(out, 2.5), np.percentile(out, 97.5)


def fmt(r): return f"{r[0]:.2f} ({r[1]:.2f}-{r[2]:.2f})"
auc_fn = lambda v: roc_auc_score([a for a, _ in v], [b for _, b in v])
mean_fn = lambda v: float(np.mean(v))


def gold_fe(t): return None if t["fe"] in ("none", None) else int(t["fe"])


def whichstep(T, scorer, src):
    """Hit@1 of argmax over visible steps on val traces with an error; scorer(tid,t)->per-step scores aligned with t['ks']."""
    hits, grp = [], []
    for tid, t in T.items():
        if t["source"] != src or gold_fe(t) is None: continue
        hits.append(float(t["ks"][int(np.argmax(scorer(tid, t)))] == gold_fe(t))); grp.append(t["group"])
    return boot(hits, grp, mean_fn), len(hits)


def ext_scores(split, src):
    """TF-IDF / Jev predictions from local/preds for comparison: step AUROC, which-step (argmax excluding none), gate AUROC."""
    out = {}
    for name in ("tfidf_lr", "jev"):
        P = {}
        for l in open(f"{ROOT}/local/preds/{name}_{split}.jsonl"):
            o = json.loads(l); P[o["id"]] = o
        out[name] = P
    return out


def ext_eval(P, V, src, rows_by_id):
    """-> (step auroc, which-step Hit@1, gate AUROC) for external predictions on val, same row subsets."""
    se = [(int(y), P[i]["p_true"]) for i, (tid, k, y, g, s) in rows_by_id["se"].items() if s == src and i in P and "p_true" in P[i]]
    se_g = [g for i, (tid, k, y, g, s) in rows_by_id["se"].items() if s == src and i in P and "p_true" in P[i]]
    hits, hg, gate, gg = [], [], [], []
    for i, (tid, gold, g, s) in rows_by_id["fe"].items():
        if s != src or i not in P or "probs" not in P[i]: continue
        pr = P[i]["probs"]; none = pr.get("none", 0); gate.append((int(gold != "none"), 1 - none)); gg.append(g)
        if gold != "none":
            ks = [k for k in pr if k != "none"]; hits.append(float(max(ks, key=lambda k: pr[k]) == gold)); hg.append(g)
    return boot([(a, b) for a, b in se], se_g, auc_fn), boot(hits, hg, mean_fn), boot(gate, gg, auc_fn)


def row_index(split):
    se, fe = {}, {}
    for l in open(f"{ROOT}/local/rows/{split}.jsonl"):
        r = json.loads(l); m = r["_meta"]; q = next(iter(r["questions"].values()))
        if m["qtype"] == "step_is_error": se[m["id"]] = (m["trace_id"], int(m["id"].rsplit("/", 1)[1]), bool(q["label"]), m["group"], m["source"])
        else: fe[m["id"]] = (m["trace_id"], q["label"], m["group"], m["source"])
    return {"se": se, "fe": fe}


# ---------- spectral (SOAP-style), label-free scorer
def spec_basis(Xs, k=20):
    return np.linalg.svd(np.vstack(Xs), full_matrices=False)[2][:k]


def spec_scores(V, X, band, inv):
    q = ((X @ V[band[0]:band[1]].T) ** 2).mean(1) + 1e-12
    return 1 / q if inv else q


BANDS = [(a, b) for a in range(20) for b in range(a + 1, 21)]


def spectral_select(Ttr, li, folds=4):
    """pick (band, inv) maximizing CV Hit@1 on train error traces; SVD fit on failed train traces of the training folds."""
    ids = [t for t, v in Ttr.items() if gold_fe(v) is not None]; grp = np.array([Ttr[t]["group"] for t in ids])
    hit = collections.defaultdict(list)
    for tr, te in GroupKFold(folds).split(ids, groups=grp):
        V = spec_basis([Ttr[ids[i]]["X"][li].astype(np.float32) for i in tr])
        for i in te:
            t = Ttr[ids[i]]; X = t["X"][li].astype(np.float32); gk = gold_fe(t)
            for band in BANDS:
                for inv in (True, False): hit[(band, inv)].append(float(t["ks"][int(np.argmax(spec_scores(V, X, band, inv)))] == gk))
    best = max(hit, key=lambda k: np.mean(hit[k])); return best, float(np.mean(hit[best]))


def self_check():
    t = {"ks": [1, 2, 3], "fe": "2", "X": np.zeros((1, 3, 4)), "se": {}}
    A, B = step_table({"a": t}, 0)
    assert [r[3] for r in B] == [0, 1] and not A
    d = first_dist([0.0, 0.0], [1, 2]); assert np.allclose(d, [.5, .25])
    assert boot([1.0, 0.0, 1.0, 1.0], list("abcd"), mean_fn)[0] == 0.75


if __name__ == "__main__":
    self_check()
    layers, Ttr = load("train"); _, Tva = load("val")
    n = collections.Counter(t["source"] for t in Ttr.values()); print("train traces", dict(n), "val", len(Tva))
    ext = {}; ri = row_index("val"); ext = ext_scores("val", None)
    # ---- layer / C selection by group CV on train (head A: step_is_error)
    sel = {}
    for li, L in enumerate(layers):
        A, _ = step_table(Ttr, li); X, y, tid, _ = arr(A); g = np.array([Ttr[t]["group"] for t in tid])
        for C in (0.003, 0.03):
            sel[(li, C)] = cv_auc(X, y, g, C)
        print(f"layer {L}: train-CV AUROC C=.003 {sel[(li, .003)]:.3f}  C=.03 {sel[(li, .03)]:.3f}", flush=True)
    li, C = max(sel, key=sel.get); print("best layer", layers[li], "C", C, "cv", round(sel[(li, C)], 3))
    A, B = step_table(Ttr, li); XA, yA, tA, _ = arr(A); XB, yB, tB, _ = arr(B)
    pa, pb = fit_lr(XA, yA, C), fit_lr(XB, yB, C)
    # trace-level probe on mean-pooled vector
    tids = [t for t in Ttr if Ttr[t]["fe"] is not None]; Mtr = np.stack([Ttr[t]["X"][li].astype(np.float32).mean(0) for t in tids]); ytr = np.array([gold_fe(Ttr[t]) is not None for t in tids])
    gtr = np.array([Ttr[t]["group"] for t in tids]); pt = fit_lr(Mtr, ytr, 0.01)
    # spectral selection
    (band, inv), cvh = spectral_select(Ttr, li); print("spectral band", band, "inv", inv, "cv hit@1", round(cvh, 3))
    V = spec_basis([t["X"][li].astype(np.float32) for t in Ttr.values() if gold_fe(t) is not None])
    # ---- TF-IDF + hidden concat (head A)
    txt = lambda s, k: s[k][0] + " || " + s[k][1]
    states = {}
    for split in ("train", "val"):
        for l in open(f"{ROOT}/local/rows/{split}.jsonl"):
            r = json.loads(l); states.setdefault(r["_meta"]["trace_id"], r["state"])
    ps = {t: parse_steps(states[t]) for t in list(Ttr) + list(Tva)}
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=50000, sublinear_tf=True).fit([txt(ps[t], k) for t in Ttr for k in Ttr[t]["ks"] if k in ps[t]])
    def concat_mat(tidk, X):
        T = vec.transform([txt(ps[t], k) if k in ps[t] else "" for t, k in tidk]); return sp.hstack([T, sp.csr_matrix(X)]).tocsr()
    sc = StandardScaler().fit(XA); wh = 0.05
    cm = LogisticRegression(C=1.0, max_iter=500).fit(concat_mat(list(zip(tA, arr(A)[3])), sc.transform(XA) * wh), yA)
    # ---- evaluate on val
    rows = []
    VA, VB = step_table(Tva, li)[0], None
    XV, yV, tV, kV = arr(VA); gV = [Tva[t]["group"] for t in tV]; sV = [Tva[t]["source"] for t in tV]
    sA, sCat = pa(XV), cm.decision_function(concat_mat(list(zip(tV, kV)), sc.transform(XV) * wh))
    ls_gate = lambda t: (lambda s: (s.max(), np.sort(s)[-3:].mean()))(pa(Tva[t]["X"][li].astype(np.float32)))
    out = collections.OrderedDict()
    for src in SRCS:
        m = np.array([s == src for s in sV])
        e = {n: ext_eval(ext[n], Tva, src, ri) for n in ("tfidf_lr", "jev")}
        out[(src, "TF-IDF+LR (all steps/ gate=1-P(none))")] = (e["tfidf_lr"][0], e["tfidf_lr"][1], e["tfidf_lr"][2], None)
        out[(src, "Jev")] = (e["jev"][0], e["jev"][1], e["jev"][2], None)
        stepauc = lambda sc_: boot([(int(a), b) for a, b in zip(yV[m], sc_[m])], [g for g, k in zip(gV, m) if k], auc_fn)
        # which-step
        sa_by = lambda tid, t: pa(t["X"][li].astype(np.float32))
        sb_by = lambda tid, t: first_dist(pb(t["X"][li].astype(np.float32)), t["ks"])
        sp_by = lambda tid, t: spec_scores(V, t["X"][li].astype(np.float32), band, inv)
        (hA, nerr), (hB, _), (hS, _) = whichstep(Tva, sa_by, src), whichstep(Tva, sb_by, src), whichstep(Tva, sp_by, src)
        vt = [t for t in Tva if Tva[t]["source"] == src and Tva[t]["fe"] is not None]; yt = [gold_fe(Tva[t]) is not None for t in vt]; gt = [Tva[t]["group"] for t in vt]
        gate = lambda f: boot(list(zip(map(int, yt), [f(t) for t in vt])), gt, auc_fn)
        out[(src, "(a/b) probe A: step_is_error LR, argmax")] = (stepauc(sA), hA, gate(lambda t: ls_gate(t)[0]), "gate=max p")
        out[(src, "(b) probe B: first-error head, product rule")] = (None, hB, gate(lambda t: first_dist(pb(Tva[t]["X"][li].astype(np.float32)), Tva[t]["ks"]).sum()), "gate=sum P(first)")
        out[(src, "(c) trace-level LR on mean-pooled vec")] = (None, None, gate(lambda t: pt(Tva[t]["X"][li].astype(np.float32).mean(0)[None])[0]), None)
        out[(src, "(c') gate: mean of top-3 step probs")] = (None, None, gate(lambda t: ls_gate(t)[1]), None)
        out[(src, f"(d) spectral band{band} {'1/q' if inv else 'q'} (label-free)")] = (None, hS, None, None)
        out[(src, "(e) TF-IDF + hidden concat")] = (stepauc(sCat), None, None, None)
    # ---- write
    L = [f"# Frozen Kev-0.8B step-vector probes (val)\n",
         f"Backbone: {'jaredpalmer/kev-0.8b (Qwen3.5-0.8B-Base + Kev LoRA, merged), raw rendered state text, bf16'}; best layer by train-CV: hidden_states[{layers[li]}] (C={C}, train-CV step AUROC {sel[(li, C)]:.3f}).",
         f"Train cache: {dict(n)} traces; val: all {len(Tva)}. Point (95% group-bootstrap CI, 300 resamples). Which-step Hit@1 = argmax over visible steps, traces with an error, no 'none' option (TF-IDF/Jev: argmax of their probs excluding 'none').",
         f"Val error traces: " + ", ".join(f"{s}={sum(1 for t in Tva.values() if t['source']==s and gold_fe(t) is not None)}" for s in SRCS) + "\n",
         "| source | method | step_is_error AUROC | which-step Hit@1 | error-present gate AUROC |", "|---|---|---|---|---|"]
    for (src, name), (a, b, c, _) in out.items():
        L.append(f"| {src[:3].upper()} | {name} | {fmt(a) if a else '-'} | {fmt(b) if b else '-'} | {fmt(c) if c else '-'} |")
    open(f"{ROOT}/results/probes_val.md", "w").write("\n".join(L) + "\n"); print("\n".join(L))
