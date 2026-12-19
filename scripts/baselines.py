"""Baselines for first_error_step / step_is_error. python baselines.py  (writes preds/*.jsonl and results/baselines.md)
Fit on train only; the only val-tuned values are two temperatures (see tfidf_lr)."""
import json, os, re, collections
import numpy as np, scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import eval as ev

import os
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R, P, O = (os.path.join(_ROOT, *p) for p in (("local", "rows"), ("local", "preds"), ("results",)))
ERR = re.compile(r"error|exception|traceback|failed|not found", re.I)
STEP = re.compile(r"^\[(\d+)\] ([^\n:]{1,80}?): ?(.*)$")
qid = lambda r: next(iter(r["questions"].values()))
bins = lambda k, n: min(int(10 * k / n - 1e-9), 9)   # relative position k/n in (0,1] -> bin 0..9


def parse_steps(state):
    """-> {k: (action, obs)} for visible steps ('[k] actor: action' then optional '    -> obs' lines)."""
    steps, cur = {}, None
    for line in state.split("\n"):
        m = STEP.match(line)
        if m and int(m[1]) > max(steps, default=0):   # step numbers strictly increase (gaps = cut)
            cur = int(m[1]); steps[cur] = [m[3], ""]
        elif cur is not None and line.startswith("    -> "):
            steps[cur][1] += line[7:]
        elif cur is not None and line.startswith("[... steps"):
            cur = None
        elif cur is not None and steps[cur][1] == "":
            steps[cur][0] += "\n" + line
    return {k: tuple(v) for k, v in steps.items()}


def options(r):
    return list(qid(r)["criteria"])


def se_k(r):
    return int(r["_meta"]["id"].rsplit("/", 1)[1])


# ---------------- simple baselines (return {row id: pred})
def uniform(rows, **_):
    return {r["_meta"]["id"]: {"id": r["_meta"]["id"], **({"probs": {o: 1 / len(options(r)) for o in options(r)}} if qid(r)["type"] == "choice" else {"p_true": .5})} for r in rows}


def fit_prior(train):
    """per-source: P(none), hist of first-error relative position; + pooled. Gold from train first_error rows."""
    acc = collections.defaultdict(lambda: [0, np.zeros(10), 0, 0, 0])   # none, hist, n_err, se_pos, se_n
    for r in train:
        m, q = r["_meta"], qid(r)
        for key in (m["source"], "_pooled"):
            a = acc[key]
            if m["qtype"] == "first_error_step":
                a[2] += q["label"] != "none"; a[0] += q["label"] == "none"
                if q["label"] != "none":
                    a[1][bins(int(q["label"]), m["n_steps"])] += 1
            else:
                a[3] += q["label"] is True; a[4] += 1
    return acc


def pick(acc, src):
    return acc.get(src, acc["_pooled"]) if not src.startswith("who_and_when") else acc["_pooled"]


def position_prior(rows, acc, **_):
    out = {}
    for r in rows:
        if qid(r)["type"] != "choice":
            continue
        n = r["_meta"]["n_steps"]; a = pick(acc, r["_meta"]["source"])
        pn = (a[0] + 1) / (a[0] + a[2] + 2); h = (a[1] + .5) / (a[1] + .5).sum()
        b = np.array([bins(k, n) for k in range(1, n + 1)]); w = h[b] / np.bincount(b, minlength=10)[b]
        p = list((1 - pn) * w / w.sum()) + [pn]
        out[r["_meta"]["id"]] = {"id": r["_meta"]["id"], "probs": dict(zip(options(r), p))}
    return out


def floor(rows, acc, **_):
    """first_error: always 'none' (p = max(none rate, .5), rest uniform); step_is_error: train positive rate."""
    out = {}
    for r in rows:
        i, a = r["_meta"]["id"], pick(acc, r["_meta"]["source"])
        if qid(r)["type"] == "choice":
            pn = max(a[0] / (a[0] + a[2]), .5); o = options(r)
            out[i] = {"id": i, "probs": {k: (pn if k == "none" else (1 - pn) / (len(o) - 1)) for k in o}}
        else:
            out[i] = {"id": i, "p_true": a[3] / a[4]}
    return out


# ---------------- TF-IDF + logistic regression
def step_feats(steps, n):
    """dense features for each visible step: rel. position, log lengths, error words in obs, first/last"""
    ks = sorted(steps)
    d = np.array([[k / n, np.log1p(len(steps[k][0])), np.log1p(len(steps[k][1])), bool(ERR.search(steps[k][1])), k == 1, k == n] for k in ks], float)
    return ks, d


def tfidf_lr(train, rows_by_split, **_):
    """Two heads sharing one TF-IDF (action+observation text, word 1-2 grams) + dense features, both fit on train only:
      head A (step_is_error): labels = the step_is_error rows' gold, one sample per (trace, step).
      head B (first_error):   labels implied by first_error rows. first-error step k* -> 1, steps before it -> 0, 'none' trace -> all 0,
        steps after k* skipped (unknown). Safe because 'first error' is defined as the earliest error step; some of those 0s are
        neutral/unuseful steps that step_is_error never asks about, so B is kept separate from A (A would otherwise see a lower base rate).
      P(first=k) = p_k * prod_{j<k}(1-p_j), P(none) = prod(1-p_j); steps hidden by a cut get the mean train p. One temperature per
      head is tuned on val NLL (the only tuned values); test is never used."""
    cache = {}

    def parsed(r):
        t = r["_meta"]["trace_id"]
        if t not in cache:
            s = parse_steps(r["state"]); cache[t] = (s, *step_feats(s, r["_meta"]["n_steps"]))
        return cache[t]
    A, B, seen = {}, {}, {}
    for r in train:
        m, q = r["_meta"], qid(r); s, ks, d = parsed(r)
        if m["qtype"] == "step_is_error":
            A[(m["trace_id"], se_k(r))] = int(q["label"])
        else:
            kstar = None if q["label"] == "none" else int(q["label"])
            for k in ks:
                if kstar is None or k <= kstar:
                    B[(m["trace_id"], k)] = int(k == kstar)
        seen[m["trace_id"]] = r
    tx = lambda s, k: s[k][0] + " || " + s[k][1]
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=100000, sublinear_tf=True, dtype=np.float32)
    tids = list(seen); allt = [tx(parsed(seen[t])[0], k) for t in tids for k in parsed(seen[t])[1]]
    vec.fit(allt)
    mu = sd = None

    def X(items):   # items: [(parsed tuple, k)]
        txt = [tx(s, k) for (s, ks, d), k in items]
        dense = np.array([d[ks.index(k)] for (s, ks, d), k in items])
        return txt, dense
    def design(lab):
        items = [(parsed(seen[t]), k) for (t, k) in lab if k in parsed(seen[t])[0]]
        y = np.array([v for (t, k), v in lab.items() if k in parsed(seen[t])[0]])
        return items, y
    iA, yA = design(A); iB, yB = design(B)
    dA = np.array([d[ks.index(k)] for (s, ks, d), k in iA]); dB = np.array([d[ks.index(k)] for (s, ks, d), k in iB])
    mu, sd = np.vstack([dA, dB]).mean(0), np.vstack([dA, dB]).std(0) + 1e-6
    mk = lambda items: sp.hstack([vec.transform([tx(s, k) for (s, ks, d), k in items]),
                                  sp.csr_matrix((np.array([d[ks.index(k)] for (s, ks, d), k in items]) - mu) / sd)]).tocsr()
    hA = LogisticRegression(C=1.0, max_iter=2000).fit(mk(iA), yA)
    hB = LogisticRegression(C=1.0, max_iter=2000).fit(mk(iB), yB)
    baseB = yB.mean(); baseA = yA.mean()
    print(f"tfidf_lr: head A {len(yA)} steps (pos {baseA:.3f}), head B {len(yB)} steps (pos {baseB:.3f}), vocab {len(vec.vocabulary_)}")

    def scores(r):   # per-step error prob for head B, array length n (cut steps -> baseB)
        n = r["_meta"]["n_steps"]; pk = np.full(n, baseB); s, ks, d = parsed(r)
        if ks:
            pk[np.array(ks) - 1] = hB.predict_proba(mk([((s, ks, d), k) for k in ks]))[:, 1]
        return pk

    def dist(pk, T):
        pk = np.clip(pk, 1e-6, 1 - 1e-6); surv = np.concatenate([[1], np.cumprod(1 - pk)])
        lp = np.log(np.concatenate([pk * surv[:-1], [surv[-1]]])) / T
        e = np.exp(lp - lp.max()); return e / e.sum()
    logit = lambda p: np.log(p / (1 - p))

    def pa(r, T):
        s, ks, d = parsed(r); k = se_k(r)
        if k not in s:
            return baseA
        z = hA.decision_function(mk([((s, ks, d), k)]))[0]
        return 1 / (1 + np.exp(-z / T))
    val = rows_by_split["val"]; vc = [r for r in val if qid(r)["type"] == "choice"]; vs = [r for r in val if qid(r)["type"] != "choice"]
    cache_sc = {r["_meta"]["id"]: scores(r) for r in vc}
    nll = lambda T: np.mean([-np.log(dist(cache_sc[r["_meta"]["id"]], T)[options(r).index(qid(r)["label"])]) for r in vc])
    TB = min([.5, .75, 1, 1.5, 2, 3, 4], key=nll)
    zA = {r["_meta"]["id"]: hA.decision_function(mk([(parsed(r), se_k(r))]))[0] for r in vs if se_k(r) in parsed(r)[0]}
    nllA = lambda T: np.mean([np.log1p(np.exp(-(2 * (qid(r)["label"] is True) - 1) * zA[r["_meta"]["id"]] / T)) for r in vs if r["_meta"]["id"] in zA])
    TA = min([.5, .75, 1, 1.5, 2, 3, 4], key=nllA)
    print(f"tfidf_lr: temperature head B {TB}, head A {TA} (chosen on val)")
    out = {}
    for split, rs in rows_by_split.items():
        for r in rs:
            i = r["_meta"]["id"]
            out[(split, i)] = ({"id": i, "probs": dict(zip(options(r), map(float, dist(scores(r), TB))))} if qid(r)["type"] == "choice"
                               else {"id": i, "p_true": float(pa(r, TA))})
    return out


# ---------------- evaluation + report
BASE = [("uniform", "Uniform"), ("position_prior", "Position prior"), ("tfidf_lr", "TF-IDF+LR"), ("floor", "Floor (always none / base rate)")]
SRC = [("agentprocessbench", "APB"), ("codetracebench", "CTB"), ("who_and_when", "W&W (ood)"), ("who_and_when_pro", "WWP (ood)")]


def main():
    rows = {s: ev.read_jsonl(f"{R}/{s}.jsonl") for s in ("train", "val", "test")}
    acc = fit_prior(rows["train"])
    sub = {s: rows[s] for s in ("val", "test")}
    preds = {"uniform": {}, "position_prior": {}, "floor": {}}
    for s in sub:
        preds["uniform"][s] = uniform(sub[s]); preds["position_prior"][s] = position_prior(sub[s], acc); preds["floor"][s] = floor(sub[s], acc)
    t = tfidf_lr(rows["train"], sub)
    preds["tfidf_lr"] = {s: {i: p for (sp_, i), p in t.items() if sp_ == s} for s in sub}
    os.makedirs(P, exist_ok=True); os.makedirs(O, exist_ok=True)
    res = {}
    for b, _ in BASE:
        for s in sub:
            with open(f"{P}/{b}_{s}.jsonl", "w") as f:
                f.writelines(json.dumps(p) + "\n" for p in preds[b][s].values())
            res[b, s] = ev.evaluate([r for r in sub[s] if r["_meta"]["id"] in preds[b][s]], preds[b][s])
    json.dump({f"{b}/{s}": [{**x, "metrics": {k: list(map(float, v)) for k, v in x["metrics"].items()}} for x in v] for (b, s), v in res.items()},
              open(f"{O}/baselines.json", "w"), indent=1)
    write_md(res, rows, acc)


def cell(res, b, s, src, qt, met, block="headline", d=2):
    for x in res[b, s]:
        if (x["source"], x["qtype"], x["block"]) == (src, qt, block):
            v = x["metrics"][met]
            return "–" if np.isnan(v[0]) else f"{v[0]:.{d}f} ({v[1]:.{d}f}–{v[2]:.{d}f})"
    return "n/a"


def table(res, qt, met, cols, rowsb=BASE, block="headline"):
    h = "| baseline | " + " | ".join(f"{n} {s}" for (src, n), s in cols) + " |\n|---|" + "---|" * len(cols) + "\n"
    return h + "".join(f"| {nm} | " + " | ".join(cell(res, b, s, src, qt, met, block) for (src, _), s in cols) + " |\n" for b, nm in rowsb)


def write_md(res, rows, acc):
    def n_of(s, src, qt, block="headline"):
        return next((f"{x['n']} rows/{x['n_groups']} groups" for x in res["uniform", s] if (x["source"], x["qtype"], x["block"]) == (src, qt, block)), "")
    fe = [(c, s) for c in SRC for s in ("val", "test") if not (c[0].startswith("who") and s == "val")]
    se = [(c, s) for c in SRC[:2] for s in ("val", "test")]
    L = ["# Baselines (Day-1)\n",
         "Values: point (95% CI), bootstrap over groups (task groups; trace_id for ood), 1,000 resamples, seed 0. `cut_gold` rows (gold step hidden by the 8k cut) are excluded from every headline number and reported at the end. "
         "Uniform's ties are scored as expected value under random tie-breaking (Hit@1 = 1/(n+1) per row), not as 'always step 1'. "
         "W&W / WWP are out of domain (test only; WWP and W&W gold is never 'none'). Position prior for ood sources uses the pooled in-domain prior, so it spends P(none) ≈ "
         f"{(acc['_pooled'][0] + 1) / (acc['_pooled'][0] + acc['_pooled'][2] + 2):.2f} on a class that never occurs there.\n",
         "Sizes (headline): " + "; ".join(f"{n} {s}: {n_of(s, src, 'first_error_step')} (fe)" + (f", {n_of(s, src, 'step_is_error')} (se)" if src in ('agentprocessbench', 'codetracebench') else "")
                                          for (src, n), s in fe) + "\n",
         "## first_error_step: Hit@1\n", table(res, "first_error_step", "hit1", fe),
         "\n## first_error_step: within ±2 steps (none exact-only)\n", table(res, "first_error_step", "within2", fe),
         "\n## first_error_step: accuracy on traces with an error step\n", table(res, "first_error_step", "acc_err", fe),
         "\n## first_error_step: accuracy on clean traces (gold none)\n", table(res, "first_error_step", "acc_clean", [x for x in fe if not x[0][0].startswith("who")]),
         "\n## first_error_step: how often 'none' is predicted\n", table(res, "first_error_step", "none_pred", fe),
         "\n## step_is_error: AUROC\n", table(res, "step_is_error", "auroc", se),
         "\n## step_is_error: PR-AUC\n", table(res, "step_is_error", "prauc", se),
         "\n## step_is_error: accuracy at 0.5\n", table(res, "step_is_error", "acc", se)]
    for qt, nm in (("first_error_step", "first_error_step"), ("step_is_error", "step_is_error")):
        L.append(f"\n## Calibration, {nm} (test; NLL / Brier / top-label ECE, 10 bins)\n")
        cs = [(c, "test") for c in (SRC if qt == "first_error_step" else SRC[:2])]
        L.append("| baseline | " + " | ".join(n for (_, n), _ in cs) + " |\n|---|" + "---|" * len(cs) + "\n")
        for b, bn in BASE:
            L.append(f"| {bn} | " + " | ".join(" / ".join(cell(res, b, "test", src, qt, m, d=2).split(" ")[0] for m in ("nll", "brier", "ece")) for (src, _), _ in cs) + " |\n")
    L.append("\n(Floor's probabilities are arbitrary by construction; its NLL/ECE are not informative. TF-IDF+LR temperatures were tuned on val, so its val calibration is slightly optimistic; test is untouched.)\n")
    L.append("\n## cut_gold rows (test only, excluded above): first_error_step Hit@1\n")
    cg = [(c, "test") for c in SRC]
    L.append(table(res, "first_error_step", "hit1", cg, block="cut_gold"))
    L.append("\nRows: " + "; ".join(f"{n}: {n_of('test', src, 'first_error_step', 'cut_gold') or 0}" for (src, n), _ in cg) + "\n")
    open(f"{O}/baselines.md", "w").write("".join(L))


if __name__ == "__main__":
    main()
