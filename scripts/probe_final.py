"""Frozen final predictor (config selected by group-CV on train in probe2.py): fit on full train cache, predict val (reproduction check) then test.
python probe_final.py  -> local/preds/probe_final_val_repro.jsonl, local/preds/probe_final_test.jsonl
Frozen: layer hidden_states[12]; which-step = TF-IDF(step text)+hidden concat LR (C=1, WH=.05); gate = LR(C=.01) on mean-pooled layer-12 vector;
step_is_error = same TF-IDF+hidden concat LR; combined P(none)=1-gate, P(first=k)=gate*which-step dist."""
import os, sys, json, pickle
import numpy as np, scipy.sparse as sp
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import probe as P, eval as E
from baselines import parse_steps
ROOT, WH, LAYER = P.ROOT, 0.05, 12
sig = lambda z: 1 / (1 + np.exp(-z))
ld = lambda n: pickle.load(open(f"{ROOT}/local/feats/{n}.pkl", "rb"))
rows_of = lambda s: [json.loads(l) for l in open(f"{ROOT}/local/rows/{s}.jsonl")]


def fit(Ttr, layers, states, C=1, CG=.01, wh=None):   # C: step heads (A, B), CG: gate, wh: hidden-feature weight next to TF-IDF (default WH)
    wh = WH if wh is None else wh; li = layers.index(LAYER); tids = list(Ttr); PS = {t: parse_steps(states[t]) for t in states}
    txt = lambda t, k: (PS[t][k][0] + " || " + PS[t][k][1]) if k in PS[t] else ""
    vs = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=50000, sublinear_tf=True).fit([txt(t, k) for t in tids for k in Ttr[t]["ks"]])
    Hm = lambda T, t: T[t]["X"][li].astype(np.float32)
    # which-step (first-error head): steps <= first error (1 at it), all steps of clean traces (0)
    h, s, y = [], [], []
    for t in tids:
        fe = Ttr[t]["fe"]
        if fe is None: continue
        H = Hm(Ttr, t); S = vs.transform([txt(t, k) for k in Ttr[t]["ks"]])
        for i, k in enumerate(Ttr[t]["ks"]):
            if fe == "none": yy = 0
            elif k <= int(fe): yy = int(k == int(fe))
            else: continue
            h.append(H[i]); s.append(S[i]); y.append(yy)
    h, s, y = np.stack(h), sp.vstack(s).tocsr(), np.array(y); scB = StandardScaler().fit(h)
    mB = LogisticRegression(C=C, max_iter=300).fit(sp.hstack([s, sp.csr_matrix(scB.transform(h) * wh)]).tocsr(), y)
    # gate
    gt = [t for t in tids if Ttr[t]["fe"] is not None]; yg = np.array([P.gold_fe(Ttr[t]) is not None for t in gt])
    Mg = np.stack([Hm(Ttr, t).mean(0) for t in gt]); scG = StandardScaler().fit(Mg); mG = LogisticRegression(C=CG, max_iter=300).fit(scG.transform(Mg), yg)
    # step_is_error head
    A, _ = P.step_table(Ttr, li); XA, yA, tA, kA = P.arr(A); scA = StandardScaler().fit(XA)
    cat = lambda T, t, i: sp.hstack([vs.transform([txt(t, T[t]["ks"][i])]), sp.csr_matrix(scA.transform(Hm(T, t)[i:i + 1]) * wh)]).tocsr()
    mA = LogisticRegression(C=C, max_iter=500).fit(sp.vstack([cat(Ttr, t, Ttr[t]["ks"].index(k)) for t, k in zip(tA, kA)]), yA)

    def predict(T, rows, gate_off=False):  # gate_off: post-hoc diagnostic only (assume the trace has an error)
        S = {t: vs.transform([txt(t, k) for k in T[t]["ks"]]) for t in T}
        gate = {t: float(sig(mG.decision_function(scG.transform(Hm(T, t).mean(0)[None]))[0])) for t in T}
        dist = {}
        for t in T:
            sc = mB.decision_function(sp.hstack([S[t], sp.csr_matrix(scB.transform(Hm(T, t)) * wh)]).tocsr()); d = P.first_dist(sc, None); dist[t] = d / d.sum()
        out = []
        for r in rows:
            m = r["_meta"]; q = next(iter(r["questions"].values())); t = m["trace_id"]
            if m["qtype"] == "step_is_error":
                k = int(m["id"].rsplit("/", 1)[1]); p = .5
                if k in T[t]["ks"]: p = float(sig(mA.decision_function(cat(T, t, T[t]["ks"].index(k)))[0]))
                out.append({"id": m["id"], "p_true": p}); continue
            g = 1 - 1e-4 if gate_off else min(max(gate[t], 1e-4), 1 - 1e-4); pr = {str(k): g * float(v) for k, v in zip(T[t]["ks"], dist[t])}; pr["none"] = 1 - g
            p = {o: max(pr.get(o, 0.0), 1e-6) for o in q["criteria"]}; z = sum(p.values()); out.append({"id": m["id"], "probs": {o: v / z for o, v in p.items()}})
        return out
    predict.parts = dict(vs=vs, scB=scB, mB=mB, scG=scG, mG=mG, scA=scA, mA=mA)   # fitted objects, for saving (added 19 Dec; no behaviour change)
    return predict


def write(path, preds):
    with open(path, "w") as f: f.write("\n".join(json.dumps(p) for p in preds) + "\n")


if __name__ == "__main__":
    layers, Ttr = ld("train")["layers"], ld("train")["traces"]
    rv, rt = rows_of("val"), rows_of("test")
    states = {}
    for r in rv + rt + rows_of("train"): states.setdefault(r["_meta"]["trace_id"], r["state"])
    predict = fit(Ttr, layers, states)
    # ---- val reproduction check (must match results/probe_best_val.txt before test is touched)
    pv = predict(ld("val")["traces"], rv); write(f"{ROOT}/local/preds/probe_final_val_repro.jsonl", pv)
    res = E.evaluate(rv, {p["id"]: p for p in pv}); ref = {"agentprocessbench": .561, "codetracebench": .346}
    for r in res:
        if r["qtype"] == "first_error_step" and r["block"] == "headline":
            h = r["metrics"]["hit1"][0]; print("VAL", r["source"], "hit1", round(h, 4), "ref", ref[r["source"]], flush=True)
            assert abs(h - ref[r["source"]]) < .005, "val reproduction FAILED - stop"
    print("VAL REPRODUCED OK", flush=True)
    Tte = ld("test")["traces"]
    write(f"{ROOT}/local/preds/probe_final_test.jsonl", predict(Tte, rt)); print("wrote test preds", flush=True)
