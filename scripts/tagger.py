"""Apply the frozen final tagger (artifacts/tagger/) to layer-12 step vectors (cached or live). Same math as probe_final.fit's predict().
apply(): one trace.  row_preds(): eval-row predictions in the format eval.py reads.
Artifacts fitted by ft_ship_v3.py also carry a["flag"]: the Flag stack (gate logit + TF-IDF on the last 2 steps + log n_steps + CodeTraceBench one-hot -> LR); apply() then adds
"flag" (P run failed) and "flag_has_error". Older artifacts have no a["flag"] and are applied exactly as before."""
import os, json
import numpy as np, scipy.sparse as sp, joblib
from baselines import parse_steps
from probe import first_dist

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ART = os.path.join(ROOT, "artifacts", "tagger")
sig = lambda z: 1 / (1 + np.exp(-z))


def load(d=ART):
    a = joblib.load(f"{d}/tagger.joblib"); a["config"] = json.load(open(f"{d}/config.json")); a["dir"] = d; return a


def last2_text(PS): return " ".join(" ".join(PS[k]) for k in sorted(PS)[-2:])   # text of the last two steps (Flag stack input)


def flag_x(PS, logit, source):   # one row of Flag-stack inputs: [gate logit, TF-IDF last-2 logit slot (filled by caller), log n_steps, is CodeTraceBench]
    return [logit, None, float(np.log(max(PS))) if PS else 0.0, float(source == "codetracebench")]


def apply(a, state, ks, H, gate_off=False, source=None):
    """state: rendered trace text; ks: step numbers; H: [n_steps, d] float32 layer-12 step vectors; source: trace family (only the Flag stack uses it: CodeTraceBench one-hot)."""
    wh, PS = a["config"]["hidden_weight"], parse_steps(state)
    S = a["vs"].transform([(PS[k][0] + " || " + PS[k][1]) if k in PS else "" for k in ks])
    cat = lambda sc: sp.hstack([S, sp.csr_matrix(sc.transform(H) * wh)]).tocsr()
    d = first_dist(a["mB"].decision_function(cat(a["scB"])), None); d = d / d.sum()
    lg = float(a["mG"].decision_function(a["scG"].transform(H.mean(0)[None]))[0]); g = float(sig(lg))
    g = 1 - 1e-4 if gate_off else min(max(g, 1e-4), 1 - 1e-4)
    o = {"ks": list(ks), "gate": g, "gate_logit": lg, "dist": d * g, "step_probs": sig(a["mA"].decision_function(cat(a["scA"])))}
    if a.get("flag"):
        f = a["flag"]; x = flag_x(PS, lg, source); x[1] = float(f["tf"].decision_function(f["vec"].transform([last2_text(PS)]))[0])
        o["flag"] = float(sig(f["run_failed"][1].decision_function(f["run_failed"][0].transform([x]))[0])); o["flag_has_error"] = float(sig(f["has_error"][1].decision_function(f["has_error"][0].transform([x]))[0]))
        o["flag_x"] = x
    return o


def row_preds(a, T, layers, rows, gate_off=False):
    li, R, out = layers.index(a["config"]["layer"]), {}, []
    for r in rows:
        m, q = r["_meta"], next(iter(r["questions"].values())); t = m["trace_id"]
        if t not in R: R[t] = apply(a, r["state"], T[t]["ks"], T[t]["X"][li].astype(np.float32), gate_off, m["source"])
        o = R[t]
        if m["qtype"] == "step_is_error":
            k = int(m["id"].rsplit("/", 1)[1]); p = float(o["step_probs"][o["ks"].index(k)]) if k in o["ks"] else .5
            out.append({"id": m["id"], "p_true": p}); continue
        pr = {str(k): float(v) for k, v in zip(o["ks"], o["dist"])}; pr["none"] = 1 - o["gate"]
        p = {x: max(pr.get(x, 0.0), 1e-6) for x in q["criteria"]}; z = sum(p.values())
        out.append({"id": m["id"], "probs": {x: v / z for x, v in p.items()}})
    return out
