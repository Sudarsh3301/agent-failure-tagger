"""Near-duplicate check for the OOD test halves: step-text Jaccard of each test trace to its closest dev trace, and F's which-step hit by overlap tercile."""
import os, sys, json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import probe_final as PF, tagger as TG
from baselines import parse_steps
ROOT = PF.ROOT
split = json.load(open(f"{ROOT}/local/rows/ood_split.json")); rt = PF.rows_of("test"); dt = PF.ld("test"); art = TG.load()
fe = [r for r in rt if r["_meta"]["ood"] and r["_meta"]["qtype"] == "first_error_step" and r["_meta"]["answer"] != "none" and not r["_meta"]["cut_gold"]]
bag = lambda s: {a + "||" + b for a, b in parse_steps(s).values()}
dev = {s: [bag(r["state"]) for r in fe if r["_meta"]["source"] == s and split[r["_meta"]["trace_id"]] == "dev"] for s in ("who_and_when", "who_and_when_pro")}
P = {p["id"]: p for p in TG.row_preds(art, dt["traces"], dt["layers"], [r for r in fe if split[r["_meta"]["trace_id"]] == "test"], gate_off=True)}
out = {}
for s in dev:
    rs = [r for r in fe if r["_meta"]["source"] == s and split[r["_meta"]["trace_id"]] == "test"]
    j = np.array([max(len(b & d) / max(len(b | d), 1) for d in dev[s]) for b in (bag(r["state"]) for r in rs)])
    h = np.array([float(max((o for o in P[r["_meta"]["id"]]["probs"] if o != "none"), key=P[r["_meta"]["id"]]["probs"].get) == r["_meta"]["answer"]) for r in rs])
    q = np.quantile(j, [1 / 3, 2 / 3]); b = np.digitize(j, q)
    out[s] = {"jaccard_median": float(np.median(j)), "jaccard_max": float(j.max()), "n_ge_0.5": int((j >= .5).sum()), "n": len(rs),
              "hit_by_overlap_tercile": [float(h[b == i].mean()) for i in range(3)]}
print(json.dumps(out, indent=1)); json.dump(out, open(f"{ROOT}/results/final_dupcheck.json", "w"), indent=1)
