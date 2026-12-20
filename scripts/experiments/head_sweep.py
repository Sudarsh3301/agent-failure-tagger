"""Head-regularisation sweep on fine-tuned features (CPU). Fits the F recipe (probe_final.fit) on in-domain train + Who&When dev folds 1-4 (x REPS),
scores val first-error NLL / Hit@1 and step AUROC, plus fold-0 which-step Hit@1. Picks by pooled val NLL -> results/head_sweep.{md,json}.
python head_sweep.py [--feats ~/afm/runs/ft_full_s0/feats_last_cap8192.pkl]"""
import os, sys, json, time, argparse, itertools
ap = argparse.ArgumentParser(); ap.add_argument("--feats", default="~/afm/runs/ft_full_s0/feats_last_cap8192.pkl"); A_ = ap.parse_args(); sys.argv = sys.argv[:1]
D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, D)
exec(compile(open(f"{D}/probe_p2.py", encoding="utf8").read().split("res = {}")[0], "probe_p2_setup", "exec"))   # PF, E, ROOT, REPS, Ttr, Tdev, tids, okt, fold, states, rv
import pickle
from sklearn.metrics import roc_auc_score
F = pickle.load(open(os.path.expanduser(A_.feats), "rb"))["feats"]; Tva = PF.ld("val")["traces"]
ftT = lambda T, ids: {t: {**T[t], "ks": F[t][0], "X": F[t][1].astype(np.float16)[None]} for t in ids}
trn_dev = [t for t in tids if t in okt and fold[t] != 0]; f0 = [t for t in tids if t in okt and fold[t] == 0]
T = ftT(Ttr, list(Ttr)); Td = ftT(Tdev, trn_dev + f0); Tv = ftT(Tva, list(Tva))
for t in trn_dev:
    T[t] = Td[t]
    for i in range(REPS - 1): T[f"{t}#r{i}"] = Td[t]; states[f"{t}#r{i}"] = states[t]
FE = [r for r in rv if r["_meta"]["qtype"] == "first_error_step" and not r["_meta"]["cut_gold"]]; SE = [r for r in rv if r["_meta"]["qtype"] == "step_is_error" and not r["_meta"]["cut_gold"]]
lab = lambda r: next(iter(r["questions"].values()))["label"]
f0rows = [{"_meta": {"id": f"f0/{t}", "trace_id": t, "qtype": "first_error_step"}, "questions": {"q": {"criteria": [str(k) for k in Td[t]["ks"]] + ["none"]}}} for t in f0 if int(Tdev[t]["fe"]) in Td[t]["ks"]]

def score(pred):
    pv = {p["id"]: p for p in pred(Tv, FE + SE)}; st = [E.row_stats(r, pv[r["_meta"]["id"]]) for r in FE]; o = {}
    nll, hit = np.array([s["nll"] for s in st]), np.array([s["hit"] for s in st], float); src = np.array([r["_meta"]["source"] for r in FE]); o.update(nll=float(nll.mean()), hit=float(hit.mean()))
    for s in ("agentprocessbench", "codetracebench"):
        m = src == s; ss = [r for r in SE if r["_meta"]["source"] == s]
        o[s] = dict(nll=float(nll[m].mean()), hit=float(hit[m].mean()), sauc=float(roc_auc_score([bool(lab(r)) for r in ss], [pv[r["_meta"]["id"]]["p_true"] for r in ss])))
    p0 = pred({t: Td[t] for t in f0}, f0rows, gate_off=True)
    o["fold0_hit"] = float(np.mean([max((x for x in p["probs"] if x != "none"), key=p["probs"].get) == str(int(Tdev[r["_meta"]["trace_id"]]["fe"])) for p, r in zip(p0, f0rows)])); return o

res = []; t0 = time.time()
def run(C, CG, wh):
    pred = PF.fit(T, [12], states, C=C, CG=CG, wh=wh); o = score(pred); o.update(C=C, CG=CG, wh=wh); res.append(o)
    print(f"C={C} CG={CG} wh={wh}: NLL {o['nll']:.4f} hit {o['hit']:.3f} | APB nll {o['agentprocessbench']['nll']:.3f} sauc {o['agentprocessbench']['sauc']:.3f} | CTB nll {o['codetracebench']['nll']:.3f} sauc {o['codetracebench']['sauc']:.3f} | f0 {o['fold0_hit']:.3f} ({time.time()-t0:.0f}s)", flush=True); return o
for C, wh in itertools.product((0.1, 0.3, 1, 3), (0.02, 0.05, 0.1, 0.2)): run(C, .01, wh)
b = min(res, key=lambda o: o["nll"])
for CG in (0.001, 0.003, 0.03, 0.1): run(b["C"], CG, b["wh"])
best = min(res, key=lambda o: o["nll"]); base = next(o for o in res if (o["C"], o["CG"], o["wh"]) == (1, .01, .05))
json.dump({"feats": A_.feats, "grid": res, "best": best, "default": base}, open(f"{ROOT}/results/head_sweep.json", "w"), indent=1)
L = ["# Head-regularisation sweep on fine-tuned features (scripts/head_sweep.py)", "", f"Features: `{A_.feats}`. Fit: in-domain train + Who&When dev folds 1-4 x{REPS}. Score: val (176 first-error rows, 1550 step rows); fold 0 = which-step Hit@1, n={len(f0rows)}. Chosen by pooled val NLL, so the best row's val numbers are optimistic.", "",
     "| C (step heads) | C (gate) | hidden weight | val NLL | Hit@1 | NLL APB / CTB | step AUROC APB / CTB | fold 0 Hit@1 |", "|---|---|---|---|---|---|---|---|"]
for o in sorted(res, key=lambda o: o["nll"]):
    a, c = o["agentprocessbench"], o["codetracebench"]; mk = " **best**" if o is best else (" (default)" if o is base else "")
    L.append(f"| {o['C']} | {o['CG']} | {o['wh']} | {o['nll']:.4f}{mk} | {o['hit']:.3f} | {a['nll']:.3f} / {c['nll']:.3f} | {a['sauc']:.3f} / {c['sauc']:.3f} | {o['fold0_hit']:.3f} |")
open(f"{ROOT}/results/head_sweep.md", "w", encoding="utf8").write("\n".join(L) + "\n"); print("\n".join(L)); print("BEST", json.dumps({k: best[k] for k in ("C", "CG", "wh", "nll")}))
