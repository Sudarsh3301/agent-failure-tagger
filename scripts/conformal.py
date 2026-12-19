"""Experiment A: split-conformal first-error sets (APS and LAC) on top of the frozen model F (artifacts/tagger).
In-domain: calibrate on val, evaluate on test (re-uses the test split for a post-hoc calibration of the frozen model).
OOD (Who&When, Pro): calibrate on out-of-fold dev predictions (probe_p2 V3 5-fold, fold models != F), evaluate F on the test halves; gate off, 'none' never gold.
Baseline: smallest 'first k steps' set reaching the same calibration coverage (in-domain: + 'none' always included).
python conformal.py -> results/conformal.md / .json"""
import os, sys, json, collections, random, math
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import probe_final as PF, tagger as TG

ROOT, REPS = PF.ROOT, 7
ALPHAS = (0.2, 0.1)
split = json.load(open(f"{ROOT}/local/rows/ood_split.json"))
layers, Ttr = PF.ld("train")["layers"], PF.ld("train")["traces"]
rt, rv, rtr = PF.rows_of("test"), PF.rows_of("val"), PF.rows_of("train")
fe_ok = lambda rows: [r for r in rows if r["_meta"]["qtype"] == "first_error_step" and not r["_meta"]["cut_gold"]]
SRC_IN, SRC_OOD = ["agentprocessbench", "codetracebench"], ["who_and_when", "who_and_when_pro"]


def collect(preds, rows):
    pm = {p["id"]: p["probs"] for p in preds}
    return [(pm[r["_meta"]["id"]], r["_meta"]["answer"], r["_meta"]["source"]) for r in rows]


# ---------------- conformal machinery
def qhat(scores, alpha):
    n = len(scores); lvl = min(1.0, math.ceil((n + 1) * (1 - alpha)) / n)
    return float(np.quantile(scores, lvl, method="higher"))


def order(p): return sorted(p, key=lambda o: -p[o])


def aps_score(p, o):  # deterministic APS: mass of all options at least as likely as o (ties included)
    return sum(v for v in p.values() if v >= p[o])


def lac_set(p, q):
    s = {o for o, v in p.items() if v >= 1 - q}
    return s or {order(p)[0]}


def aps_set(p, q):
    s = {o for o in p if aps_score(p, o) <= q}
    return s or {order(p)[0]}


def evaluate(cal, tst, alpha, in_domain):
    out = {}
    q_l = qhat([1 - p[g] for p, g, _ in cal], alpha); q_a = qhat([aps_score(p, g) for p, g, _ in cal], alpha)
    # first-k baseline
    def pos(g): return 0 if g == "none" and in_domain else int(g)
    ks = sorted(pos(g) for _, g, _ in cal); n = len(ks); k = ks[min(n - 1, math.ceil((n + 1) * (1 - alpha)) - 1)]
    def base_set(p):
        steps = sorted(int(o) for o in p if o != "none")[:k]; s = {str(x) for x in steps}
        return s | ({"none"} if in_domain else set())
    for name, fn in (("APS", lambda p: aps_set(p, q_a)), ("LAC", lambda p: lac_set(p, q_l)), (f"first-k (k={k})", base_set)):
        S = [(fn(p), g) for p, g, _ in tst]; cov = np.array([g in s for s, g in S], float); sz = np.array([len(s) for s, _ in S], float)
        r = {"n": len(S), "coverage": float(cov.mean()), "mean_size": float(sz.mean()), "median_size": float(np.median(sz)), "singleton": float((sz == 1).mean())}
        if in_domain:
            e = np.array([g != "none" for _, g in S]); r["cov_error_traces"] = float(cov[e].mean()); r["cov_clean_traces"] = float(cov[~e].mean()) if (~e).any() else None
        out[name] = r
    out["_q"] = {"lac": q_l, "aps": q_a, "k": k, "n_cal": len(cal)}
    return out


# ---------------- in-domain: model F, calibrate val, evaluate test
art = TG.load()
dt = PF.ld("test"); Tte = dt["traces"]; Tva = PF.ld("val")["traces"]
cal_in = collect(TG.row_preds(art, Tva, layers, fe_ok(rv)), fe_ok(rv))
tst_in_rows = [r for r in fe_ok(rt) if not r["_meta"]["ood"]]
tst_in = collect(TG.row_preds(art, Tte, layers, tst_in_rows), tst_in_rows)
tst_ood_rows = [r for r in fe_ok(rt) if r["_meta"]["ood"] and split[r["_meta"]["trace_id"]] == "test" and r["_meta"]["answer"] != "none"]
tst_ood = collect(TG.row_preds(art, Tte, layers, tst_ood_rows, gate_off=True), tst_ood_rows)
print("n cal in-domain", len(cal_in), "n test in-domain", len(tst_in), "n test ood", len(tst_ood), flush=True)

# ---------------- OOD: out-of-fold dev predictions, probe_p2 V3 folds (copied construction)
states = {}
for r in rt + rv + rtr: states.setdefault(r["_meta"]["trace_id"], r["state"])
dev_rows = [r for r in rt if split.get(r["_meta"]["trace_id"]) == "dev"]
dev_fe = [r for r in dev_rows if r["_meta"]["qtype"] == "first_error_step" and r["_meta"]["answer"] != "none" and not r["_meta"]["cut_gold"]]
Tdev = {t: v for t, v in Tte.items() if split.get(t) == "dev"}
task = {t: " ".join(states[t].split("\n")[0][6:].lower().split())[:300] for t in Tdev}
okt = {r["_meta"]["trace_id"] for r in dev_fe}; tids = sorted(Tdev)
par = {}
def find(x):
    par.setdefault(x, x)
    while par[x] != x: par[x] = par[par[x]]; x = par[x]
    return x
for t in tids: par[find(("t", task[t]))] = find(("g", Tdev[t]["group"]))
comp = collections.defaultdict(list)
for t in tids: comp[find(("t", task[t]))].append(t)
comps = sorted(comp.values(), key=lambda c: (-len(c), c[0])); random.Random(0).shuffle(comps)
fold, size = {}, [0] * 5
for c in sorted(comps, key=len, reverse=True):
    k = int(np.argmin(size)); size[k] += len(c)
    for t in c: fold[t] = k
print("folds", size, flush=True)
cal_ood = []
for k in range(5):
    trn = [t for t in tids if fold[t] != k and t in okt]; rows = [r for r in dev_fe if fold[r["_meta"]["trace_id"]] == k]
    T = dict(Ttr)
    for t in trn:
        T[t] = Tdev[t]
        for i in range(REPS - 1): T[f"{t}#r{i}"] = Tdev[t]; states[f"{t}#r{i}"] = states[t]
    predict = PF.fit(T, layers, states)
    cal_ood += collect(predict({t: Tdev[t] for t in tids if fold[t] == k}, rows, gate_off=True), rows); print("fold", k, "done", flush=True)

# ---------------- run
J = {"in_domain": {}, "in_domain_persource_cal": {}, "ood": {}, "n": {"cal_in": len(cal_in), "cal_ood": len(cal_ood)}}
for a in ALPHAS:
    for s in SRC_IN:
        J["in_domain"].setdefault(str(a), {})[s] = evaluate(cal_in, [x for x in tst_in if x[2] == s], a, True)
        J["in_domain_persource_cal"].setdefault(str(a), {})[s] = evaluate([x for x in cal_in if x[2] == s], [x for x in tst_in if x[2] == s], a, True)
    for s in SRC_OOD:
        J["ood"].setdefault(str(a), {})[s] = evaluate([x for x in cal_ood if x[2] == s], [x for x in tst_ood if x[2] == s], a, False)
# top-1 reference (argmax Hit@1 on same rows)
J["top1"] = {s: float(np.mean([order(p)[0] == g for p, g, ss in (tst_in + tst_ood) if ss == s])) for s in SRC_IN + SRC_OOD}
json.dump(J, open(f"{ROOT}/results/conformal.json", "w"), indent=1)

f = lambda x: "-" if x is None else f"{x:.2f}"
L = ["# Conformal first-error sets (19 Dec)\n",
     "Frozen model F (artifacts/tagger). Set over {none, step 1..n}. APS = deterministic adaptive prediction set (cumulative mass, top-1 always included); LAC = threshold on p(gold). First-k = smallest 'first k steps' set (+ 'none' in-domain) reaching the same finite-sample calibration coverage level.",
     "**In-domain:** calibrated on in-domain VAL (pooled over both sources, n=%d), evaluated on in-domain TEST per source. This re-uses the test split for a post-hoc calibration of the frozen model (F was not tuned on it, but test was scored before)." % len(cal_in),
     "**OOD:** F was trained on the dev halves, so calibration uses out-of-fold dev predictions of probe_p2 V3 5-fold models (n=%d; fold models see 4/5 of dev, F sees all of it, so F is somewhat stronger than the calibration models: coverage on test may exceed target). Gate off, 'none' removed, never gold. Calibrated per source, evaluated on the TEST halves with F.\n" % len(cal_ood),
     "Top-1 Hit@1 on the evaluated rows: " + ", ".join(f"{s} {v:.2f}" for s, v in J["top1"].items()) + "\n"]
hdr = "| source | target | method | n | coverage | mean size | median size | singleton | cov err/clean |\n|---|---|---|---|---|---|---|---|---|"
def block(title, D, ind):
    L.append(f"## {title}\n"); L.append(hdr)
    for a in ALPHAS:
        for s, res in D[str(a)].items():
            for m, r in res.items():
                if m == "_q": continue
                ec = f"{f(r.get('cov_error_traces'))}/{f(r.get('cov_clean_traces'))}" if ind else "-"
                L.append(f"| {s} | {1-a:.0%} | {m} | {r['n']} | {r['coverage']:.2f} | {r['mean_size']:.2f} | {r['median_size']:.0f} | {r['singleton']:.2f} | {ec} |")
    L.append("")
block("In-domain, pooled val calibration", J["in_domain"], True)
block("In-domain, per-source val calibration (variant)", J["in_domain_persource_cal"], True)
block("OOD test halves (out-of-fold dev calibration)", J["ood"], False)
open(f"{ROOT}/results/conformal.md", "w", encoding="utf8").write("\n".join(L) + "\n"); print("\n".join(L))
