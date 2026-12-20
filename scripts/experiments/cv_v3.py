"""cv_v3: 5-fold task-grouped CV of the v3 recipe + three CPU bets. CPU only, never reads test splits.
python cv_v3.py ft|frozen|ml3|ml4   : fit per fold, save held-out predictions -> local/scratch_cv_<tag>.pkl
python cv_v3.py report              : metrics, bootstraps, verdicts -> results/cv_v3.{md,json}
Folds: in-domain train+val pooled, grouped by union(group, task text) (5 folds); Who&When dev-half traces use the existing 5 task-grouped dev folds, fold k held out together."""
import os, sys, json, math, time, pickle, functools, inspect
D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, D); STAGE = sys.argv[1]; sys.argv = sys.argv[:1]
exec(compile(open(f"{D}/p2_wwp.py", encoding="utf8").read().split("WS = [int")[0], "p2_wwp_setup", "exec"))
import warnings, random, collections
warnings.simplefilter("ignore")
from sklearn.model_selection import GroupKFold
import tagger as TG
PF.parse_steps = functools.lru_cache(maxsize=None)(parse_steps)   # speed only: same function, memoised
src = inspect.getsource(PF.fit); a, b = src.index("    # step_is_error head"), src.index("    def predict")
exec((src[:a] + "    mA = None; cat = None; XA = None; scA = None\n" + src[b:]).replace("def fit(", "def fit_fast(", 1), PF.__dict__)   # step_is_error head not needed here
HP = dict(C=.3, CG=.003, wh=.05); LF = [12]; T00 = time.time()
SCR = lambda n: f"{ROOT}/local/scratch_cv_{n}.pkl"
# ---------------- folds (deterministic)
dev_all = [t for t in tids if t in okt]
poolf = {**Ttr, **Tva}; tl_ = lambda t: states[t].split("\n")[0][:300]
par = {}
def find(x):
    par.setdefault(x, x)
    while par[x] != x: par[x] = par[par[x]]; x = par[x]
    return x
for t in poolf: par[find(("t", tl_(t)))] = find(("g", poolf[t]["group"]))
comp = collections.defaultdict(list)
for t in poolf: comp[find(("t", tl_(t)))].append(t)
comps = sorted(comp.values(), key=lambda c: (-len(c), c[0])); random.Random(0).shuffle(comps)
pfold, size, gid = {}, [0] * 5, {}
for ci_, c in enumerate(sorted(comps, key=len, reverse=True)):
    k = int(np.argmin(size)); size[k] += len(c)
    for t in c: pfold[t] = k; gid[t] = ci_
dfold = {t: fold[t] for t in dev_all}
nst = lambda t: max(parse_steps(states[t])); mean_of = lambda x: x["X"][0].astype(np.float32).mean(0)
def views(tag):
    if tag == "ft": return {**Ttr_f, **Tv_f}, Td_f, True
    idx = {"frozen": [0], "ml3": [0, 1, 3], "ml4": [0, 1, 3, 7]}[tag]
    cv = lambda v: {**v, "X": np.concatenate([v["X"][i] for i in idx], -1).astype(np.float16)[None]}
    return {t: cv(v) for t, v in poolf.items()}, {t: cv(Tdev[t]) for t in dev_all}, False
frows = lambda T: [{"_meta": {"id": f"cv/{t}", "trace_id": t, "qtype": "first_error_step"}, "questions": {"q": {"criteria": [str(k) for k in T[t]["ks"]] + ["none"]}}} for t in T]
def dists(predict, T):
    out = {}
    for p in predict(T, frows(T), gate_off=True):
        t = p["id"][3:]; d = {k: p["probs"][str(k)] for k in T[t]["ks"]}; z = sum(d.values()); out[t] = {k: v / z for k, v in d.items()}
    return out
def train_set(P, Dv, k, wwp):
    T = {t: P[t] for t in P if pfold[t] != k} if k is not None else dict(P)
    dtr = [t for t in dev_all if k is None or dfold[t] != k]
    for t in dtr:
        T[t] = Dv[t]
        for i in range(REPS - 1): T[f"{t}#r{i}"] = Dv[t]; states[f"{t}#r{i}"] = states[t]
    if wwp:
        for t in wtrain: T[t] = WT[t]
    return T, dtr
def flag_inputs(P, Dv, k, wwp, T, dtr):   # fold-correct Flag stack inputs: everything inside the training folds, inner 5-fold OOF
    trm = [t for t in P if pfold[t] != k and P[t]["fe"] is not None]; te = [t for t in P if pfold[t] == k and P[t]["fe"] is not None]
    lbl = lambda x: PF.P.gold_fe(x) is not None
    Xtr = np.stack([mean_of(P[t]) for t in trm]); ytr = np.array([lbl(P[t]) for t in trm]); Xte = np.stack([mean_of(P[t]) for t in te])
    Xd = np.stack([mean_of(Dv[t]) for t in dtr]); yd = np.array([lbl(Dv[t]) for t in dtr]); Xw = np.stack([mean_of(WT[t]) for t in wtrain]); yw = np.array([lbl(WT[t]) for t in wtrain])
    def gate_fit(blocks):
        X = np.vstack([np.repeat(x, r, 0) for x, y, r in blocks]); y = np.concatenate([np.repeat(y_, r) for x, y_, r in blocks]); sc_ = StandardScaler().fit(X)
        m = LogisticRegression(C=HP["CG"], max_iter=300).fit(sc_.transform(X), y); return lambda Z: m.decision_function(sc_.transform(Z))
    bl = lambda tr: [(Xtr[tr], ytr[tr], 1), (Xd, yd, REPS)] + ([(Xw, yw, 1)] if wwp else [])
    fid = np.zeros(len(trm), int)
    for j, (_, ti) in enumerate(GroupKFold(5).split(Xtr, ytr, [tl_(t) for t in trm])): fid[ti] = j
    go = np.zeros(len(trm))
    for j in range(5): go[fid == j] = gate_fit(bl(fid != j))(Xtr[fid == j])
    gte = gate_fit(bl(np.ones(len(trm), bool)))(Xte)
    lastx = lambda t: TG.last2_text(parse_steps(states[t])); vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=50000, sublinear_tf=True).fit([lastx(t) for t in trm])
    Vtr, Vte = vec.transform([lastx(t) for t in trm]), vec.transform([lastx(t) for t in te])
    def tf(lab):   # TF-IDF last-2 LR logit; OOF on train, full-fit on held-out. lab(t) -> True/False/None
        ii = [i for i, t in enumerate(trm) if lab(t) is not None]; y = np.array([bool(lab(trm[i])) for i in ii]); o = np.zeros(len(trm)); fi = fid[ii]
        for j in range(5):
            m = LogisticRegression(C=1, max_iter=300).fit(Vtr[ii][fi != j], y[fi != j]); tj = np.where(fid == j)[0]; o[tj] = m.decision_function(Vtr[tj])
        return o, LogisticRegression(C=1, max_iter=300).fit(Vtr[ii], y).decision_function(Vte)
    tf_rf = tf(failed); tf_he = tf(lambda t: P[t]["fe"] != "none")
    ctb = lambda ts: np.array([float(P[t]["source"] == "codetracebench") for t in ts]); ln = lambda ts: np.log([nst(t) for t in ts])
    Xs = lambda g, tfv, ts: np.column_stack([g, tfv, ln(ts), ctb(ts)])
    def stk(Xa, y, Xt, C): sc_ = StandardScaler().fit(Xa); return LogisticRegression(C=C, max_iter=500).fit(sc_.transform(Xa), y).decision_function(sc_.transform(Xt))
    ri = [i for i, t in enumerate(trm) if failed(t) is not None]; yrf = np.array([bool(failed(trm[i])) for i in ri]); yhe = np.array([P[t]["fe"] != "none" for t in trm])
    A_rf, T_rf = Xs(go, tf_rf[0], trm), Xs(gte, tf_rf[1], te); A_he, T_he = Xs(go, tf_he[0], trm), Xs(gte, tf_he[1], te); out = {}
    for C in (.1, .3, 1, 3):
        rf = stk(A_rf[ri], yrf, T_rf, C); he_old = stk(A_rf, yhe, T_rf, C); he_new = stk(A_he, yhe, T_he, C)
        for i, t in enumerate(te): out.setdefault(t, {}).update({f"rf_C{C}": float(rf[i]), f"he_old_C{C}": float(he_old[i]), f"he_new_C{C}": float(he_new[i])})
    for i, t in enumerate(te): out[t]["gate"] = float(gte[i])
    return out
if STAGE != "report":
    tag = STAGE; P, Dv, is_ft = views(tag); wwp = is_ft; L = {"ft": 1, "frozen": 1, "ml3": 3, "ml4": 4}[tag]
    hp = dict(HP, wh=HP["wh"] / math.sqrt(L)); res = dict(dist={}, flag={}, wwp_dev={})
    for k in range(5):
        T, dtr = train_set(P, Dv, k, wwp); t0 = time.time(); predict = PF.fit_fast(T, LF, states, **hp)
        held = {t: P[t] for t in P if pfold[t] == k}; held.update({t: Dv[t] for t in dev_all if dfold[t] == k}); res["dist"].update(dists(predict, held))
        if is_ft: res["flag"].update(flag_inputs(P, Dv, k, wwp, T, dtr))
        print(tag, "fold", k, "train", len(T), "held", len(held), "secs", round(time.time() - t0), flush=True)
    if is_ft:   # guard: fit on all folds, score wwp2_dev
        T, _ = train_set(P, Dv, None, True); predict = PF.fit_fast(T, LF, states, **hp); wd = {it["t"]: WT[it["t"]] for it in WD}; res["wwp_dev"] = dists(predict, wd); print("wwp2_dev guard fit done", flush=True)
    pickle.dump(res, open(SCR(tag), "wb")); print("saved", tag, round(time.time() - T00), flush=True); sys.exit()
exec(open(f"{D}/cv_v3_report.py", encoding="utf8").read())
