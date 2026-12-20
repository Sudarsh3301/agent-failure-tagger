"""Refit heads on fine-tuned features. Stage 1 (--extract-only): layer-12 mean-pooled step features from the seed-0 fine-tune's LAST checkpoint (cap 8192) -> <ckpt>/feats_<tag>_cap<cap>.pkl.
Stage 2: feature-shift + head-mismatch diagnostics, refit (a-ft) hidden-only and (b-ft) F-recipe on fine-tuned features, eval on val + fold 0 vs frozen (a),(b).
python ft_refit.py --extract-only ; python ft_refit.py   -> results/ft_refit.{md,json}. Val + fold 0 only; test halves never read; artifacts/ and existing results untouched."""
import os, sys, json, time, pickle, argparse
ap = argparse.ArgumentParser(); ap.add_argument("--ckpt-dir", default="~/afm/runs/ft_s0"); ap.add_argument("--tag", default="last"); ap.add_argument("--cap", type=int, default=8192)
ap.add_argument("--extract-only", action="store_true"); ap.add_argument("--states-from", default=None, help="P2e: dir with rows_full2 (train/val/ood_dev.jsonl, trace_set.json); overrides states, restricts traces"); ap.add_argument("--suffix", default=""); ap.add_argument("--limit", type=int, default=0, help="extract a seeded random sample of N traces"); ap.add_argument("--fla-conv", action="store_true", help="fla Triton conv (must match the run that trained the checkpoint)"); ap.add_argument("--out", default="ft_refit", help="results/<out>.{md,json}"); ARGS = ap.parse_args()
D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, D); CK = os.path.expanduser(ARGS.ckpt_dir); FC = f"{CK}/feats_{ARGS.tag}_cap{ARGS.cap}{ARGS.suffix}.pkl"
sys.argv = sys.argv[:1]

if ARGS.extract_only or not os.path.exists(FC):
    import numpy as np, torch, torch.nn as nn
    exec(compile(open(f"{D}/probe_p2.py", encoding="utf8").read().split("res = {}")[0], "probe_p2_setup", "exec"))  # Tdev, fold, okt, states, tids, PF, Ttr
    from cache_feats import step_spans
    Tva = PF.ld("val")["traces"]
    for r in PF.rows_of("val") + PF.rows_of("train"): states.setdefault(r["_meta"]["trace_id"], r["state"])
    trn_dev = [t for t in tids if t in okt and fold[t] != 0]; ood_dev = [t for t in tids if t in okt and fold[t] == 0]
    if ARGS.fla_conv: import fla_conv; fla_conv.patch(); print("conv: fla Triton causal_conv1d", flush=True)
    from kev.checkpoint import Checkpoint, LoadOptions
    from peft import LoraConfig, get_peft_model
    tok, model = Checkpoint("jaredpalmer/kev-0.8b").load("cuda", LoadOptions(dtype=torch.bfloat16)); lm = model.lm
    lm.layers = nn.ModuleList(list(lm.layers)[:12]); lm.config.num_hidden_layers = 12; lm.config.layer_types = lm.config.layer_types[:12]; lm.norm = nn.Identity()
    for p in lm.parameters(): p.requires_grad_(False)
    plm = get_peft_model(lm, LoraConfig(r=16, lora_alpha=32, lora_dropout=.05, target_modules=["in_proj_qkv", "in_proj_z", "out_proj", "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    d = f"{CK}/{ARGS.tag}"; miss = plm.load_state_dict(torch.load(f"{d}/lora.pt"), strict=False); assert not [k for k in miss.missing_keys if "lora_" in k] and not miss.unexpected_keys, miss
    plm.eval()   # LoRA kept unmerged (identical maths to merged; avoids bf16 merge rounding, matches the features the fine-tune's own heads were trained on)

    @torch.no_grad()
    def pooled(state, cap):   # same as train_p3.pooled
        spans = step_spans(state); enc = tok(state, return_offsets_mapping=True, add_special_tokens=False); ids, off = enc["input_ids"], np.array(enc["offset_mapping"])
        if len(ids) > cap: c = len(ids) - cap; ids, off = ids[c:], off[c:]; spans = [s for s in spans if s[1] >= off[0][0]]
        h = plm(input_ids=torch.tensor([ids], device="cuda"), use_cache=False).last_hidden_state[0].float(); ks, V = [], []
        for k, s0, s1 in spans:
            i, j = np.searchsorted(off[:, 0], s0, "left"), np.searchsorted(off[:, 0], s1, "left")
            if j > i: ks.append(k); V.append(h[i:j].mean(0))
        return ks, torch.stack(V).half().cpu().numpy()
    groups = {"train": list(Ttr), "dev": trn_dev + ood_dev, "val": sorted(Tva)}; feats, secs = {}, {}
    if ARGS.states_from:
        import random; SF = os.path.expanduser(ARGS.states_from); keep = set(json.load(open(f"{SF}/trace_set.json")))
        for sp in ("train", "val", "ood_dev"):
            for l in open(f"{SF}/{sp}.jsonl", encoding="utf8"): r = json.loads(l); states[r["_meta"]["trace_id"]] = r["state"]
        groups = {g: [t for t in ids if t in keep] for g, ids in groups.items()}
        if ARGS.limit:
            allt = sorted(t for ids in groups.values() for t in ids); pick = set(random.Random(0).sample(allt, ARGS.limit)); groups = {g: [t for t in ids if t in pick] for g, ids in groups.items()}
    if os.path.exists(FC + ".part"): feats, secs = pickle.load(open(FC + ".part", "rb"))
    for g, ids in groups.items():
        t0 = time.time(); todo = [t for t in ids if t not in feats]
        for n, t in enumerate(todo):
            feats[t] = pooled(states[t], ARGS.cap)
            if n % 100 == 0: print(f"{g} {n}/{len(todo)} {time.time()-t0:.0f}s", flush=True)
            if n % 400 == 399: pickle.dump((feats, secs), open(FC + ".part", "wb"))
        if todo: secs[g] = (len(todo), time.time() - t0)
        print(f"DONE {g}: {len(ids)} traces, new {len(todo)}, {secs.get(g, (0, 0))[1]:.0f}s, peak {torch.cuda.max_memory_allocated()/2**30:.2f}GB", flush=True)
    pickle.dump({"feats": feats, "secs": secs, "ckpt": d, "cap": ARGS.cap}, open(FC, "wb"))
    if os.path.exists(FC + ".part"): os.remove(FC + ".part")
    if ARGS.extract_only: sys.exit(0)

# ======================= stage 2 =======================
src = open(f"{D}/controls_ft.py", encoding="utf8").read(); pre = src.split("# ---------------- arms", 1)[0]
exec(compile(pre, "controls_pre", "exec"))   # Ttr, Tdev, Tva, trn_dev, ood_dev, li, layers, REPS, states, PF, P, E, H_A, fit_heads, np_fn, make_preds, FE, SE, arrays, metrics, KEYS, G, SRCS, NB ...
import torch
assert li == 0, li
Z = pickle.load(open(FC, "rb")); F = Z["feats"]; SECS = Z["secs"]; TT0 = time.time()
arms, folds0, cs, f0_const = pickle.load(open(os.path.expanduser("~/afm/runs/ctrl_arms.pkl"), "rb"))   # frozen (a),(b),(c0) arrays from ft_compare's cache (same code as ft_controls)
ftT = lambda T, ids: {t: {**T[t], "ks": F[t][0], "X": F[t][1].astype(np.float16)[None]} for t in ids}
Ttr_f = ftT(Ttr, list(Ttr)); Tdev_f = ftT(Tdev, trn_dev + ood_dev); Tva_f = ftT(Tva, list(Tva))
ksmis = {n: sum(F[t][0] != T[t]["ks"] for t in ids) for n, T, ids in (("train", Ttr, list(Ttr)), ("dev", Tdev, trn_dev + ood_dev), ("val", Tva, list(Tva)))}; print("ks mismatches frozen vs ft", ksmis, flush=True)

# ---- 2. feature-shift diagnostic on val (per source)
shift = {}
allfr = np.concatenate([Tva[t]["X"][li].astype(np.float32) for t in Tva]); allft = np.concatenate([Tva_f[t]["X"][0].astype(np.float32) for t in Tva]); mfr, mft = allfr.mean(0), allft.mean(0)
cosf = lambda a, b: (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-9)
for s in SRCS + ("all",):
    ts = [t for t in Tva if s == "all" or Tva[t]["source"] == s]; a = np.concatenate([Tva[t]["X"][li].astype(np.float32) for t in ts]); b = np.concatenate([Tva_f[t]["X"][0].astype(np.float32) for t in ts])
    shift[s] = dict(n_steps=len(a), cos_raw=float(cosf(a, b).mean()), cos_centered=float(cosf(a - mfr, b - mft).mean()), rel_l2=float((np.linalg.norm(a - b, axis=1) / np.linalg.norm(a, axis=1)).mean()),
                    norm_ratio=float((np.linalg.norm(b, axis=1) / np.linalg.norm(a, axis=1)).mean()), mean_vec_cos=float(cosf(a.mean(0)[None], b.mean(0)[None])[0]))
hd = torch.load(f"{CK}/{ARGS.tag}/heads.pt", map_location="cpu"); H_FT = dict(Wstep=hd["step.weight"].numpy(), bstep=hd["step.bias"].numpy(), wG=hd["gate.weight"][0].numpy(), bG=float(hd["gate.bias"][0]), pos_w=H_A["pos_w"])
rel = lambda x, y: float(np.linalg.norm(x - y) / np.linalg.norm(y))
headmove = dict(err_head_rel=rel(H_FT["Wstep"][0], H_A["Wstep"][0]), first_head_rel=rel(H_FT["Wstep"][1], H_A["Wstep"][1]), gate_rel=rel(H_FT["wG"], H_A["wG"]),
                err_bias=(float(H_FT["bstep"][0]), float(H_A["bstep"][0])), first_bias=(float(H_FT["bstep"][1]), float(H_A["bstep"][1])), gate_bias=(H_FT["bG"], H_A["bG"]))
print("shift", json.dumps(shift), "\nheadmove", json.dumps(headmove), flush=True)

# ---- val arms
va = dict(arms); va = {n: arms[n] for n in ("a", "b")}
va["a_on_ft"] = arrays(make_preds(Tva_f, rv, np_fn(H_A, Tva_f)))        # original frozen (a) heads on fine-tuned features
va["ft_own"] = arrays(make_preds(Tva_f, rv, np_fn(H_FT, Tva_f)))        # the fine-tune's own heads on fine-tuned features
_fr = f"{CK}/final_{ARGS.tag}_cap{ARGS.cap}.pkl"   # the run's stored val outputs exist only for checkpoints it evaluated in full (last, step0)
if os.path.exists(_fr):
    Zr = pickle.load(open(_fr, "rb")); ref_ft = arrays(make_preds(Tva, rv, lambda t: Zr["val"][t]))
    repro = dict(nll_mine=float(va["ft_own"]["nll"].mean()), nll_run=float(ref_ft["nll"].mean()), max_abs_nll_diff=float(np.abs(va["ft_own"]["nll"] - ref_ft["nll"]).max()), none_mine=float(va["ft_own"]["pn"].mean()), none_run=float(ref_ft["pn"].mean()))
else: repro = dict(nll_mine=float(va["ft_own"]["nll"].mean()), nll_run=float("nan"), max_abs_nll_diff=float("nan"), none_mine=float(va["ft_own"]["pn"].mean()), none_run=float("nan"))
print("repro check", repro, flush=True)
Tall_f = {**Ttr_f, **{t: Tdev_f[t] for t in trn_dev}}
t0 = time.time(); H_AFT = fit_heads(Tall_f); print("(a-ft) fit", round(time.time() - t0), "s", flush=True); va["a_ft"] = arrays(make_preds(Tva_f, rv, np_fn(H_AFT, Tva_f)))
def build_b(T, Td):
    Tb = dict(T)
    for t in trn_dev:
        Tb[t] = Td[t]
        for i in range(REPS - 1): Tb[f"{t}#r{i}"] = Td[t]; states[f"{t}#r{i}"] = states[t]
    return Tb
t0 = time.time(); predBF = PF.fit(build_b(Ttr_f, Tdev_f), layers, states); print("(b-ft) fit", round(time.time() - t0), "s", flush=True)
va["b_ft"] = arrays({p["id"]: p for p in predBF(Tva_f, rv)})
rows0 = [r for r in dev_fe if fold[r["_meta"]["trace_id"]] == 0]; ood_f = {t: Tdev_f[t] for t in ood_dev}

# ---- fold 0 (which-step Hit@1 + which-step NLL), n=43 as in controls
f0t = [t for t in ood_dev if not np.isnan(folds0["a"].get(t, np.nan)) and t in folds0["b"]]; f0h, f0n = {}, {}
def f0_np(name, h):
    fn = np_fn(h, Tdev_f); hh, nn_ = {}, {}
    for t in f0t:
        ks, e, d, g = fn(t); fe = int(Tdev[t]["fe"]); hh[t] = float(ks[int(np.argmax(d))] == fe); nn_[t] = float(-np.log(max(d[ks.index(fe)], 1e-6)))
    f0h[name], f0n[name] = hh, nn_
f0_np("a_ft", H_AFT); f0_np("a_on_ft", H_A); f0_np("ft_own", H_FT)
def f0_probs(name, pred, T_rows):
    hh, nn_ = {}, {}
    for r in T_rows:
        t = r["_meta"]["trace_id"]
        if t not in f0t: continue
        pr = {o: v for o, v in pred[r["_meta"]["id"]]["probs"].items() if o != "none"}; z = sum(pr.values()); pr = {o: v / z for o, v in pr.items()}
        hh[t] = float(max(pr, key=pr.get) == r["_meta"]["answer"]); nn_[t] = float(-np.log(max(pr.get(r["_meta"]["answer"], 0), 1e-6)))
    f0h[name], f0n[name] = hh, nn_
f0_probs("b_ft", {p["id"]: p for p in predBF(ood_f, rows0, gate_off=True)}, rows0)
# frozen (a),(b) fold-0 which-step NLL from the frozen features (same code path)
fa = np_fn(H_A, Tdev); f0h["a"], f0n["a"] = {}, {}
for t in f0t:
    ks, e, d, g = fa(t); fe = int(Tdev[t]["fe"]); f0h["a"][t] = folds0["a"][t]; f0n["a"][t] = float(-np.log(max(d[ks.index(fe)], 1e-6)))
Tb_fr = build_b(Ttr, Tdev); t0 = time.time(); predBfr = PF.fit(Tb_fr, layers, states); print("(b) frozen refit (for train NLL / fold-0 NLL)", round(time.time() - t0), "s", flush=True)
f0_probs("b", {p["id"]: p for p in predBfr({t: Tdev[t] for t in ood_dev}, rows0, gate_off=True)}, rows0)
chk = np.mean([abs(f0h["b"][t] - folds0["b"][t]) for t in f0t]); print("frozen (b) refit fold0 hit vs cached max diff", chk, flush=True)

# ---- train-set first-error NLL (in-domain train rows, label-seen by the backbone) to flag over-confidence
rtr = [r for r in PF.rows_of("train") if r["_meta"]["qtype"] == "first_error_step" and r["_meta"]["trace_id"] in Ttr and not r["_meta"].get("cut_gold")]
def trnll(preds): st = [E.row_stats(r, preds[r["_meta"]["id"]]) for r in rtr]; return dict(nll=float(np.mean([s["nll"] for s in st])), none=float(np.mean([s["pred_none"] for s in st])), n=len(st))
TR = {"a": trnll(make_preds(Ttr, rtr, np_fn(H_A, Ttr))), "a_ft": trnll(make_preds(Ttr_f, rtr, np_fn(H_AFT, Ttr_f))), "ft_own": trnll(make_preds(Ttr_f, rtr, np_fn(H_FT, Ttr_f))),
      "b": trnll({p["id"]: p for p in predBfr(Ttr, rtr)}), "b_ft": trnll({p["id"]: p for p in predBF(Ttr_f, rtr)})}
print("train NLL", json.dumps(TR), flush=True)

# ---- bootstrap (same resample stream as ft_controls / ft_compare: default_rng(0), one integers(0,G,G) per resample)
pt = {n: metrics(a, ONE_F, ONE_S) for n, a in va.items()}; rng = np.random.default_rng(0); boots = {n: [] for n in va}; t0 = time.time()
for _ in range(NB):
    c = np.bincount(rng.integers(0, G, G), minlength=G).astype(float); wf, ws = c[fe_gi], c[se_gi]
    for n in boots: boots[n].append(metrics(va[n], wf, ws))
print("bootstrap", round(time.time() - t0), "s", flush=True)
def cim(n, k, ref=None):
    v = np.array([b[k] - (boots[ref][i][k] if ref else 0) for i, b in enumerate(boots[n])]); v = v[~np.isnan(v)]; return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
PAIRS = [("a_ft", "a"), ("b_ft", "b"), ("b_ft", "a_ft"), ("a_on_ft", "a"), ("ft_own", "a"), ("a_ft", "ft_own")]
res = {"ksmis": ksmis, "secs": {k: dict(n=v[0], s=v[1], s_per_trace=v[1] / max(v[0], 1)) for k, v in SECS.items()}, "shift": shift, "headmove": headmove, "repro": repro, "point": pt, "ci": {n: {k: cim(n, k) for k in KEYS} for n in va},
       "pairs": {f"{x}_vs_{y}": {k: [pt[x][k] - pt[y][k]] + cim(x, k, y) for k in KEYS} for x, y in PAIRS}, "train_nll": TR, "n_val_rows": dict(first_error=len(FE), step=len(SE), groups=G)}
grp0 = np.array([Tdev[t]["group"] for t in f0t]); ug0 = sorted(set(grp0)); gi0 = np.array([ug0.index(g) for g in grp0]); r0 = np.random.default_rng(1); cs0 = [np.bincount(r0.integers(0, len(ug0), len(ug0)), minlength=len(ug0)) for _ in range(NB)]
res["fold0"] = {"n": len(f0t)}
for nm in ("a", "b", "a_on_ft", "ft_own", "a_ft", "b_ft"):
    h = np.array([f0h[nm][t] for t in f0t]); q = np.array([f0n[nm][t] for t in f0t]); ent = {"hit1": float(h.mean()), "nll": float(q.mean())}
    for key, v in (("hit1", h), ("nll", q)): ent[key + "_ci"] = [float(np.percentile([(v * c[gi0]).sum() / c[gi0].sum() for c in cs0], p)) for p in (2.5, 97.5)]
    res["fold0"][nm] = ent
for x, y in (("a_ft", "a"), ("b_ft", "b")):
    for key, M in (("hit1", f0h), ("nll", f0n)):
        dv = np.array([M[x][t] - M[y][t] for t in f0t]); bs = [(dv * c[gi0]).sum() / c[gi0].sum() for c in cs0]; res["fold0"][f"d{key}_{x}_vs_{y}"] = [float(dv.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
res["runtime_s"] = round(time.time() - TT0); json.dump(res, open(f"{ROOT}/results/{ARGS.out}.json", "w"), indent=1, default=float)

# ---- markdown
f3 = lambda x: f"{x:.3f}"; fc = lambda n, k: f"{pt[n][k]:.3f} [{res['ci'][n][k][0]:.3f}, {res['ci'][n][k][1]:.3f}]"; fd = lambda v: f"{v[0]:+.4f} [{v[1]:+.4f}, {v[2]:+.4f}]"
NM = {"a": "(a) frozen hidden-only LR", "b": "(b) frozen F-recipe minus fold 0", "a_on_ft": "frozen (a) heads on fine-tuned features", "ft_own": "fine-tune's own heads on fine-tuned features", "a_ft": "(a-ft) hidden-only refit on fine-tuned features", "b_ft": "(b-ft) F-recipe refit on fine-tuned features"}
def table(names, ci=True):
    L = ["| arm | NLL pooled | NLL APB | NLL CTB | Hit@1 APB / CTB | step AUROC APB | step AUROC CTB | gate AUROC APB / CTB | none-rate APB / CTB |", "|---|---|---|---|---|---|---|---|---|"]
    for n in names:
        p = pt[n]; L.append(f"| {NM[n]} | {fc(n,'nll_all')} | {fc(n,'nll_agentprocessbench')} | {fc(n,'nll_codetracebench')} | {p['hit_agentprocessbench']:.3f} / {p['hit_codetracebench']:.3f} | {fc(n,'sauc_agentprocessbench')} | {fc(n,'sauc_codetracebench')} | {p['gauc_agentprocessbench']:.3f} / {p['gauc_codetracebench']:.3f} | {p['none_agentprocessbench']:.2f} / {p['none_codetracebench']:.2f} |")
    return L
L = ["# Head refit on fine-tuned features (19 Dec, generated by scripts/ft_refit.py)", "",
     f"Fine-tune = seed-0 LoRA, `{ARGS.tag}` checkpoint of `{ARGS.ckpt_dir}`, LoRA unmerged, cap {ARGS.cap}. Features = layer-12 mean-pooled step vectors. Val = {len(FE)} first-error rows, {len(SE)} step rows, {G} groups; fold 0 n={len(f0t)}. Group bootstrap on `_meta.group`, {NB} resamples, same resamples for every arm; dNLL < 0 is better. Test halves not read.", "",
     "## 1. Feature extraction", "", "| split | traces | seconds | s/trace |", "|---|---|---|---|"] + [f"| {k} | {v['n']} | {v['s']:.0f} | {v['s_per_trace']:.2f} |" for k, v in res["secs"].items()] + [
     "", f"Step-key mismatches frozen vs fine-tuned extraction (traces): {ksmis}. Reproduction check, fine-tune's own heads on my features vs the run's stored val outputs: NLL {repro['nll_mine']:.4f} vs {repro['nll_run']:.4f} (max per-row |diff| {repro['max_abs_nll_diff']:.4f}), none-rate {repro['none_mine']:.3f} vs {repro['none_run']:.3f}.", "",
     "## 2. Feature shift and head mismatch (val)", "", "Frozen vs fine-tuned step vectors (per step; cos centred = after subtracting each side's mean val vector, since raw cosine is dominated by a shared offset):", "",
     "| source | steps | cos raw | cos centred | rel. L2 shift | norm ratio ft/frozen | cos of mean vectors |", "|---|---|---|---|---|---|---|"] + [f"| {s} | {v['n_steps']} | {v['cos_raw']:.4f} | {v['cos_centered']:.4f} | {v['rel_l2']:.3f} | {v['norm_ratio']:.3f} | {v['mean_vec_cos']:.4f} |" for s, v in shift.items()] + [
     "", f"Head movement during fine-tune (relative L2 of weights vs init (a)): error head {headmove['err_head_rel']:.2e}, first-error head {headmove['first_head_rel']:.2e}, gate {headmove['gate_rel']:.2e}; biases (ft, init): error {headmove['err_bias'][0]:.3f}/{headmove['err_bias'][1]:.3f}, first-error {headmove['first_bias'][0]:.3f}/{headmove['first_bias'][1]:.3f}, gate {headmove['gate_bias'][0]:.3f}/{headmove['gate_bias'][1]:.3f}.", "",
     "Which heads read the fine-tuned features (point [95% CI]):", ""] + table(["a", "a_on_ft", "ft_own"]) + ["", "## 3. Refit heads on fine-tuned features", ""] + table(["a", "a_ft", "b", "b_ft"]) + ["",
     "Paired deltas, point [95% CI]:", "", "| pair | dNLL pooled | dNLL APB | dNLL CTB | dHit@1 pooled | dStepAUROC APB | dStepAUROC CTB | dGateAUROC APB | dGateAUROC CTB |", "|---|---|---|---|---|---|---|---|---|"]
KD = ["nll_all", "nll_agentprocessbench", "nll_codetracebench", "hit_all", "sauc_agentprocessbench", "sauc_codetracebench", "gauc_agentprocessbench", "gauc_codetracebench"]
for x, y in PAIRS: L.append(f"| {x} - {y} | " + " | ".join(fd(res["pairs"][f"{x}_vs_{y}"][k]) for k in KD) + " |")
L += ["", f"## 4. Fold 0 (which-step only, n={len(f0t)}; no gate labels there)", "", "| arm | Hit@1 [CI] | which-step NLL [CI] |", "|---|---|---|"] + [f"| {NM[n]} | {res['fold0'][n]['hit1']:.3f} [{res['fold0'][n]['hit1_ci'][0]:.3f}, {res['fold0'][n]['hit1_ci'][1]:.3f}] | {res['fold0'][n]['nll']:.3f} [{res['fold0'][n]['nll_ci'][0]:.3f}, {res['fold0'][n]['nll_ci'][1]:.3f}] |" for n in ("a", "a_on_ft", "ft_own", "a_ft", "b", "b_ft")] + [""]
for k in ("hit1_a_ft_vs_a", "hit1_b_ft_vs_b", "nll_a_ft_vs_a", "nll_b_ft_vs_b"):
    kk = "d" + k; L.append(f"- fold 0 d{k.split('_')[0]} {k.split('_', 1)[1].replace('_vs_', ' - ')}: {fd(res['fold0'][kk])}")
L += ["", f"## 5. Train-set first-error NLL (in-domain train, {TR['a']['n']} rows; the fine-tuned backbone saw these traces)", "", "| arm | train NLL | train none-rate | val NLL pooled | val none-rate (APB / CTB) |", "|---|---|---|---|---|"]
for n in ("a", "a_ft", "ft_own", "b", "b_ft"): L.append(f"| {NM[n]} | {TR[n]['nll']:.3f} | {TR[n]['none']:.2f} | {pt[n]['nll_all']:.3f} | {pt[n]['none_agentprocessbench']:.2f} / {pt[n]['none_codetracebench']:.2f} |")
L.append(f"\nRuntime of stage 2: {res['runtime_s']} s.")
open(f"{ROOT}/results/{ARGS.out}.md", "w", encoding="utf8").write("\n".join(L) + "\n"); print("\n".join(L))
