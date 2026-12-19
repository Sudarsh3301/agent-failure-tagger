"""Run-mode tail of train_p3.py (exec'd in its namespace when --eval-at / --sanity / --final-only is given). Val and fold 0 only; test never touched."""
import pickle, math
ckdir = os.path.expanduser(ARGS.ckpt_dir or "~/afm/runs/ft_run"); os.makedirs(ckdir, exist_ok=True)
SRCS = ("agentprocessbench", "codetracebench"); NB = 2000
FE = [r for r in rv if r["_meta"]["qtype"] == "first_error_step" and not r["_meta"]["cut_gold"]]
SE = [r for r in rv if r["_meta"]["qtype"] == "step_is_error" and not r["_meta"]["cut_gold"]]
lab = lambda r: next(iter(r["questions"].values()))["label"]

def make_preds(rows, outs):   # same clipping/flooring as controls_ft.make_preds / probe_final.predict
    out = {}
    for r in rows:
        m = r["_meta"]; t = m["trace_id"]; q = next(iter(r["questions"].values())); ks, e, dist, g = outs[t]
        if m["qtype"] == "step_is_error":
            k = int(m["id"].rsplit("/", 1)[1]); out[m["id"]] = {"id": m["id"], "p_true": float(sig(e[ks.index(k)])) if k in ks else .5}; continue
        g = min(max(g, 1e-4), 1 - 1e-4); pr = {str(k): g * float(v) for k, v in zip(ks, dist)}; pr["none"] = 1 - g
        p = {o: max(pr.get(o, 0.0), 1e-6) for o in q["criteria"]}; z = sum(p.values()); out[m["id"]] = {"id": m["id"], "probs": {o: v / z for o, v in p.items()}}
    return out

def live_outs(traces, cap, T=Tva):
    plm.eval(); o = {t: scores(T, t, True, cap) for t in traces}; plm.train(); return o

def stats(outs, fe_rows, se_rows):
    pr = make_preds(fe_rows + se_rows, outs); st = [E.row_stats(r, pr[r["_meta"]["id"]]) for r in fe_rows]
    return dict(nll=np.array([s["nll"] for s in st]), hit=np.array([s["hit"] for s in st], float), pn=np.array([s["pred_none"] for s in st], float),
                gate=np.array([1 - pr[r["_meta"]["id"]]["probs"]["none"] for r in fe_rows]), fy=np.array([lab(r) != "none" for r in fe_rows]),
                fsrc=np.array([r["_meta"]["source"] for r in fe_rows]), grp=np.array([r["_meta"]["group"] for r in fe_rows]),
                sp=np.array([pr[r["_meta"]["id"]]["p_true"] for r in se_rows]), sy=np.array([bool(lab(r)) for r in se_rows]), ssrc=np.array([r["_meta"]["source"] for r in se_rows]))

def summ(a):
    o = {"nll_all": float(a["nll"].mean()), "hit_all": float(a["hit"].mean())}
    for s in SRCS:
        m, ms = a["fsrc"] == s, a["ssrc"] == s
        o[s] = dict(n=int(m.sum()), nll=float(a["nll"][m].mean()), hit=float(a["hit"][m].mean()), none=float(a["pn"][m].mean()),
                    sauc=float(roc_auc_score(a["sy"][ms], a["sp"][ms])), gauc=float(roc_auc_score(a["fy"][m], a["gate"][m])))
    return o

def boot_delta(a, a0):   # paired group bootstrap of mean first-error NLL difference vs step 0
    d = a["nll"] - a0["nll"]; u, gi = np.unique(a["grp"], return_inverse=True); r = np.random.default_rng(0); bs = []
    for _ in range(NB):
        c = np.bincount(r.integers(0, len(u), len(u)), minlength=len(u)).astype(float)[gi]; bs.append((c * d).sum() / c.sum())
    return float(d.mean()), [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]

fe_tr = {s: sorted({r["_meta"]["trace_id"] for r in FE if r["_meta"]["source"] == s}) for s in SRCS}
sub_tr = sorted(t for s in SRCS for t in random.Random(0).sample(fe_tr[s], min(60, len(fe_tr[s])))); _st = set(sub_tr)
sub_FE = [r for r in FE if r["_meta"]["trace_id"] in _st]; sub_SE = [r for r in SE if r["_meta"]["trace_id"] in _st]
print(f"RUN MODE: val traces {len(Tva)}, FE rows {len(FE)}, SE rows {len(SE)}, subset traces {len(sub_tr)} ({ {s: min(60, len(fe_tr[s])) for s in SRCS} })", flush=True)

def final_eval(tag, caps=(8192, 6144)):
    for cap in caps:
        t0 = time.time(); o = live_outs(sorted(Tva), cap); o0 = live_outs(ood_dev, cap, Tdev)
        pickle.dump({"val": o, "fold0": o0, "cap": cap}, open(f"{ckdir}/final_{tag}_cap{cap}.pkl", "wb"))
        nbad = len(FE) - len(valid_ids(o, FE)); a = stats(o, FE, SE); s = summ(a); s["fe_rows_gold_not_in_ks"] = nbad
        s["fold0_hit1"] = float(np.mean([float(o0[t][0][int(np.argmax(o0[t][2]))] == int(Tdev[t]["fe"])) for t in ood_dev if int(Tdev[t]["fe"]) in o0[t][0]])); s["fold0_n"] = sum(int(Tdev[t]["fe"]) in o0[t][0] for t in ood_dev)
        print(f"FINAL[{tag}] cap {cap} ({time.time()-t0:.0f}s) {json.dumps(s)}", flush=True); res.setdefault("final", {})[f"{tag}_{cap}"] = s

def valid_ids(outs, rows):   # first-error rows whose gold step is visible after truncation (label none always visible)
    return {r["_meta"]["id"] for r in rows if lab(r) == "none" or str(lab(r)) in {str(k) for k in outs[r["_meta"]["trace_id"]][0]}}

if ARGS.final_only or ARGS.sanity: pass
ACC, WARM = 8, 20; total = len(stream) // ACC
lrm = lambda st: min(1., st / WARM) if (ARGS.sched == "const" or st <= WARM) else .5 * (1 + math.cos(math.pi * (st - WARM) / max(total - WARM, 1)))

if ARGS.sanity:
    print("train trace keys:", sorted(Ttr[stream[0]].keys()), flush=True); t0 = time.time(); final_eval("step0"); print(f"sanity full evals {time.time()-t0:.0f}s", flush=True)
    o = live_outs(sub_tr, ARGS.cap); okf = valid_ids(o, sub_FE); sub_FE = [r for r in sub_FE if r["_meta"]["id"] in okf]; print("SUBSET step0 (cap %d, %d valid FE rows)" % (ARGS.cap, len(sub_FE)), json.dumps(summ(stats(o, sub_FE, sub_SE))), flush=True)
    for t in stream[:3]:
        ks, V, nt = pooled(states[t], ARGS.cap); L = loss_of(t, ks, V); L.backward(); print("train trace", t, "ntok", nt, "loss", float(L), "finite", bool(torch.isfinite(L)), flush=True)
    print("peak alloc GB", torch.cuda.max_memory_allocated() / 2**30, "reserved", torch.cuda.max_memory_reserved() / 2**30, flush=True); sys.exit(0)

def save_ck(name):
    d = f"{ckdir}/{name}"; os.makedirs(d, exist_ok=True)
    torch.save({k: v.detach().cpu() for k, v in plm.state_dict().items() if "lora_" in k}, f"{d}/lora.pt"); torch.save(heads.state_dict(), f"{d}/heads.pt")
    torch.save({"opt": opt.state_dict(), "n": n, "losses": losses, "lsrc": lsrc, "res": res, "a0": a0, "sub_ids": [r["_meta"]["id"] for r in sub_FE], "curve": curve}, f"{d}/state.pt"); open(f"{ckdir}/latest", "w").write(name)

lp = [p for p in plm.parameters() if p.requires_grad]
opt = torch.optim.AdamW([{"params": lp, "lr": ARGS.lr_lora}, {"params": heads.parameters(), "lr": ARGS.lr_head}], weight_decay=0.0); base = [ARGS.lr_lora, ARGS.lr_head]
n = 0; losses, lsrc, curve, a0 = [], [], [], None; evals = [int(x) for x in ARGS.eval_at.split(",") if x]
if (ARGS.resume or ARGS.final_only) and os.path.exists(f"{ckdir}/latest"):
    d = f"{ckdir}/{open(f'{ckdir}/latest').read().strip()}"; miss = plm.load_state_dict(torch.load(f"{d}/lora.pt"), strict=False); assert not [k for k in miss.missing_keys if "lora_" in k] and not miss.unexpected_keys, miss
    heads.load_state_dict(torch.load(f"{d}/heads.pt")); S_ = torch.load(f"{d}/state.pt", weights_only=False); opt.load_state_dict(S_["opt"]); n, losses, lsrc, res, a0, curve = S_["n"], S_["losses"], S_["lsrc"], S_["res"], S_["a0"], S_["curve"]
    ids = set(S_["sub_ids"]); sub_FE = [r for r in sub_FE if r["_meta"]["id"] in ids]; print(f"RESUMED from {d} at n={n}", flush=True)
else:
    o = live_outs(sub_tr, ARGS.cap); okf = valid_ids(o, sub_FE); sub_FE = [r for r in sub_FE if r["_meta"]["id"] in okf]; a0 = stats(o, sub_FE, sub_SE)
    curve.append(dict(n=0, summ=summ(a0), dnll=0.0, dnll_ci=[0.0, 0.0])); print(f"EVAL 0 subset ({len(sub_FE)} valid FE rows, {len(sub_SE)} SE rows)", json.dumps(curve[0]), flush=True); save_ck("step0")
hz = n < ARGS.freeze_heads
for p_ in heads.parameters(): p_.requires_grad_(not hz)
res["train_traces_done"] = n; tt0 = time.time(); ev_time = 0.; prev_ev = n; n_start = n
if not ARGS.final_only:
    for t in stream[n:]:
        if hz and n >= ARGS.freeze_heads:
            hz = False
            for p_ in heads.parameters(): p_.requires_grad_(True)
            print("heads unfrozen at", n, flush=True)
        ks, V, nt = pooled(states[t], ARGS.cap)
        L = loss_of(t, ks, V); (L / ACC).backward(); losses.append(float(L)); lsrc.append("WW" if t in Tdev else Ttr[t].get("source", "ID")); n += 1
        assert math.isfinite(losses[-1]), f"non-finite loss at n={n}"
        if n % ACC == 0:
            st = n // ACC
            for g_, b_ in zip(opt.param_groups, base): g_["lr"] = b_ * lrm(st)
            torch.nn.utils.clip_grad_norm_(lp + list(heads.parameters()), 1.0); opt.step(); opt.zero_grad(set_to_none=True)
        if n % 25 == 0: print(f"n={n} loss(last25)={np.mean(losses[-25:]):.3f} lr_mult={lrm(max(n // ACC, 1)):.3f} {(time.time()-tt0-ev_time)/max(n-n_start, 1):.2f}s/trace peak={torch.cuda.max_memory_allocated()/2**30:.2f}GB", flush=True)
        if n % 100 == 0 and n not in evals: save_ck("auto")
        if n in evals:
            e0 = time.time(); o = live_outs(sub_tr, ARGS.cap); a = stats(o, sub_FE, sub_SE); dm, dci = boot_delta(a, a0)
            seg = slice(prev_ev, n); lbs = {s: float(np.mean([l for l, s2 in zip(losses[seg], lsrc[seg]) if s2 == s])) for s in set(lsrc[seg])}; prev_ev = n
            rec = dict(n=n, summ=summ(a), dnll=dm, dnll_ci=dci, loss_first100=float(np.mean(losses[:100])), loss_last100=float(np.mean(losses[-100:])), loss_by_src=lbs, peak_gb=torch.cuda.max_memory_allocated() / 2**30); curve.append(rec)
            print(f"EVAL {n}", json.dumps(rec), flush=True); ev_time += time.time() - e0; save_ck(f"step{n}")
            why = None
            if dm > 0 and dci[0] > 0: why = f"subset NLL worse than step 0, dNLL {dm:+.3f} CI [{dci[0]:+.3f},{dci[1]:+.3f}] excludes 0"
            if n >= 600 and rec["loss_last100"] >= rec["loss_first100"]: why = (why + "; " if why else "") + f"train loss not fallen: first100 {rec['loss_first100']:.3f}, last100 {rec['loss_last100']:.3f}"
            if why and ARGS.no_kill: res.setdefault("monitor_flags", []).append({"at": n, "reason": why}); print("MONITOR (no kill):", why, flush=True)
            elif why: res["killed"] = {"at": n, "reason": why}; print("KILL RULE FIRED:", why, flush=True); break
    res["train_traces_done"] = n; res["train_seconds"] = time.time() - tt0 - ev_time; res["s_per_trace"] = res["train_seconds"] / max(n, 1); save_ck("last")
res["curve"] = curve; res["peak_alloc_gb"] = torch.cuda.max_memory_allocated() / 2**30; res["peak_reserved_gb"] = torch.cuda.max_memory_reserved() / 2**30; res["stream_len"] = len(stream)
final_eval("last"); json.dump(res, open(f"{ROOT}/results/{ARGS.json}", "w"), indent=1, default=str); print("DONE", flush=True)
