"""Phase 3 pilot: LoRA fine-tune of Kev-0.8B truncated to its first 12 layers + step/gate heads initialised from hidden-only LRs on cached layer-12 features.
Evaluates at 0/150/300/450/600 training traces. Test halves never read (probe_p2 setup only exposes dev). Not a full run.
python train_p3.py [--max-seconds 1500] [--cap 6144]"""
import os, sys, re, json, time, random, argparse, collections
import numpy as np, torch, torch.nn as nn
D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, D)
ap = argparse.ArgumentParser(); ap.add_argument("--max-seconds", type=float, default=1500); ap.add_argument("--cap", type=int, default=6144)
ap.add_argument("--lr-lora", type=float, default=1e-4); ap.add_argument("--lr-head", type=float, default=1e-3); ap.add_argument("--freeze-heads", type=int, default=0); ap.add_argument("--val-all", action="store_true"); ap.add_argument("--seed", type=int, default=-1); ap.add_argument("--json", default="phase3_pilot.json")
ap.add_argument("--evals", default="0,150,300,450,600"); ap.add_argument("--out", default=os.path.expanduser("~/afm/runs/p3pilot"))
ap.add_argument("--epochs", type=int, default=1); ap.add_argument("--no-kill", action="store_true", help="evals at --eval-at are a monitor only, never stop the run"); ap.add_argument("--fla-conv", action="store_true", help="fla Triton causal_conv1d instead of the PyTorch fallback (fla_conv.py)")
ap.add_argument("--sched", choices=["const", "cosine"], default="const"); ap.add_argument("--dev-mult", type=int, default=7); ap.add_argument("--ww-no-gate", action="store_true")
ap.add_argument("--eval-at", default="", help="e.g. 300,600: quick harm evals on a fixed 60-per-source val subset + kill rule; full val+fold0 eval at the end (run mode)")
ap.add_argument("--ckpt-dir", default=""); ap.add_argument("--resume", action="store_true"); ap.add_argument("--sanity", action="store_true", help="step-0 full eval at both caps + 3 train traces, then exit"); ap.add_argument("--final-only", action="store_true", help="load latest ckpt, skip training, full eval")
ARGS = ap.parse_args(); RUN = bool(ARGS.eval_at) or ARGS.sanity or ARGS.final_only
sys.argv = sys.argv[:1]
if ARGS.seed >= 0: random.seed(ARGS.seed); np.random.seed(ARGS.seed); torch.manual_seed(ARGS.seed); torch.cuda.manual_seed_all(ARGS.seed)
exec(compile(open(f"{D}/probe_p2.py", encoding="utf8").read().split("res = {}")[0], "probe_p2_setup", "exec"))  # Tdev, fold, okt, states, tids, src_of, PF, ROOT, Ttr, layers, REPS
import probe as P
from cache_feats import step_spans
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
dev = "cuda"; WH = PF.WH; li = layers.index(PF.LAYER); sig = lambda z: 1 / (1 + np.exp(-z)); rng = random.Random(0)
Tva = PF.ld("val")["traces"]
for r in PF.rows_of("val") + PF.rows_of("train"): states.setdefault(r["_meta"]["trace_id"], r["state"])
fe_of = lambda t: P.gold_fe(t)
# ---------- data
trn_dev = [t for t in tids if t in okt and fold[t] != 0]; ood_dev = [t for t in tids if t in okt and fold[t] == 0]
mon_val = sorted(Tva) if ARGS.val_all else sorted(rng.sample(sorted(Tva), 60))
stream = []
for ep in range(ARGS.epochs):   # one fresh shuffle per pass; epoch 0 keeps the old order (Random(1))
    _e = list(Ttr) + [t for t in trn_dev for _ in range(ARGS.dev_mult)]; random.Random(1 + ep).shuffle(_e); stream += _e
SRC = lambda t: Tdev[t] if t in Tdev else (Ttr[t] if t in Ttr else Tva[t])
print(f"train traces {len(Ttr)}, dev train {len(trn_dev)}, stream {len(stream)}, ood fold0 {len(ood_dev)}, monitor val {len(mon_val)}", flush=True)

# ---------- head init from hidden-only LR on cached layer-12 features (scaler folded into weights)
def fold_lr(X, y, C, scale, w=None):
    sc = StandardScaler().fit(X); m = LogisticRegression(C=C, max_iter=300).fit(sc.transform(X) * scale, y, sample_weight=w)
    W = m.coef_[0] * scale / sc.scale_; return W.astype(np.float32), float(m.intercept_[0] - (W * sc.mean_).sum())
Tall = {**Ttr, **{t: Tdev[t] for t in trn_dev}}; wt = lambda t: REPS if t in Tdev else 1
A, B = P.step_table(Tall, li)
XA, yA, tA, _ = P.arr(A); XB, yB, tB, _ = P.arr(B)
wA, bA = fold_lr(XA, yA, 1, WH); wB, bB = fold_lr(XB, yB, 1, WH, np.array([wt(t) for t in tB], float))
gt = [t for t in Tall if Tall[t]["fe"] is not None]; Mg = np.stack([Tall[t]["X"][li].astype(np.float32).mean(0) for t in gt]); yg = np.array([fe_of(Tall[t]) is not None for t in gt])
wG, bG = fold_lr(Mg, yg, .01, 1.0, np.array([wt(t) for t in gt], float))
d = XA.shape[1]; pos_w = float((1 - yA.mean()) / yA.mean()); print("head init done; d", d, "pos_weight", round(pos_w, 2), flush=True)
class Heads(nn.Module):
    def __init__(s):
        super().__init__(); s.step = nn.Linear(d, 2); s.gate = nn.Linear(d, 1)
        with torch.no_grad():
            s.step.weight.copy_(torch.tensor(np.stack([wA, wB]))); s.step.bias.copy_(torch.tensor([bA, bB])); s.gate.weight.copy_(torch.tensor(wG)[None]); s.gate.bias.fill_(bG)
    def forward(s, V): return s.step(V), s.gate(V.mean(0))[0]      # [n,2] (col0 is-error, col1 first-error hazard logit), gate logit
heads = Heads().to(dev)

# ---------- backbone: Kev-0.8B (adapter merged by Checkpoint.load), first 12 layers, final norm removed -> output == hidden_states[12]
if ARGS.fla_conv: import fla_conv; fla_conv.patch(); print("conv: fla Triton causal_conv1d", flush=True)
from kev.checkpoint import Checkpoint, LoadOptions
from peft import LoraConfig, get_peft_model
tok, model = Checkpoint("jaredpalmer/kev-0.8b").load(dev, LoadOptions(dtype=torch.bfloat16)); lm = model.lm
lm.layers = nn.ModuleList(list(lm.layers)[:12]); lm.config.num_hidden_layers = 12; lm.config.layer_types = lm.config.layer_types[:12]; lm.norm = nn.Identity()
for p in lm.parameters(): p.requires_grad_(False)
if ARGS.seed >= 0: torch.manual_seed(ARGS.seed)
plm = get_peft_model(lm, LoraConfig(r=16, lora_alpha=32, lora_dropout=.05, target_modules=["in_proj_qkv", "in_proj_z", "out_proj", "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
plm.print_trainable_parameters(); lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False}); lm.config.use_cache = False

def pooled(state, cap):
    spans = step_spans(state); enc = tok(state, return_offsets_mapping=True, add_special_tokens=False); ids, off = enc["input_ids"], np.array(enc["offset_mapping"])
    if len(ids) > cap: c = len(ids) - cap; ids, off = ids[c:], off[c:]; spans = [s for s in spans if s[1] >= off[0][0]]
    h = plm(input_ids=torch.tensor([ids], device=dev), use_cache=False).last_hidden_state[0].float(); ks, V = [], []
    for k, s0, s1 in spans:
        i, j = np.searchsorted(off[:, 0], s0, "left"), np.searchsorted(off[:, 0], s1, "left")
        if j > i: ks.append(k); V.append(h[i:j].mean(0))
    return ks, torch.stack(V), len(ids)

def hazard(f):   # P(first=k) over visible steps, normalised, same as probe.first_dist
    p = torch.sigmoid(f); surv = torch.cat([p.new_ones(1), torch.cumprod(1 - p, 0)[:-1]]); q = p * surv; return q / q.sum().clamp_min(1e-9)

def loss_of(t, ks, V):
    S, g = heads(V); tr = SRC(t); L = 0.; fe = fe_of(tr)
    se = [(i, tr["se"][k]) for i, k in enumerate(ks) if k in tr["se"]]
    if se:
        ix = torch.tensor([i for i, _ in se], device=dev); y = torch.tensor([float(v) for _, v in se], device=dev)
        L = L + nn.functional.binary_cross_entropy_with_logits(S[ix, 0], y, pos_weight=torch.tensor(pos_w, device=dev))
    if not (ARGS.ww_no_gate and t in Tdev): L = L + nn.functional.binary_cross_entropy_with_logits(g, torch.tensor(float(fe is not None), device=dev))
    if fe is not None and fe in ks: L = L - torch.log(hazard(S[:, 1])[ks.index(fe)].clamp_min(1e-9))
    return L

@torch.no_grad()
def scores(T, tid, live, cap):
    if live: ks, V, _ = pooled(states[tid], cap)
    else: ks = T[tid]["ks"]; V = torch.tensor(T[tid]["X"][li].astype(np.float32), device=dev)
    S, g = heads(V); return ks, S[:, 0].cpu().numpy(), hazard(S[:, 1]).cpu().numpy(), float(torch.sigmoid(g))

def evaluate(live, cap):
    plm.eval(); e_all, y_all, hits = [], [], []; hl = []
    for t in mon_val:
        tr = Tva[t]; ks, e, dist, g = scores(Tva, t, live, cap)
        for k, v in zip(ks, e):
            if k in tr["se"]: e_all.append(v); y_all.append(int(tr["se"][k]))
        fe = fe_of(tr)
        if tr["fe"] is None or (fe is not None and fe not in ks): continue
        p = {"none": 1 - g, **{str(k): g * float(x) for k, x in zip(ks, dist)}}; hits.append(float(max(p, key=p.get) == ("none" if fe is None else str(fe)))); hl.append((t, hits[-1]))
    oh, oc = [], []
    cs = {s: collections.Counter(int(Tdev[t]["fe"]) for t in trn_dev if src_of[t] == s).most_common(1)[0][0] for s in ("who_and_when", "who_and_when_pro")}
    for t in ood_dev:
        ks, e, dist, g = scores(Tdev, t, live, cap); fe = int(Tdev[t]["fe"])
        if fe not in ks: continue
        oh.append(float(ks[int(np.argmax(dist))] == fe)); oc.append(float(cs[src_of[t]] == fe))
    plm.train(); return {"val_auroc": float(roc_auc_score(y_all, e_all)), "val_hit1": float(np.mean(hits)), "n_val_hit": len(hits), "val_hits": hl, "ood_hit1": float(np.mean(oh)), "ood_const": float(np.mean(oc)), "n_ood": len(oh)}

# ---------- frozen reference + step-0 sanity check
res = {"config": vars(ARGS), "evals": {}}
res["frozen_cached_ref"] = evaluate(False, ARGS.cap); print("FROZEN (cached feats, same heads)", res["frozen_cached_ref"], flush=True)
plm.eval(); cand = [t for t in sorted(Tva) if Tva[t].get("cut_tokens", 1) == 0 and Tva[t]["ntok"] <= ARGS.cap and 8 <= len(Tva[t]["ks"])][:3]; mx, mean_abs = 0., 0.
with torch.no_grad():
    for t in cand:
        ks, V, _ = pooled(states[t], 10**9); ref = torch.tensor(Tva[t]["X"][li].astype(np.float32), device=dev)
        assert ks == Tva[t]["ks"], (ks, Tva[t]["ks"]); dd = (V - ref).abs(); mx = max(mx, float(dd.max())); mean_abs = float(ref.abs().mean())
res["sanity"] = {"traces": cand, "max_abs_diff": mx, "mean_abs_feature": mean_abs}; print("SANITY", res["sanity"], flush=True)
plm.train(); torch.cuda.reset_peak_memory_stats(); t0 = time.time()
if RUN: exec(compile(open(f"{D}/ft_run_tail.py", encoding="utf8").read(), "ft_run_tail", "exec")); sys.exit(0)
res["evals"][0] = {**evaluate(True, ARGS.cap), "peak_gb": torch.cuda.max_memory_allocated() / 2**30}; print("EVAL 0", res["evals"][0], f"{time.time()-t0:.0f}s", flush=True)

# ---------- train
lp = [p for p in plm.parameters() if p.requires_grad]
opt = torch.optim.AdamW([{"params": lp, "lr": ARGS.lr_lora}, {"params": heads.parameters(), "lr": ARGS.lr_head}], weight_decay=0.0)
base = [ARGS.lr_lora, ARGS.lr_head]; hz = ARGS.freeze_heads > 0
for p_ in heads.parameters(): p_.requires_grad_(not hz)
ACC, WARM = 8, 20; evals = [int(x) for x in ARGS.evals.split(",") if int(x) > 0]; tt0 = time.time(); ev_time = 0.; losses = []; n = 0
for t in stream:
    try: ks, V, nt = pooled(states[t], ARGS.cap)
    except torch.OutOfMemoryError: print("OOM at", t, "-> rerun with --cap 4096", flush=True); res["oom"] = True; break
    if hz and n >= ARGS.freeze_heads:
        hz = False
        for p_ in heads.parameters(): p_.requires_grad_(True)
        print("heads unfrozen at", n, flush=True)
    L = loss_of(t, ks, V); (L / ACC).backward(); losses.append(float(L)); n += 1
    if n % ACC == 0:
        st = n // ACC
        for g_, b_ in zip(opt.param_groups, base): g_["lr"] = b_ * min(1., st / WARM)
        torch.nn.utils.clip_grad_norm_(lp + list(heads.parameters()), 1.0); opt.step(); opt.zero_grad(set_to_none=True)
    if n % 25 == 0: print(f"n={n} loss(last25)={np.mean(losses[-25:]):.3f} {(time.time()-tt0-ev_time)/n:.2f}s/trace peak={torch.cuda.max_memory_allocated()/2**30:.2f}GB", flush=True)
    over = time.time() - tt0 - ev_time > ARGS.max_seconds
    if n in evals or over or n >= max(evals):
        e0 = time.time(); r = evaluate(True, ARGS.cap); ev_time += time.time() - e0
        res["evals"][n] = {**r, "loss_last50": float(np.mean(losses[-50:])), "s_per_trace": (time.time() - tt0 - ev_time) / n, "peak_gb": torch.cuda.max_memory_allocated() / 2**30}
        print(f"EVAL {n}", res["evals"][n], flush=True)
        if over or n >= max(evals): break
res["train_traces_done"] = n; res["s_per_trace"] = (time.time() - tt0 - ev_time) / max(n, 1); res["stream_len"] = len(stream)
res["projected_full_epoch_h"] = res["s_per_trace"] * len(stream) / 3600; res["projected_in_domain_only_h"] = res["s_per_trace"] * len(Ttr) / 3600
os.makedirs(ARGS.out, exist_ok=True); plm.save_pretrained(ARGS.out); torch.save(heads.state_dict(), f"{ARGS.out}/heads.pt")
json.dump(res, open(f"{ROOT}/results/{ARGS.json}", "w"), indent=1, default=str); print("DONE", json.dumps({k: v for k, v in res.items() if k != "evals"}, default=str), flush=True)
