"""Day-1 baseline harness for the throughput engine: today's single-trace pipeline (tag_trace.load_model('ft'), fla conv patch, cap 8192).
python bench/harness.py            -> bench/bench_set.json, bench/reference_outputs.pt (first run), results/bench_baseline.{json,md}
python bench/harness.py --parity   -> second run of the same pipeline vs the reference (self-test)
No test split: val rows + Who&When dev ids (ood_split.json == 'dev')."""
import os, sys, json, time, random, argparse, collections
import numpy as np, torch
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, f"{ROOT}/scripts"); sys.path.insert(0, f"{ROOT}/bench")
import tag_trace as TT, tagger as TG, cache_feats as CF

N_WW, N_WWP, CAP = 60, 60, 8192
BENCH, REF = f"{ROOT}/bench/bench_set.json", f"{ROOT}/bench/reference_outputs.pt"
TOL_P, TOL_ARGMAX = 1e-3, 0.99


def load_pool():
    """-> {trace_id: (state, source)} for val (all) + Who&When dev."""
    pool = {t: (v["state"], v["source"]) for t, v in CF.load_rows("val").items()}
    dev = json.load(open(f"{ROOT}/local/rows/ood_split.json")); ww = {}
    for l in open(f"{ROOT}/local/rows/test.jsonl", encoding="utf8"):   # file holds the OOD dev traces too; only ids marked dev are kept
        r = json.loads(l); m = r["_meta"]
        if m["source"].startswith("who") and dev.get(m["trace_id"]) == "dev": ww.setdefault(m["trace_id"], (r["state"], m["source"]))
    return pool, ww


def build_set(tok):
    pool, ww = load_pool(); rng = random.Random(0); ids = sorted(pool)
    for src, n in (("who_and_when", N_WW), ("who_and_when_pro", N_WWP)):
        c = sorted(t for t, (_, s) in ww.items() if s == src); ids += sorted(rng.sample(c, min(n, len(c)))); pool.update({t: ww[t] for t in ids if t in ww})
    items = []
    for t in ids:
        st, src = pool[t]; ntok = len(tok(st, add_special_tokens=False)["input_ids"]); items.append({"id": t, "source": src, "n_tokens_raw": ntok, "n_tokens": min(ntok, CAP)})
    edges = [0, 256, 512, 1024, 2048, 4096, 8192, 10**9]
    hist = {f"{a}-{b if b < 10**9 else 'inf'}": sum(a < i["n_tokens_raw"] <= b for i in items) for a, b in zip(edges, edges[1:])}
    nt = np.array([i["n_tokens"] for i in items])
    j = {"n": len(items), "cap": CAP, "seed": 0, "sources": dict(collections.Counter(i["source"] for i in items)), "hist_raw_tokens": hist,
         "tokens_after_cap": {"total": int(nt.sum()), "mean": float(nt.mean()), "p50": float(np.percentile(nt, 50)), "p95": float(np.percentile(nt, 95)), "max": int(nt.max()), "n_capped": int((nt == CAP).sum())}, "traces": items}
    json.dump(j, open(BENCH, "w"), indent=1); return j, {t: pool[t] for t in ids}


def one(art, feat, state, source):
    """One trace through today's path: backbone feat -> TG.apply (= tag_state + result's inputs)."""
    ks, H = feat(state); return TG.apply(art, state, ks, H, source=source)


def pack(o):
    r = TT.result(o, len(o["ks"]))
    return {"ks": list(o["ks"]), "gate": o["gate"], "dist": np.asarray(o["dist"], np.float64), "step_probs": np.asarray(o["step_probs"], np.float64),
            "flag": o.get("flag", 0.0), "flag_has_error": o.get("flag_has_error", 0.0), "first_error_step": r["first_error_step"]}


def check_parity(new, ref=None):
    """new/ref: {trace_id: pack(o)}. Default tolerances from the spec: max abs diff 1e-3 on probabilities; identical first-error argmax on >= 99% of traces."""
    ref = ref if ref is not None else torch.load(REF, weights_only=False); md, same, n = 0.0, 0, len(ref)
    for t, r in ref.items():
        a = new[t]
        if a["ks"] != r["ks"]: continue
        md = max(md, abs(a["gate"] - r["gate"]), abs(a["flag"] - r["flag"]), abs(a["flag_has_error"] - r["flag_has_error"]), float(np.abs(a["dist"] - r["dist"]).max()), float(np.abs(a["step_probs"] - r["step_probs"]).max()))
        same += a["first_error_step"] == r["first_error_step"]
    out = {"max_abs_diff": md, "argmax_match": same / n, "passed": bool(md <= TOL_P and same / n >= TOL_ARGMAX), "tol_prob": TOL_P, "tol_argmax": TOL_ARGMAX}; return out


def sync(): torch.cuda.synchronize()


def run_pass(art, feat, items, states):
    lat, outs = [], {}
    sync(); t0 = time.perf_counter()
    for it in items:
        s = time.perf_counter(); o = one(art, feat, *states[it["id"]]); sync(); lat.append(time.perf_counter() - s); outs[it["id"]] = pack(o)
    sync(); return time.perf_counter() - t0, lat, outs


def split_pass(art, feat, items, states):
    """Separate instrumented pass (syncs around the forward): tokenise / forward / pooling+heads."""
    cells = dict(zip(feat.__code__.co_freevars, feat.__closure__)); plm = cells["plm"].cell_contents; tok0 = cells["tok"].cell_contents; acc = collections.defaultdict(float)
    class TokW:
        def __call__(s, *a, **k): t = time.perf_counter(); r = tok0(*a, **k); acc["tok"] += time.perf_counter() - t; return r
    cells["tok"].cell_contents = TokW(); st = {}
    h1 = plm.register_forward_pre_hook(lambda m, i, kw=None: (sync(), st.__setitem__("t", time.perf_counter())) and None, with_kwargs=False)
    h2 = plm.register_forward_hook(lambda m, i, o: (sync(), acc.__setitem__("fwd", acc["fwd"] + time.perf_counter() - st["t"])) and None)
    tot = 0.0
    try:
        for it in items:
            state, src = states[it["id"]]; sync(); s = time.perf_counter(); ks, H = feat(state); t1 = time.perf_counter(); TG.apply(art, state, ks, H, source=src); t2 = time.perf_counter()
            acc["apply"] += t2 - t1; tot += t2 - s
    finally: h1.remove(); h2.remove(); cells["tok"].cell_contents = tok0
    acc["pool_featurize_rest"] = tot - acc["tok"] - acc["fwd"] - acc["apply"]; acc["total"] = tot; return dict(acc)


def count_flops_params(feat):
    plm = dict(zip(feat.__code__.co_freevars, (c.cell_contents for c in feat.__closure__)))["plm"]; base = plm.base_model.model
    tot = lambda it: sum(p.numel() for n, p in it)
    layers = tot(base.layers.named_parameters()); lora = sum(p.numel() for n, p in base.layers.named_parameters() if "lora_" in n); emb = tot(base.embed_tokens.named_parameters())
    return {"layers_params_total": layers, "lora_params": lora, "layers_params_base": layers - lora, "embed_params": emb}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--parity", action="store_true"); ap.add_argument("--repeats", type=int, default=3); a = ap.parse_args()
    art, feat = TT.load_model("ft"); tok = dict(zip(feat.__code__.co_freevars, (c.cell_contents for c in feat.__closure__)))["tok"]
    if os.path.exists(BENCH): j = json.load(open(BENCH)); pool, ww = load_pool(); pool.update(ww); states = {i["id"]: pool[i["id"]] for i in j["traces"]}
    else: j, states = build_set(tok)
    items = j["traces"]; gpu = torch.cuda.get_device_name(0); print("GPU", gpu, "n", len(items), flush=True)
    order = sorted(items, key=lambda i: i["n_tokens"]); warm = [order[k] for k in np.linspace(0, len(order) - 1, 12).astype(int)]
    for it in warm: one(art, feat, *states[it["id"]])   # warm-up: triton autotune/compile for varied lengths, cuBLAS init
    sync()
    if a.parity:
        _, _, outs = run_pass(art, feat, items, states); r = check_parity(outs); print(json.dumps(r)); json.dump(r, open(f"{ROOT}/results/parity_selftest.json", "w"), indent=1); return
    torch.cuda.reset_peak_memory_stats(); runs, lats = [], []
    for k in range(a.repeats):
        dt, lat, outs = run_pass(art, feat, items, states); runs.append(dt); lats += lat; print(f"repeat {k}: {dt:.1f}s", flush=True)
        if k == 0 and not os.path.exists(REF): torch.save(outs, REF)
    peak = torch.cuda.max_memory_allocated() / 2**30; sp = split_pass(art, feat, items, states)
    ntok = sum(i["n_tokens"] for i in items); rt = np.array(runs); pc = count_flops_params(feat)
    flops_tok = 2 * pc["layers_params_total"]; PEAK = float(os.environ.get("PEAK_TFLOPS", "0")) * 1e12
    ach = [flops_tok * ntok / dt for dt in runs]
    res = {"gpu": gpu, "n_traces": len(items), "n_tokens_total": ntok, "repeats": runs, "traces_per_s": {"mean": float(np.mean(len(items) / rt)), "std": float(np.std(len(items) / rt))},
           "tokens_per_s": {"mean": float(np.mean(ntok / rt)), "std": float(np.std(ntok / rt))}, "latency_s": {"p50": float(np.percentile(lats, 50)), "p95": float(np.percentile(lats, 95)), "mean": float(np.mean(lats))},
           "peak_mem_GiB": peak, "split_s": sp, "split_frac": {k: v / sp["total"] for k, v in sp.items() if k != "total"}, "params": pc, "flops_per_token": flops_tok,
           "achieved_tflops": {"mean": float(np.mean(ach)) / 1e12, "std": float(np.std(ach)) / 1e12}, "peak_tflops_assumed": PEAK / 1e12, "pct_of_peak": float(np.mean(ach)) / PEAK * 100 if PEAK else None}
    json.dump(res, open(f"{ROOT}/results/bench_baseline.json", "w"), indent=1); print(json.dumps(res, indent=1))


if __name__ == "__main__": main()
