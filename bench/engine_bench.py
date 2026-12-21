"""Day-2 step benchmark. python bench/engine_bench.py NAME [--merge] [--compile] [--fused] [--ref-ops] [--graphs] [--batch TOKENS] [--repeats 3]
Same set / timing / parity as the Day-1 harness; appends one row to results/bench_engine.{json,md}."""
import os, sys, json, time, argparse, tempfile, collections
import numpy as np, torch, torch._dynamo, torch._dynamo.utils as U
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, f"{ROOT}/scripts"); sys.path.insert(0, f"{ROOT}/bench")
import harness as H
sys.path[:] = [p for p in sys.path if p != f"{ROOT}/bench"]   # bench/profile.py must not shadow stdlib profile
import engine as E, tagger as TG
from torch.profiler import profile, ProfilerActivity
OUT = f"{ROOT}/results/bench_engine"; M = f"{ROOT}/results/engine_outs_1_merge_lora.pt"


def kernels(fn, n):
    sync = torch.cuda.synchronize
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as p: fn(); sync()
    f = tempfile.mktemp(suffix=".json"); p.export_chrome_trace(f); ev = json.load(open(f))["traceEvents"]; os.remove(f)
    return sum(e.get("cat") == "kernel" for e in ev) / n


def flips(new):
    """argmax flips vs the reference: how close were the top-2 options in the reference (gap in probability)"""
    ref = torch.load(H.REF, weights_only=False); gaps = []
    for t, r in ref.items():
        a = new[t]; 
        if a["first_error_step"] != r["first_error_step"]:
            d = np.append(r["dist"], 1 - r["gate"]); s = np.sort(d)[::-1]; gaps.append(float(s[0] - s[1]))
    return {"n": len(gaps), "ref_top2_gap": [round(g, 4) for g in gaps]}


def write(row):
    rows = json.load(open(OUT + ".json")) if os.path.exists(OUT + ".json") else []
    rows = [r for r in rows if r["name"] != row["name"]] + [row]; json.dump(rows, open(OUT + ".json", "w"), indent=1)
    L = ["# Day-2 engine steps (benchmark: 300 traces, 584,846 tokens; RTX 3050 6 GB laptop)", "", "| step | traces/s | tokens/s | p50 / p95 ms | peak GiB | kernels/trace | repeats | max abs diff | argmax match | parity | note |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        p = r["parity"]; L.append(f"| {r['name']} | {r['traces_per_s']:.2f} | {r['tokens_per_s']:.0f} | {r['p50_ms']:.0f} / {r['p95_ms']:.0f} | {r['peak_GiB']:.2f} | {r['kernels_per_trace']:.0f} | {r['repeats']} | {p['max_abs_diff']:.2e} | {p["argmax_match"]:.3f} | {r["parity_class"]} | {(('vs merged: %.1e / %.3f; ' % (r['parity_vs_merged']['max_abs_diff'], r['parity_vs_merged']['argmax_match'])) if r.get('parity_vs_merged') else '') + r.get('note', '')} |")
    open(OUT + ".md", "w").write("\n".join(L) + "\n")


def parser():
    ap = argparse.ArgumentParser(); ap.add_argument("name"); ap.add_argument("--merge", action="store_true"); ap.add_argument("--compile", action="store_true"); ap.add_argument("--fused", action="store_true")
    ap.add_argument("--ref-ops", action="store_true"); ap.add_argument("--graphs", action="store_true"); ap.add_argument("--batch", type=int, default=0); ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--cdisable", action="store_true"); ap.add_argument("--tf32", action="store_true"); ap.add_argument("--note", default=""); return ap


def build(a):
    """-> art, tok, lm, fast, hidden, note per the flags"""
    torch.backends.cuda.matmul.allow_tf32 = a.tf32; art, tok, lm = E.load(a.merge); note = a.note; custom = a.fused or a.ref_ops or a.graphs or a.batch
    fast = E.Fast(lm, fused=not a.ref_ops) if custom else None
    if a.compile:
        if a.cdisable: E.Q.torch_chunk_gated_delta_rule = torch.compiler.disable(E.Q.torch_chunk_gated_delta_rule); E.Q.causal_conv1d_fn = torch.compiler.disable(E.Q.causal_conv1d_fn); E.causal_conv1d = torch.compiler.disable(E.causal_conv1d)
        if fast: fast.compile()
        else:
            for L in lm.layers: L.compile(dynamic=True)
    if a.graphs:
        tc = time.time(); g = E.Graphed(fast, list(range(256, 8192 + 1, 256))); hidden = g.hidden; note += f" capture {time.time() - tc:.0f}s;"
    elif fast: hidden = fast.hidden
    else: hidden = lambda ids: lm(input_ids=ids, use_cache=False).last_hidden_state[0]
    return art, tok, lm, fast, hidden, note


def load_set():
    j = json.load(open(H.BENCH)); pool, ww = H.load_pool(); pool.update(ww); items = j["traces"]; return items, {i["id"]: pool[i["id"]] for i in items}


def main():
    a = parser().parse_args(); t0 = time.time(); art, tok, lm, fast, hidden, note = build(a); sc = E.Scorer(tok, hidden, H.CAP, a.batch, fast)
    items, states = load_set()
    order = sorted(items, key=lambda i: i["n_tokens"]); warm = [order[k] for k in np.linspace(0, len(order) - 1, 12).astype(int)]
    tw = time.time()
    if a.batch:
        def run_sub(sub): return sc.feat_batch([states[i["id"]][0] for i in sub])
        def run():
            sync = torch.cuda.synchronize; sync(); t = time.perf_counter(); fe, bid = run_sub(items); outs = {}
            for it, (ks, X) in zip(items, fe): outs[it["id"]] = H.pack(TG.apply(art, states[it["id"]][0], ks, X, source=states[it["id"]][1]))
            sync(); dt = time.perf_counter() - t; return dt, [dt] * len(items), outs   # offline batch scoring: no per-trace latency
        run_sub(items)   # full-set warm-up: every batch shape compiled once
    else:
        run = lambda: H.run_pass(art, sc.feat, items, states)
        for it in warm: H.one(art, sc.feat, *states[it["id"]])
    torch.cuda.synchronize(); note += f" warmup+compile {time.time() - tw:.0f}s;"
    if a.compile: note += f" dynamo {dict(U.counters['stats'])}, recompiles {dict(U.counters['recompiles']) if 'recompiles' in U.counters else {}};"
    torch.cuda.reset_peak_memory_stats(); runs, lats = [], []; reps = a.repeats; k = 0
    while k < reps:
        dt, lat, outs = run(); runs.append(dt); lats += lat; print(f"repeat {k}: {dt:.1f}s", flush=True); k += 1
        if k == 1 and dt > 60: reps = min(reps, 2)
    peak = torch.cuda.max_memory_allocated() / 2**30; par = H.check_parity(outs)
    torch.save(outs, f"{ROOT}/results/engine_outs_{a.name}.pt"); fl = flips(outs)
    pc = "exact-ish (passes 1e-3)" if par["passed"] else ("near-parity" if par["argmax_match"] >= 0.99 and par["max_abs_diff"] <= 1e-2 else "FAILS")
    ntok = sum(i["n_tokens"] for i in items); rt = np.array(runs)
    if a.batch: kn = kernels(lambda: run_sub(order[100:140]), 40)
    else:
        sub = [order[k] for k in (40, 120, 150, 200, 250)]; kn = kernels(lambda: [H.one(art, sc.feat, *states[i["id"]]) for i in sub], len(sub))
    row = {"name": a.name, "flags": {k: v for k, v in vars(a).items() if k not in ("name", "note")}, "traces_per_s": float(np.mean(len(items) / rt)), "tokens_per_s": float(np.mean(ntok / rt)),
           "p50_ms": float("nan") if a.batch else float(np.percentile(lats, 50) * 1e3), "p95_ms": float("nan") if a.batch else float(np.percentile(lats, 95) * 1e3), "peak_GiB": peak, "kernels_per_trace": kn, "repeats": len(runs), "repeat_s": runs,
           "parity": par, "parity_class": pc, "flips": fl, "parity_vs_merged": (H.check_parity(outs, torch.load(M, weights_only=False)) if os.path.exists(M) and a.name != "1_merge_lora" else None), "note": note.strip(), "total_s": time.time() - t0}
    print(json.dumps(row, indent=1)); write(row)


if __name__ == "__main__": main()
