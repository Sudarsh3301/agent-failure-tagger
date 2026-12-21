"""Day-3 re-profile of the best engine config (merge + fused + compile + cdisable + CUDA graphs). Measure only.
Layer 1: graphs OFF, torch.profiler, same 30 traces/bucket rules as bench/profile.py (+ fused_triton, matmul split bf16/fp32).
Layer 2: graphs ON, wall vs CUDA-event replay time vs profiler kernel sum, padding waste, FLOP/s. -> results/profile_engine.json"""
import os, sys, json, time, re, collections, tempfile, argparse
import numpy as np, torch, torch._dynamo, cProfile
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, f"{ROOT}/scripts"); sys.path.insert(0, f"{ROOT}/bench")
import engine_bench as EB, harness as H, engine as E
from torch.profiler import profile, ProfilerActivity, record_function
sys.path[:] = [p for p in sys.path if p != f"{ROOT}/bench"]
RULES = [("fused_triton", r"^_(add_rms|gated_rms|swiglu|gate)(_|$)"), ("full_attention", r"flash|fmha|sdpa|attention|softmax"), ("conv", r"conv"),
         ("gdn_fla", r"chunk_|gated_delta|wy_fast|recompute_w_u|solve_tril|merge_\d+x\d+|scaled_dot_kkt|l2norm|fused_recurrent|cumsum|fwd_kernel|fla"),
         ("matmul_fp32_sgemm", r"(?<!bf16_)sgemm(?!.*bf16)"), ("matmul_bf16", r"gemm|cutlass|xmma|cublas|gemv|nvjet|s16816|ampere_|sm80_|wgmma|splitk|matmul"), ("norm_elementwise", r".*")]
BUCKETS = ["gdn_fla", "full_attention", "matmul_bf16", "matmul_fp32_sgemm", "conv", "fused_triton", "norm_elementwise", "pooling_heads_other", "memcpy_memset"]
PEAK, CEIL, PARAMS = 21.5e12, 18.28e12, 254.2e6


def classify(name, cat, infwd):
    if cat in ("gpu_memcpy", "gpu_memset"): return "memcpy_memset"
    if not infwd: return "pooling_heads_other"
    n = name.lower()
    for b, p in RULES:
        if re.search(p, n): return b


def union(iv):
    tot, cs, ce = 0.0, None, None
    for s, e in sorted(iv):
        if ce is None or s > ce:
            if ce is not None: tot += ce - cs
            cs, ce = s, e
        else: ce = max(ce, e)
    return tot + (ce - cs if ce is not None else 0)


def prof(fn):
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as p: fn(); torch.cuda.synchronize()
    f = tempfile.mktemp(suffix=".json"); p.export_chrome_trace(f); ev = json.load(open(f))["traceEvents"]; os.remove(f); return ev


def main():
    a = argparse.Namespace(name="prof", merge=True, compile=True, fused=True, ref_ops=False, graphs=False, batch=0, repeats=1, cdisable=True, tf32=False, note="")
    art, tok, lm, fast, hidden, _ = EB.build(a); sc = E.Scorer(tok, hidden, H.CAP, 0, fast)
    items, states = EB.load_set(); order = sorted(items, key=lambda i: i["n_tokens"]); sel = [order[k] for k in np.linspace(0, len(order) - 1, 30).astype(int)]
    for it in sel[::3]: H.one(art, sc.feat, *states[it["id"]])
    orig = fast.hidden
    def ann(*x, **k):
        with record_function("model_forward"): return orig(*x, **k)
    fast.hidden = ann; sc.hidden = ann
    # ---- layer 1: graphs off
    per, kern = [], collections.defaultdict(lambda: [0.0, 0])
    for it in sel:
        st, src = states[it["id"]]; torch.cuda.synchronize(); t = time.perf_counter(); H.one(art, sc.feat, st, src); torch.cuda.synchronize(); wall = time.perf_counter() - t
        ev = prof(lambda: H.one(art, sc.feat, st, src))
        an = [(e["ts"], e["ts"] + e["dur"]) for e in ev if e.get("cat") == "gpu_user_annotation" and e.get("name") == "model_forward"]
        ks = [e for e in ev if e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset") and "dur" in e]; b = collections.defaultdict(float); iv = []; fiv = []
        for e in ks:
            mid = e["ts"] + e["dur"] / 2; inf = any(s <= mid <= x for s, x in an); bk = classify(e["name"], e["cat"], inf); b[bk] += e["dur"] / 1e6; iv.append((e["ts"], e["ts"] + e["dur"]))
            if inf: fiv.append((e["ts"], e["ts"] + e["dur"]))
            if e["cat"] == "kernel": k = kern[(e["name"][:110], bk)]; k[0] += e["dur"] / 1e6; k[1] += 1
        fspan = sum(x - s for s, x in an) / 1e6
        per.append({"id": it["id"], "n_tokens": it["n_tokens"], "wall_s": wall, "gpu_busy_s": union(iv) / 1e6, "fwd_span_s": fspan, "fwd_busy_s": union(fiv) / 1e6, "sum_kernel_s": sum(b.values()), "buckets_s": dict(b), "n_kernels": len(ks)})
        print(it["n_tokens"], f"wall {wall:.3f} busy {per[-1]['gpu_busy_s']:.3f} kernels {len(ks)}", flush=True)
    def agg(sub):
        if not sub: return None
        tot = {k: sum(r["buckets_s"].get(k, 0) for r in sub) for k in BUCKETS}; s = sum(tot.values()); w = sum(r["wall_s"] for r in sub); bz = sum(r["gpu_busy_s"] for r in sub)
        return {"n_traces": len(sub), "tokens": sum(r["n_tokens"] for r in sub), "gpu_time_share": {k: v / s for k, v in tot.items()}, "gpu_time_s": tot, "sum_kernel_s": s, "wall_s": w, "gpu_busy_frac_of_wall": bz / w, "gpu_idle_frac_of_wall": 1 - bz / w,
                "fwd_idle_frac": 1 - sum(r["fwd_busy_s"] for r in sub) / max(1e-9, sum(r["fwd_span_s"] for r in sub)), "kernels_per_trace": sum(r["n_kernels"] for r in sub) / len(sub), "mean_kernel_us": 1e6 * s / sum(r["n_kernels"] for r in sub)}
    L1 = {"all": agg(per), "short_lt1k": agg([r for r in per if r["n_tokens"] < 1000]), "mid_1k_4k": agg([r for r in per if 1000 <= r["n_tokens"] <= 4000]), "long_gt4k": agg([r for r in per if r["n_tokens"] > 4000]),
          "top15": [{"kernel": k[0], "bucket": k[1], "ms_per_trace": 1e3 * v[0] / len(per), "calls_per_trace": v[1] / len(per)} for k, v in sorted(kern.items(), key=lambda kv: -kv[1][0])[:15]], "per_trace": per}
    # ---- layer 2: graphs on
    g = E.Graphed(fast, list(range(256, 8192 + 1, 256))); fast.hidden = orig; sc.hidden = g.hidden
    for it in sel[::3]: H.one(art, sc.feat, *states[it["id"]])
    def replay_ms(T):
        ids = torch.zeros(1, T, dtype=torch.long, device="cuda"); Tb = next(b for b in g.buckets if b >= T); s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize(); s.record(); g.g[Tb].replay(); e.record(); torch.cuda.synchronize(); return s.elapsed_time(e)
    per2 = []
    for it in sel:
        st, src = states[it["id"]]; T = it["n_tokens"]; Tb = next(b for b in g.buckets if b >= T)
        w = []
        for _ in range(3): torch.cuda.synchronize(); t = time.perf_counter(); H.one(art, sc.feat, st, src); torch.cuda.synchronize(); w.append(time.perf_counter() - t)
        r = float(np.median([replay_ms(T) for _ in range(5)])) / 1e3
        ev = prof(lambda: g.g[Tb].replay()); ks = [e for e in ev if e.get("cat") == "kernel" and "dur" in e]; ksum = sum(e["dur"] for e in ks) / 1e6
        per2.append({"id": it["id"], "n_tokens": T, "bucket": Tb, "wall_s": float(np.median(w)), "replay_s": r, "graph_kernel_sum_s": ksum, "graph_kernels": len(ks)})
        print(T, Tb, f"wall {per2[-1]['wall_s']:.4f} replay {r:.4f} ksum {ksum:.4f} nk {len(ks)}", flush=True)
    def agg2(sub):
        if not sub: return None
        w, r, k = (sum(x[f] for x in sub) for f in ("wall_s", "replay_s", "graph_kernel_sum_s")); real, comp = sum(x["n_tokens"] for x in sub), sum(x["bucket"] for x in sub); fl = 2 * PARAMS
        return {"n_traces": len(sub), "wall_s": w, "replay_s": r, "kernel_sum_s": k, "host_overhead_s": w - r, "host_overhead_frac_of_wall": (w - r) / w, "idle_in_replay_s": r - k, "idle_in_replay_frac": (r - k) / r if k else None,
                "real_tokens": real, "computed_tokens": comp, "padding_frac_of_computed": 1 - real / comp, "flops_wall_real": fl * real / w, "flops_replay_real": fl * real / r, "flops_replay_computed": fl * comp / r,
                "pct_peak_wall_real": fl * real / w / PEAK, "pct_ceiling_wall_real": fl * real / w / CEIL, "pct_peak_replay_real": fl * real / r / PEAK, "pct_ceiling_replay_real": fl * real / r / CEIL, "pct_ceiling_replay_computed": fl * comp / r / CEIL}
    allt = [i["n_tokens"] for i in items]; allb = [next(b for b in g.buckets if b >= t) for t in allt]
    L2 = {"all": agg2(per2), "short_lt1k": agg2([r for r in per2 if r["n_tokens"] < 1000]), "mid_1k_4k": agg2([r for r in per2 if 1000 <= r["n_tokens"] <= 4000]), "long_gt4k": agg2([r for r in per2 if r["n_tokens"] > 4000]),
          "padding_all300": {"real": sum(allt), "computed": sum(allb), "pad_frac": 1 - sum(allt) / sum(allb)}, "per_trace": per2, "nsys": "not installed"}
    json.dump({"flags": vars(a), "layer1_graphs_off": L1, "layer2_graphs_on": L2}, open(f"{ROOT}/results/profile_engine.json", "w"), indent=1)
    for k in ("all", "short_lt1k", "long_gt4k"): print(k, L1[k] and {x: round(y, 3) for x, y in L1[k]["gpu_time_share"].items()}, L2[k] and {x: (round(y, 4) if isinstance(y, float) else y) for x, y in L2[k].items()})
    for t in L1["top15"]: print(t)


if __name__ == "__main__": main()
