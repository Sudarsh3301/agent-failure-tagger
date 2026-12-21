"""Isolated GEMM efficiency + INT8 feasibility for the failure-tagger engine. Measurement only."""
import json, sys, time, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, "scripts")
import engine as E
CEIL, MATMUL_SHARE = 18.3, 0.6462074481478264
dev = "cuda"
art, tok, lm = E.load(merge=True); fast = E.Fast(lm)
cfg = lm.config
# ---- 1. shapes (K = in, N = out) per layer type, from actual modules after merge ----
shapes, per_layer = {}, []
for i, L in enumerate(fast.L):
    mods = L.linear_attn if L.block_type == "linear_attention" else L.self_attn
    names = []
    for n, m in list(mods.named_children()) + [("mlp." + n, m) for n, m in L.mlp.named_children()]:
        if isinstance(m, nn.Linear) and n not in ("mlp.gate_proj", "mlp.up_proj"): names.append((n, m.in_features, m.out_features))
    names.append(("mlp.gate_up_fused", L.gu_w.shape[1], L.gu_w.shape[0]))
    per_layer.append({"layer": i, "type": L.block_type, "linears": names})
    for n, k, nn_ in names: shapes.setdefault((k, nn_), []).append((i, n))
shape_tab = [{"K": k, "N": n, "per_model": len(v), "who": sorted({x[1] for x in v}), "n_layers_with": len({x[0] for x in v}),
              "gflop_per_1k_tokens": 2 * 1024 * k * n / 1e9} for (k, n), v in sorted(shapes.items())]
cnt = {(r["K"], r["N"]): r["per_model"] for r in shape_tab}
print("config", {a: getattr(cfg, a, None) for a in ("hidden_size", "intermediate_size", "num_hidden_layers")}); [print(r) for r in shape_tab]
params = sum(k * n * c for (k, n), c in cnt.items()); print("linear params per model", params)
del fast, lm, art; torch.cuda.empty_cache()

# ---- 2. M distribution ----
items = json.load(open("bench/bench_set.json"))["traces"]; T = np.array([i["n_tokens"] for i in items]); B = (np.ceil(T / 256) * 256).astype(int)
prof = json.load(open("results/profile_engine.json"))["layer1_graphs_off"]["per_trace"]; PT = [p["n_tokens"] for p in prof]
bucket_vals, bucket_cnt = np.unique(B, return_counts=True); print("buckets used", dict(zip(bucket_vals.tolist(), bucket_cnt.tolist())))
GRID = [256, 512, 1024, 2048, 4096, 8192]

def ev_time(fn, warm=10, reps=50):
    for _ in range(warm): fn()
    ts = []
    for _ in range(reps):
        a, b = torch.cuda.Event(True), torch.cuda.Event(True); a.record(); fn(); b.record(); torch.cuda.synchronize(); ts.append(a.elapsed_time(b))
    return float(np.median(ts))  # ms

def quant_act(x):
    s = x.abs().amax(-1, keepdim=True).float().clamp_min(1e-8) / 127
    return torch.round(x.float() / s).clamp_(-127, 127).to(torch.int8), s
def w8a8(x, wq_t, ws):
    xq, xs = quant_act(x); o = torch._int_mm(xq, wq_t); return (o.float() * xs * ws).to(torch.bfloat16)
try: w8a8_c = torch.compile(w8a8, dynamic=False)
except Exception as e: w8a8_c = None; print("compile n/a", e)
torch._dynamo.config.cache_size_limit = 64

res = {}  # (M,K,N) -> dict
def measure(M, K, N, int8=True, compiled=False):
    key = (M, K, N)
    r = res.setdefault(key, {})
    if "bf16_ms" not in r:
        x = torch.randn(M, K, device=dev, dtype=torch.bfloat16); w = torch.randn(N, K, device=dev, dtype=torch.bfloat16) * 0.02
        r["bf16_ms"] = ev_time(lambda: F.linear(x, w))
        if int8 and M > 16 and K % 8 == 0 and N % 8 == 0:
            wq = torch.randint(-127, 128, (N, K), device=dev, dtype=torch.int8); wq_t = wq.t(); ws = torch.rand(1, N, device=dev) * 0.01  # wq.t(): column-major B as _int_mm expects
            xq = torch.randint(-127, 128, (M, K), device=dev, dtype=torch.int8)
            r["int_mm_ms"] = ev_time(lambda: torch._int_mm(xq, wq_t))
            r["w8a8_ms"] = ev_time(lambda: w8a8(x, wq_t, ws))
            r["quant_only_ms"] = ev_time(lambda: quant_act(x))
            # accuracy sanity on real-ish data
            ref = F.linear(x, w).float(); got = w8a8(x, wq_t, torch.ones(1, N, device=dev) * 0).float() if False else None
            if compiled and w8a8_c is not None:
                try: r["w8a8_compiled_ms"] = ev_time(lambda: w8a8_c(x, wq_t, ws))
                except Exception as e: r["compile_err"] = str(e)[:120]
        del x, w
    return r
t0 = time.time()
for M in sorted(set(bucket_vals.tolist()) | set(GRID)):
    for (K, N) in cnt: measure(M, K, N, compiled=(M in GRID))
    print("M", M, f"{time.time()-t0:.0f}s", flush=True)
prof_res = {}
for t in sorted(set(PT)):
    for (K, N) in cnt:
        key = (t, K, N); x = torch.randn(t, K, device=dev, dtype=torch.bfloat16); w = torch.randn(N, K, device=dev, dtype=torch.bfloat16) * 0.02
        prof_res[key] = ev_time(lambda: F.linear(x, w)); del x, w
print("profiled-T done", f"{time.time()-t0:.0f}s")

# ---- tables ----
tf = lambda M, K, N, ms: 2 * M * K * N / (ms * 1e-3) / 1e12
per_M = []
for M in GRID:
    fl = sum(2 * M * K * N * c for (K, N), c in cnt.items()); t_bf = sum(res[(M, K, N)]["bf16_ms"] * c for (K, N), c in cnt.items())
    t_im = sum(res[(M, K, N)].get("int_mm_ms", np.nan) * c for (K, N), c in cnt.items()); t_w8 = sum(res[(M, K, N)].get("w8a8_ms", np.nan) * c for (K, N), c in cnt.items())
    t_wc = sum(res[(M, K, N)].get("w8a8_compiled_ms", np.nan) * c for (K, N), c in cnt.items())
    per_M.append({"M": M, "model_gemm_ms": t_bf, "tflops": fl / (t_bf * 1e-3) / 1e12, "pct_ceiling": 100 * fl / (t_bf * 1e-3) / 1e12 / CEIL,
                  "int_mm_ms": t_im, "w8a8_ms": t_w8, "w8a8_compiled_ms": t_wc, "int_mm_speedup": t_bf / t_im, "w8a8_speedup": t_bf / t_w8, "w8a8_compiled_speedup": t_bf / t_wc})
per_shape = []
for M in GRID:
    for (K, N), c in cnt.items():
        r = res[(M, K, N)]; d = {"M": M, "K": K, "N": N, "count": c, "bf16_ms": r["bf16_ms"], "bf16_tflops": tf(M, K, N, r["bf16_ms"]), "bf16_pct": 100 * tf(M, K, N, r["bf16_ms"]) / CEIL}
        for k in ("int_mm_ms", "w8a8_ms", "quant_only_ms", "w8a8_compiled_ms"):
            if k in r: d[k] = r[k]
        if "int_mm_ms" in r: d["int_mm_speedup"] = r["bf16_ms"] / r["int_mm_ms"]; d["int_mm_tops"] = tf(M, K, N, r["int_mm_ms"]); d["w8a8_speedup"] = r["bf16_ms"] / r["w8a8_ms"]
        if "w8a8_compiled_ms" in r: d["w8a8_compiled_speedup"] = r["bf16_ms"] / r["w8a8_compiled_ms"]
        per_shape.append(d)
def dist_time(field):  # ms per average trace over the real bucket distribution
    return float(np.mean([sum(res[(int(b), K, N)][field] * c for (K, N), c in cnt.items()) for b in B]))
wavg = {f: dist_time(f) for f in ("bf16_ms", "int_mm_ms", "w8a8_ms")}
flops_avg = float(np.mean([sum(2 * int(b) * K * N * c for (K, N), c in cnt.items()) for b in B]))
wavg_tflops = flops_avg / (wavg["bf16_ms"] * 1e-3) / 1e12
iso_prof = float(np.mean([sum(prof_res[(t, K, N)] * c for (K, N), c in cnt.items()) for t in PT]))
profiled_mm = json.load(open("results/profile_engine.json"))["layer1_graphs_off"]["all"]["gpu_time_s"]["matmul_bf16"] / len(PT) * 1e3
fl_prof = float(np.mean([sum(2 * t * K * N * c for (K, N), c in cnt.items()) for t in PT]))
sp_raw, sp_w8 = wavg["bf16_ms"] / wavg["int_mm_ms"], wavg["bf16_ms"] / wavg["w8a8_ms"]
amd = lambda s: 1 / ((1 - MATMUL_SHARE) + MATMUL_SHARE / s)
out = {"config": {a: getattr(cfg, a, None) for a in ("hidden_size", "intermediate_size", "num_hidden_layers")}, "ceiling_tflops": CEIL, "shape_table": shape_tab, "per_layer": per_layer,
       "linear_params_per_model": params, "bucket_hist": dict(zip(map(int, bucket_vals), map(int, bucket_cnt))), "mean_real_tokens": float(T.mean()), "mean_bucket_tokens": float(B.mean()),
       "per_M": per_M, "per_shape": per_shape, "weighted_avg_bucket_dist": {**wavg, "tflops_bf16": wavg_tflops, "int_mm_speedup": sp_raw, "w8a8_speedup": sp_w8},
       "isolated_vs_profiled": {"n_traces": len(PT), "mean_tokens": float(np.mean(PT)), "isolated_gemm_ms_per_trace": iso_prof, "profiled_matmul_ms_per_trace": profiled_mm, "ratio_profiled_over_isolated": profiled_mm / iso_prof,
                                "isolated_tflops": fl_prof / (iso_prof * 1e-3) / 1e12, "profiled_tflops": fl_prof / (profiled_mm * 1e-3) / 1e12},
       "amdahl": {"matmul_share": MATMUL_SHARE, "raw_int_mm_e2e": amd(sp_raw), "w8a8_e2e": amd(sp_w8), "w8a8_e2e_if_share_uses_isolated_ratio": None},
       "raw": {f"{k[0]}x{k[1]}x{k[2]}": v for k, v in res.items()}}
json.dump(out, open("results/gemm_check.json", "w"), indent=1)

f = lambda x, p=2: "n/a" if x != x else f"{x:.{p}f}"
md = ["# GEMM check: isolated bf16 linear efficiency and INT8 feasibility", "",
      "Measurement only. RTX 3050 6 GB laptop, bf16 `F.linear` (cuBLAS/cutlass) timed with CUDA events, warm-up 10, median of 50. Ceiling 18.3 TFLOP/s (bench/peak_probe.py 4096^3). Weights random (timing only). LoRA merged; shapes read from the loaded model.", "",
      f"Config: {out['config']}; linear params/model {params/1e6:.1f}M.", "", "## Shapes (K=in, N=out) after merge, 12 layers", "", "| K | N | per model | projections | GFLOP @1k tok |", "|---|---|---|---|---|"]
md += [f"| {r['K']} | {r['N']} | {r['per_model']} | {', '.join(r['who'])} | {r['gflop_per_1k_tokens']:.2f} |" for r in shape_tab]
md += ["", f"Layer types: " + ", ".join(f"{t}x{sum(1 for p in per_layer if p['type']==t)}" for t in sorted({p['type'] for p in per_layer})), "",
       f"## M distribution (bench_set, 300 traces, 256-buckets)", "", f"mean real tokens {T.mean():.0f}, mean bucket tokens {B.mean():.0f}. Bucket histogram: {out['bucket_hist']}", "",
       "## Per-M efficiency (whole-model GEMM set, summed over shape counts)", "", "| M | model GEMM ms | TFLOP/s | % of 18.3 |", "|---|---|---|---|"]
md += [f"| {r['M']} | {f(r['model_gemm_ms'])} | {f(r['tflops'])} | {f(r['pct_ceiling'],1)} |" for r in per_M]
md += [f"| bucket-dist weighted avg | {f(wavg['bf16_ms'])} | {f(wavg_tflops)} | {f(100*wavg_tflops/CEIL,1)} |", "", "Per-shape bf16 (TFLOP/s, % of ceiling):", "", "| M | " + " | ".join(f"{K}x{N}" for (K, N) in cnt) + " |", "|---|" + "---|" * len(cnt)]
for M in GRID: md.append(f"| {M} | " + " | ".join(f"{[d for d in per_shape if d['M']==M and d['K']==K and d['N']==N][0]['bf16_tflops']:.1f} ({[d for d in per_shape if d['M']==M and d['K']==K and d['N']==N][0]['bf16_pct']:.0f}%)" for (K, N) in cnt) + " |")
iv = out["isolated_vs_profiled"]
md += ["", "## Isolated vs profiled (same 30 traces as profile_engine, real T, graphs off)", "", "| | ms/trace | TFLOP/s |", "|---|---|---|", f"| isolated cuBLAS GEMMs (sum shape x count) | {f(iv['isolated_gemm_ms_per_trace'])} | {f(iv['isolated_tflops'])} |",
       f"| profiled matmul_bf16 kernels | {f(iv['profiled_matmul_ms_per_trace'])} | {f(iv['profiled_tflops'])} |", f"| ratio profiled/isolated | {f(iv['ratio_profiled_over_isolated'],3)} | |", "",
       "## INT8 (same shapes; `torch._int_mm` int8xint8->int32, M>16, K,N multiples of 8 satisfied)", "",
       "W8A8 path = per-token absmax quantise (eager torch ops: amax, div, round, clamp, to int8) + `_int_mm` + dequant (int32->fp32 * x_scale * w_scale -> bf16). 'compiled' = same glue under torch.compile.", "",
       "| M | K | N | bf16 ms | _int_mm ms | _int_mm x | W8A8 ms | W8A8 x | W8A8 compiled x |", "|---|---|---|---|---|---|---|---|---|"]
md += [f"| {d['M']} | {d['K']} | {d['N']} | {f(d['bf16_ms'],3)} | {f(d.get('int_mm_ms',float('nan')),3)} | {f(d.get('int_mm_speedup',float('nan')))} | {f(d.get('w8a8_ms',float('nan')),3)} | {f(d.get('w8a8_speedup',float('nan')))} | {f(d.get('w8a8_compiled_speedup',float('nan')))} |" for d in per_shape]
md += ["", "Whole-model sums per M:", "", "| M | bf16 ms | _int_mm ms | x | W8A8 ms | x | W8A8 compiled ms | x |", "|---|---|---|---|---|---|---|---|"]
md += [f"| {r['M']} | {f(r['model_gemm_ms'])} | {f(r['int_mm_ms'])} | {f(r['int_mm_speedup'])} | {f(r['w8a8_ms'])} | {f(r['w8a8_speedup'])} | {f(r['w8a8_compiled_ms'])} | {f(r['w8a8_compiled_speedup'])} |" for r in per_M]
md += [f"| bucket-dist avg | {f(wavg['bf16_ms'])} | {f(wavg['int_mm_ms'])} | {f(sp_raw)} | {f(wavg['w8a8_ms'])} | {f(sp_w8)} | | |", "",
       "## Amdahl [derived]", "", f"Matmul share of GPU kernel time = {MATMUL_SHARE*100:.1f}% (profile_engine). GEMM speed-up over the real bucket distribution: raw `_int_mm` {sp_raw:.2f}x, eager W8A8 {sp_w8:.2f}x.", "",
       "| GEMM path | GEMM speed-up | end-to-end replay speed-up |", "|---|---|---|", f"| raw _int_mm (upper bound, no quant glue) | {sp_raw:.2f}x | {amd(sp_raw):.3f}x |", f"| W8A8 eager | {sp_w8:.2f}x | {amd(sp_w8):.3f}x |", ""]
open("results/gemm_check.md", "w").write("\n".join(md)); print("\n".join(md))
