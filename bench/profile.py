"""Day-1 GPU profile of today's single-trace pipeline on ~30 benchmark traces spread over length. -> results/profile_baseline.json
One torch.profiler session per trace; kernels bucketed by name (RULES) and by GPU annotation (model_forward vs outside = pooling)."""
import os, sys, json, time, re, collections, tempfile
import numpy as np, torch
from torch.profiler import profile, ProfilerActivity, record_function
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, f"{ROOT}/scripts"); sys.path.insert(0, f"{ROOT}/bench")
import tag_trace as TT, harness as H
sys.path[:] = [p for p in sys.path if p != f"{ROOT}/bench"]   # bench/profile.py must not shadow stdlib profile (transformers -> cProfile)

# first match wins; applied to lower-cased kernel name, only to kernels inside the model forward
RULES = [("full_attention", r"flash|fmha|sdpa|attention|softmax"),
         ("conv", r"conv"),
         ("gdn_fla", r"chunk_|gated_delta|wy_fast|recompute_w_u|solve_tril|merge_\d+x\d+|scaled_dot_kkt|l2norm|fused_recurrent|cumsum|fwd_kernel|fla"),
         ("matmul", r"gemm|cutlass|xmma|cublas|gemv|nvjet|s16816|ampere_|sm80_|wgmma|splitk|matmul"),
         ("norm_elementwise", r".*")]   # everything else in the forward: rmsnorm, silu, mul, add, rotary, cast, copy, ...
BUCKETS = ["gdn_fla", "full_attention", "matmul", "conv", "norm_elementwise", "pooling_heads_other", "memcpy_memset"]
ANN_FWD, N_PROF = "model_forward", 30


def classify(name, cat, in_fwd):
    if cat in ("gpu_memcpy", "gpu_memset"): return "memcpy_memset"
    if not in_fwd: return "pooling_heads_other"
    n = name.lower()
    for b, pat in RULES:
        if re.search(pat, n): return b


def union(iv):
    tot, cur_s, cur_e = 0.0, None, None
    for s, e in sorted(iv):
        if cur_e is None or s > cur_e:
            if cur_e is not None: tot += cur_e - cur_s
            cur_s, cur_e = s, e
        else: cur_e = max(cur_e, e)
    return tot + (cur_e - cur_s if cur_e is not None else 0)


def main():
    j = json.load(open(H.BENCH)); pool, ww = H.load_pool(); pool.update(ww)
    art, feat = TT.load_model("ft"); cells = dict(zip(feat.__code__.co_freevars, feat.__closure__)); plm = cells["plm"].cell_contents
    items = sorted(j["traces"], key=lambda i: i["n_tokens"]); sel = [items[k] for k in np.linspace(0, len(items) - 1, N_PROF).astype(int)]
    state = {}
    plm.register_forward_pre_hook(lambda m, i: state.__setitem__("rf", record_function(ANN_FWD)) or state["rf"].__enter__() and None)
    plm.register_forward_hook(lambda m, i, o: state["rf"].__exit__(None, None, None) and None)
    for it in sel[::3]: H.one(art, feat, *[pool[it["id"]][0], pool[it["id"]][1]])   # warm-up on varied lengths
    torch.cuda.synchronize(); per = []; kern = collections.defaultdict(lambda: [0.0, 0])
    for it in sel:
        st, src = pool[it["id"]]; torch.cuda.synchronize(); t = time.perf_counter(); H.one(art, feat, st, src); torch.cuda.synchronize(); wall = time.perf_counter() - t   # unprofiled wall
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as p:
            H.one(art, feat, st, src); torch.cuda.synchronize()
        f = tempfile.mktemp(suffix=".json"); p.export_chrome_trace(f); ev = json.load(open(f))["traceEvents"]; os.remove(f)
        ann = [(e["ts"], e["ts"] + e["dur"]) for e in ev if e.get("cat") == "gpu_user_annotation" and e.get("name") == ANN_FWD]
        ks = [e for e in ev if e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset") and "dur" in e]
        b = collections.defaultdict(float); iv = []
        for e in ks:
            mid = e["ts"] + e["dur"] / 2; infwd = any(s <= mid <= x for s, x in ann); bk = classify(e["name"], e["cat"], infwd); b[bk] += e["dur"] / 1e6; iv.append((e["ts"], e["ts"] + e["dur"]))
            if e["cat"] == "kernel": k = kern[(e["name"][:110], bk)]; k[0] += e["dur"] / 1e6; k[1] += 1
        busy = union(iv) / 1e6; span = (max(x for _, x in iv) - min(s for s, _ in iv)) / 1e6
        per.append({"id": it["id"], "n_tokens": it["n_tokens"], "wall_s": wall, "gpu_busy_s": busy, "kernel_span_s": span, "sum_kernel_s": sum(b.values()), "buckets_s": dict(b), "n_kernels": len(ks)})
        print(it["n_tokens"], f"wall {wall:.3f} busy {busy:.3f} span {span:.3f} kernels {len(ks)}", flush=True)
    def agg(sub):
        if not sub: return None
        tot = {k: sum(r["buckets_s"].get(k, 0) for r in sub) for k in BUCKETS}; s = sum(tot.values()); w = sum(r["wall_s"] for r in sub); bz = sum(r["gpu_busy_s"] for r in sub); sp = sum(r["kernel_span_s"] for r in sub)
        return {"n_traces": len(sub), "tokens": sum(r["n_tokens"] for r in sub), "gpu_time_share": {k: v / s for k, v in tot.items()}, "gpu_time_s": tot, "wall_s": w, "gpu_busy_frac_of_wall": bz / w, "gpu_idle_frac_of_wall": 1 - bz / w,
                "idle_within_kernel_span_frac": 1 - bz / sp, "mean_kernel_us": 1e6 * s / sum(r["n_kernels"] for r in sub), "kernels_per_trace": sum(r["n_kernels"] for r in sub) / len(sub)}
    out = {"n_profiled": len(per), "rules": RULES, "all": agg(per), "short_lt1k": agg([r for r in per if r["n_tokens"] < 1000]), "mid_1k_4k": agg([r for r in per if 1000 <= r["n_tokens"] <= 4000]), "long_gt4k": agg([r for r in per if r["n_tokens"] > 4000]),
           "top15": [{"kernel": k[0], "bucket": k[1], "gpu_s": v[0], "calls": v[1]} for k, v in sorted(kern.items(), key=lambda kv: -kv[1][0])[:15]], "per_trace": per}
    out["bucket_names_seen"] = sorted({k[0] for k in kern})[:0] or None
    json.dump(out, open(f"{ROOT}/results/profile_baseline.json", "w"), indent=1)
    json.dump({f"{k[1]}|{k[0]}": v for k, v in kern.items()}, open(f"{ROOT}/results/profile_kernels_all.json", "w"), indent=1)
    for k in ("all", "short_lt1k", "mid_1k_4k", "long_gt4k"):
        a = out[k]; print(k, a and {x: round(y, 3) for x, y in a["gpu_time_share"].items()}, a and round(a["gpu_idle_frac_of_wall"], 3))
    for t in out["top15"]: print(t)


if __name__ == "__main__": main()
