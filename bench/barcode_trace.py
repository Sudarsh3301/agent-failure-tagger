"""Kernel timeline of ONE ~2k-token trace for the README barcode. python bench/barcode_trace.py base|opt|opt_nograph
base = today's pipeline (tag_trace.load_model('ft')); opt = shipped engine (merge+fused+compile+cdisable+graphs); opt_nograph = same without graphs.
-> results/barcode_{mode}.json: GPU events (start us, dur us, name, cat) of one profiled scoring call, relative to the first event."""
import os, sys, json, time, tempfile
import numpy as np, torch, torch._dynamo
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, f"{ROOT}/scripts"); sys.path.insert(0, f"{ROOT}/bench")
import harness as H
from torch.profiler import profile, ProfilerActivity
TARGET = 1950   # tokens (benchmark mean is 1,949.5)


def main():
    mode = sys.argv[1]; j = json.load(open(H.BENCH)); pool, ww = H.load_pool(); pool.update(ww)
    it = min(j["traces"], key=lambda i: (abs(i["n_tokens"] - TARGET), i["id"])); st, src = pool[it["id"]]
    if mode == "base":
        import tag_trace as TT
        art, feat = TT.load_model("ft")
    else:
        import engine_bench as EB, engine as E
        flags = ["x", "--merge", "--fused", "--compile", "--cdisable"] + (["--graphs"] if mode == "opt" else [])
        art, tok, lm, fast, hidden, _ = EB.build(EB.parser().parse_args(flags)); feat = E.Scorer(tok, hidden, H.CAP, 0, fast).feat
    for _ in range(4): H.one(art, feat, st, src)
    torch.cuda.synchronize(); w = []
    for _ in range(7): t = time.perf_counter(); H.one(art, feat, st, src); torch.cuda.synchronize(); w.append(time.perf_counter() - t)
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as p: H.one(art, feat, st, src); torch.cuda.synchronize()
    f = tempfile.mktemp(suffix=".json"); p.export_chrome_trace(f); ev = json.load(open(f))["traceEvents"]; os.remove(f)
    ks = sorted([e for e in ev if e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset") and "dur" in e], key=lambda e: e["ts"]); t0 = ks[0]["ts"]
    out = {"mode": mode, "id": it["id"], "n_tokens": it["n_tokens"], "wall_ms_median_unprofiled": float(np.median(w) * 1e3), "n_kernel_events": sum(e["cat"] == "kernel" for e in ks), "n_gpu_events": len(ks),
           "span_us": ks[-1]["ts"] + ks[-1]["dur"] - t0, "busy_us": sum(e["dur"] for e in ks), "events": [[e["ts"] - t0, e["dur"], e["name"][:90], e["cat"]] for e in ks]}
    json.dump(out, open(f"{ROOT}/results/barcode_{mode}.json", "w")); print({k: v for k, v in out.items() if k != "events"})


if __name__ == "__main__": main()
