"""Per-trace wall time by length band. python bench/length_bands.py base|graphs [--repeats 2] -> results/length_bands_{mode}.json
base = today's pipeline (tag_trace.load_model('ft')); graphs = shipped engine (merge + fused + compile + cdisable + graphs). Same 300-trace set, same loop as bench_baseline / bench_engine."""
import os, sys, json, time
import numpy as np, torch, torch._dynamo
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, f"{ROOT}/scripts"); sys.path.insert(0, f"{ROOT}/bench")
import engine_bench as EB, harness as H   # engine_bench drops bench/ from sys.path
import engine as E
BANDS = [("<=1k", 0, 1024), ("1-2k", 1024, 2048), ("2-4k", 2048, 4096), ("4-8k", 4096, 8192)]   # on tokens after rendering and cap


def main():
    mode = sys.argv[1]; reps = int(sys.argv[sys.argv.index("--repeats") + 1]) if "--repeats" in sys.argv else 2
    j = json.load(open(H.BENCH)); pool, ww = H.load_pool(); pool.update(ww); items = j["traces"]; states = {i["id"]: pool[i["id"]] for i in items}
    if mode == "base":
        import tag_trace as TT
        art, feat = TT.load_model("ft")
    else:
        a = EB.parser().parse_args(["x", "--merge", "--fused", "--compile", "--cdisable", "--graphs"]); art, tok, lm, fast, hidden, _ = EB.build(a); feat = E.Scorer(tok, hidden, H.CAP, 0, fast).feat
    order = sorted(items, key=lambda i: i["n_tokens"])
    for it in [order[k] for k in np.linspace(0, len(order) - 1, 12).astype(int)]: H.one(art, feat, *states[it["id"]])
    torch.cuda.synchronize(); lats, walls = [], []
    for k in range(reps):
        dt, lat, _ = H.run_pass(art, feat, items, states); lats.append(lat); walls.append(dt); print(f"repeat {k}: {dt:.1f}s", flush=True)
    lat = np.mean(lats, 0); n = np.array([i["n_tokens"] for i in items]); out = {"mode": mode, "repeat_wall_s": walls, "traces_per_s": float(np.mean(len(items) / np.array(walls))), "bands": {}}
    for name, lo, hi in BANDS:
        m = (n > lo) & (n <= hi); t = lat[m]
        out["bands"][name] = {"n": int(m.sum()), "tokens": int(n[m].sum()), "mean_tokens": float(n[m].mean()), "traces_per_s": float(m.sum() / t.sum()), "tokens_per_s": float(n[m].sum() / t.sum()), "p50_ms": float(np.percentile(t, 50) * 1e3)}
    out["per_trace"] = [{"id": i["id"], "n_tokens": i["n_tokens"], "lat_s": float(l)} for i, l in zip(items, lat)]
    json.dump(out, open(f"{ROOT}/results/length_bands_{mode}.json", "w"), indent=1); print(json.dumps({k: v for k, v in out.items() if k != "per_trace"}, indent=1))


if __name__ == "__main__": main()
