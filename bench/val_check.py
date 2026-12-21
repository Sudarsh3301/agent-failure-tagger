"""Accuracy check of the merged/optimised path vs the original pipeline on all in-domain val traces (APB+CTB). No refit.
python bench/val_check.py orig|opt   -> results/val_check_outs_{mode}.pt ;  python bench/val_check.py stats -> results/merge_val_check.{md,json}
optg = opt + CUDA graphs (shipped config); python bench/val_check.py stats optg -> results/graphs_val_check.{md,json}"""
import os, sys, json, time
import numpy as np, torch, torch._dynamo   # before bench/ is on sys.path
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, f"{ROOT}/scripts"); sys.path.insert(0, f"{ROOT}/bench")
import engine_bench as EB, harness as H, cache_feats as CF   # engine_bench drops bench/ from sys.path (bench/profile.py shadows stdlib)
OUT = f"{ROOT}/results/val_check_outs_%s.pt"; SRC = {"agentprocessbench": "APB", "codetracebench": "CTB"}


def run(mode):
    if mode == "orig":
        import tag_trace as TT, tagger as TG
        art, feat = TT.load_model("ft")
    else:
        import engine as E, tagger as TG
        a = EB.parser().parse_args(["x", "--merge", "--fused", "--compile", "--cdisable"] + (["--graphs"] if mode == "optg" else [])); art, tok, lm, fast, hidden, _ = EB.build(a); feat = E.Scorer(tok, hidden, H.CAP, 0, fast).feat
    V = CF.load_rows("val"); outs = {}; t0 = time.time()
    for n, (t, v) in enumerate(V.items()):
        outs[t] = H.pack(TG.apply(art, v["state"], *feat(v["state"]), source=v["source"]))
    print(mode, len(outs), f"{time.time() - t0:.0f}s"); torch.save(outs, OUT % mode)


def stats(m2="opt"):
    NAME = "merge_val_check" if m2 == "opt" else "graphs_val_check"; CFG = "merge + fused + compile" if m2 == "opt" else "merge + fused + compile + CUDA graphs (shipped config)"
    import pandas as pd
    from sklearn.metrics import roc_auc_score
    V = CF.load_rows("val"); O = {m: torch.load(OUT % m, weights_only=False) for m in ("orig", m2)}; T = list(V)
    rawf = {}   # label code as in scripts/eval_v3.py
    for s in ("bfcl", "gaia_dev", "hotpotqa", "tau2"):
        for l in open(f"{ROOT}/local/data/AgentProcessBench/{s}/test.jsonl", encoding="utf8"):
            j = json.loads(l); rawf[f"apb/{s}/{j['query_index']}/{j['sample_index']}"] = int(j["final_label"])
    man = pd.read_parquet(f"{ROOT}/local/data/CodeTraceBench/bench_manifest.full.parquet"); ctbf = {"ctb/" + a: (not bool(b)) for a, b in zip(man.traj_id, man.solved)}
    def fail(t):
        if t.startswith("apb/"): v = rawf.get(t); return None if v is None or v == 0 else v == -1
        return ctbf.get(t)
    fe = {t: V[t]["fe"] for t in T}; src = {t: SRC[V[t]["source"]] for t in T}
    def start(m, t): o = O[m][t]; return o["ks"][int(np.argmax(o["dist"]))]
    gold = {t: int(fe[t]) for t in T if fe[t] not in (None, "none")}
    def met(name, ts, m, rs=None):   # rs: resampled list of traces (with repeats)
        ts = rs if rs is not None else ts
        if name in ("hit1", "start2"):
            ts = [t for t in ts if t in gold]; s = np.array([start(m, t) for t in ts]); g = np.array([gold[t] for t in ts])
            return float(np.mean(s == g)) if name == "hit1" else float(np.mean((s <= g) & (g - s <= 2)))
        lab, key = (lambda t: fe[t] != "none", "flag_has_error") if name == "auc_has_error" else (fail, "flag")
        ts = [t for t in ts if lab(t) is not None]; y = [bool(lab(t)) for t in ts]
        return float(roc_auc_score(y, [O[m][t][key] for t in ts])) if len(set(y)) == 2 else float("nan")
    rng = np.random.default_rng(0); res = {}
    for grp in ("APB", "CTB", "pooled"):
        ts = [t for t in T if grp == "pooled" or src[t] == grp]; idx = [rng.integers(0, len(ts), len(ts)) for _ in range(2000)]
        for name in ("hit1", "start2", "auc_has_error", "auc_run_failed"):
            a, b = met(name, ts, "orig"), met(name, ts, m2); d = []
            for ix in idx:
                rs = [ts[i] for i in ix]; x, y = met(name, ts, "orig", rs), met(name, ts, m2, rs)
                if not (np.isnan(x) or np.isnan(y)): d.append(y - x)
            res[f"{grp}/{name}"] = {"orig": a, "opt": b, "diff": b - a, "ci95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))], "n_boot": len(d),
                                    "n": len([t for t in ts if (t in gold if name in ("hit1", "start2") else (fe[t] is not None if name == "auc_has_error" else fail(t) is not None))])}
    pooled = [v for k, v in res.items() if k.startswith("pooled/")]
    acc = all(v["ci95"][0] <= 0 <= v["ci95"][1] and abs(v["diff"]) <= .01 for v in pooled)
    flips = sum(start("orig", t) != start(m2, t) for t in gold)
    j = {"results": res, "verdict": "ACCEPT" if acc else "QUALITY COST", "start_flips_orig_vs_opt": flips, "n_traces": len(T), "n_error_traces": len(gold), "bootstrap": "paired by trace, 2000 resamples, seed 0"}
    json.dump(j, open(f"{ROOT}/results/{NAME}.json", "w"), indent=1)
    L = [f"# {NAME}: original pipeline vs {CFG}, in-domain val (APB + CTB)", "", f"{len(T)} traces ({len(gold)} error traces). Same artifact heads and Flag, nothing refitted. Diff = optimised - original; 95% CI from a paired bootstrap by trace (2,000 resamples). Start-here = argmax over steps, error traces only; Flag has-error = flag_has_error, run-failed = flag.", "",
         "| group | metric | n | original | optimised | diff | 95% CI |", "|---|---|---|---|---|---|---|"]
    for k, v in res.items(): g, n = k.split("/"); L.append(f"| {g} | {n} | {v['n']} | {v['orig']:.3f} | {v['opt']:.3f} | {v['diff']:+.3f} | [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}] |")
    L += ["", f"Start-here picks that differ between the two paths: {flips} of {len(gold)} error traces.", "", f"**Verdict: {j['verdict']}** (ACCEPT needs every pooled CI to include 0 and |diff| <= .01)."]
    open(f"{ROOT}/results/{NAME}.md", "w").write("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__": stats(*sys.argv[2:]) if sys.argv[1] == "stats" else run(sys.argv[1])
