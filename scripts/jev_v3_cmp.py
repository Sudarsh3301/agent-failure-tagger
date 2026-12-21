"""v3 against Jev on the same test traces. Jev predictions are the saved ones from the v2-era run (local/preds/jev_test.jsonl, jev-1.16.0); no new API calls.
Reuses the v3 test-look code (scripts/ft_ship_v3.py) for data, metrics and the paired group bootstrap. -> results/jev_v3_cmp.{md,json}
Run from the WSL venv: python scripts/jev_v3_cmp.py"""
import os, sys, json
D = os.path.dirname(os.path.abspath(__file__)); sys.argv = [sys.argv[0], "test"]
src = open(f"{D}/ft_ship_v3.py", encoding="utf8").read()
src = src.replace('assert os.path.exists(f"{FT}/tagger.joblib") and (MODE == "dry" or not os.path.exists(OUTJ)), "fit not run, or the test look was already taken"', "pass")
src = src.split("J = {\"mode\": MODE")[0]
__file__ = f"{D}/ft_ship_v3.py"; exec(compile(src, "ft_ship_v3_setup", "exec"))
def verdict(v, up=True): return ("better" if v[1] > 0 else "worse" if v[2] < 0 else "no change") if up else ("better" if v[2] < 0 else "worse" if v[1] > 0 else "no change")
JEV = {p["id"]: p for p in map(json.loads, open(f"{ROOT}/local/preds/jev_test.jsonl")) if "probs" in p}
OUT = {"jev_model": "jev-1.16.0", "start": {}, "has_error_auroc": {}}

def cmp_start(rows, T_, grp_key, gate_off):
    rows = [r for r in rows if r["_meta"]["id"] in JEV]
    P3 = preds(art3, T_, rows, gate_off); a, b = start_items(rows, P3, grp_key), start_items(rows, JEV, grp_key)
    assert [x["id"] for x in a] == [x["id"] for x in b]
    return dict(n=len(a), **boot_means(np.array([x["grp"] for x in a]), arr(a), arr(b)))

for s in SRC_IN:
    rs = [r for r in ind if r["_meta"]["source"] == s]
    OUT["start"][NM[s]] = cmp_start(rs, T_ind, "group", False); OUT["start"][NM[s]]["n_rows_total"] = len(fe_ok(rs))
OUT["start"]["Who&When (old test half)"] = cmp_start(old, T_old, "trace_id", True)
# has-error AUROC: v3 Flag has-error output vs Jev 1 - P(none)
traces = {}
for r in ind:
    m = r["_meta"]
    if f"{m['trace_id']}/first_error_step" in JEV: traces.setdefault(m["trace_id"], (m["source"], f"{m['source']}|{m['group']}", r["state"]))
for gname in ("APB", "CTB", "pooled"):
    ts = [t for t in traces if T_ind[t]["fe"] is not None and (gname == "pooled" or NM[traces[t][0]] == gname)]
    y = [T_ind[t]["fe"] != "none" for t in ts]; g = [traces[t][1] for t in ts]
    sv3 = [TG.apply(art3, traces[t][2], T_ind[t]["ks"], T_ind[t]["X"][0].astype(np.float32), source=traces[t][0])["flag_has_error"] for t in ts]
    sj = [1 - JEV[f"{t}/first_error_step"]["probs"].get("none", 0.0) for t in ts]
    OUT["has_error_auroc"][gname] = dict(n=len(ts), pos=int(sum(y)), v3=auc_ci(y, sv3, g), jev=auc_ci(y, sj, g), diff=auc_diff_ci(y, sv3, sj, g))

f3 = lambda v: f"{v[0]:.3f} [{v[1]:.3f}, {v[2]:.3f}]"; fd = lambda v: f"{v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]"
L = ["# v3 against Jev, same test traces", "", "Jev = saved predictions of jev-1.16.0 (local/preds/jev_test.jsonl, the v2-era run); scored here with the v3 metric code. "
     "Start here: failed traces only, argmax over steps, never 'none'. Paired 95% group bootstrap (2000 resamples).", "",
     "| test set | n | metric | v3 | Jev | v3 - Jev [95% CI] | verdict |", "|---|---|---|---|---|---|---|"]
for k, v in OUT["start"].items():
    for m, up in (("hit1", True), ("top3", True), ("start2", True), ("read", False)):
        L.append(f"| {k} | {v['n']} | {dict(hit1='Hit@1', top3='Top-3', start2='Start@2', read='steps read')[m]} | {f3(v[m]['a'])} | {f3(v[m]['b'])} | {fd(v[m]['diff'])} | {verdict(v[m]['diff'], up)} |")
L += ["", "Has-error AUROC (v3 Flag has-error output vs Jev 1 - P(no error))", "", "| group | n (positives) | v3 | Jev | v3 - Jev [95% CI] | verdict |", "|---|---|---|---|---|---|"]
for k, v in OUT["has_error_auroc"].items(): L.append(f"| {k} | {v['n']} ({v['pos']}) | {f3(v['v3'])} | {f3(v['jev'])} | {fd(v['diff'])} | {verdict(v['diff'])} |")
json.dump(OUT, open(f"{ROOT}/results/jev_v3_cmp.json", "w"), indent=1); open(f"{ROOT}/results/jev_v3_cmp.md", "w", encoding="utf8").write("\n".join(L) + "\n"); print("\n".join(L))
