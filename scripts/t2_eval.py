"""Terminus2 (CodeTraceBench) as a held-out new-framework test set: never used for training or tuning.
  python t2_eval.py build : download the 923 Terminus2 runs, parse with CodeTracer's numbering (step k = episode-(k-1)/response + episode-k/prompt),
                            keep runs where steps 1..step_count all exist and parsed count - step_count is 0..3 (cut to step_count), every
                            labelled step's stored text equals the archive's response.txt, and there is >= 1 incorrect step (error traces only).
                            Rows via build_rows.fit_trace / make_rows -> local/rows/t2_test.jsonl, results/t2_build.json
  python t2_eval.py score : shipped fine-tuned and frozen taggers on those rows; all / tasks seen with mini-SWE-agent or SWE-agent / new tasks
                            -> results/t2_eval.{md,json}"""
import os, sys, json, re, collections
from concurrent.futures import ThreadPoolExecutor
MODE = sys.argv[1]; sys.argv = sys.argv[:1]
D_ = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, D_)
import numpy as np, pandas as pd
import build_rows as B
from render import _text
ROOT = B._ROOT; CT = f"{B.D}/CodeTraceBench"; ROWS = f"{B.OUT}/t2_test.jsonl"


def t2_parse(tf):
    """-> (task, {step_id: step}, {step_id: raw response text}); step ids as in CodeTracer's terminus2 parser (gaps kept, not renumbered)."""
    names = {m.name: m for m in tf.getmembers() if m.isfile()}; eps = {}
    for n in names:
        mm = re.search(r"agent-logs/episode-(\d+)/(response|prompt)\.txt$", n)
        if mm: eps.setdefault(int(mm.group(1)), {})[mm.group(2)] = names[n]
    rd = lambda m: tf.extractfile(m).read().decode("utf-8", "replace")
    steps, raw = {}, {}
    if eps:
        for k in range(1, max(eps) + 2):
            a, o = eps.get(k - 1, {}).get("response"), eps.get(k, {}).get("prompt")
            if not a and not o: continue
            ra = rd(a) if a else ""; obs = rd(o) if o else ""; i = obs.find("New Terminal Output:")
            steps[k] = {"actor": "agent", "action": B_t2_action(ra) if a else "", "obs": (obs[i + 20:] if i >= 0 else obs).strip()}; raw[k] = ra
    task = ""
    res = [m for n, m in names.items() if n.endswith("results.json")]
    if res:
        try: task = json.loads(rd(res[0])).get("instruction", "") or ""
        except Exception: pass
    return task, steps, raw


def B_t2_action(txt):   # = CodeTracer terminus2 _extract_action_text
    try:
        o = json.loads(txt)
        if isinstance(o, dict):
            cmds = o.get("commands") or []
            if isinstance(cmds, list) and cmds:
                return "\n".join(p for p in ((c.get("keystrokes", "") if isinstance(c, dict) else c if isinstance(c, str) else "") for c in cmds) if p)
            return "\n".join(x for x in [o.get("analysis") or o.get("state_analysis") or "", o.get("plan") or o.get("explanation") or ""] if x)
    except Exception:
        pass
    return txt.strip()


if MODE == "build":
    from huggingface_hub import hf_hub_download
    m = pd.read_parquet(f"{CT}/bench_manifest.full.parquet")
    seen_tasks = set(m[m.agent.isin(["mini-SWE-agent", "SWE-agent"])].task_name)
    t2 = m[m.agent == "Terminus2"].reset_index(drop=True)
    def get(p):
        for _ in range(3):
            try: return hf_hub_download("NJU-LINK/CodeTraceBench", p, repo_type="dataset", local_dir=CT)
            except Exception as e: err = e
        return None
    with ThreadPoolExecutor(16) as ex: paths = list(ex.map(get, t2.artifact_path))
    drop = collections.Counter(); rows, kept = [], []
    for (_, r), p in zip(t2.iterrows(), paths):
        if not p: drop["download_failed"] += 1; continue
        try: task, steps, raw = t2_parse(B._read_tar(p))
        except Exception: drop["parse_error"] += 1; continue
        sc = int(r.step_count); n = len(steps)
        if not (0 <= n - sc <= 3): drop["parsed_count_not_0_to_3_above_step_count"] += 1; continue
        if any(k not in steps for k in range(1, sc + 1)): drop["missing_episode_within_step_count"] += 1; continue
        inc, unu = B.ctb_labels(r)
        if not inc: drop["no_incorrect_step"] += 1; continue
        if not all(1 <= i <= sc for i in inc | unu): drop["label_out_of_range"] += 1; continue
        refs = [(int(x["step_id"]), ((x.get("action_ref") or {}).get("content"))) for st in r.incorrect_stages for x in (st.get("steps") if st.get("steps") is not None else [])]
        refs = [(k, c) for k, c in refs if isinstance(c, str) and c]
        if any(raw.get(k, "").strip() != c.strip() for k, c in refs): drop["label_text_differs_from_archive"] += 1; continue
        tr = {"task": task, "steps": [steps[k] for k in range(1, sc + 1)]}
        labs, fe = B.ctb_gold(inc, unu, sc)
        rec = dict(source="codetracebench", subset="Terminus2", group=f"t2/{r.task_name}", trace_id=f"t2/{r.traj_id}", trace=tr,
                   forbidden=[r.traj_id, r.task_slug], first_err=fe, labels=labs)
        res = B.fit_trace(rec)
        if isinstance(res, str): drop[f"fit_{res}"] += 1; continue
        text, omit, ft = res
        for row in B.make_rows(rec, "test", text, omit, ft):
            row["_meta"]["seen_task"] = r.task_name in seen_tasks; rows.append(row)
        kept.append(dict(traj=r.traj_id, task=r.task_name, seen_task=r.task_name in seen_tasks, n_refs=len(refs), cut=omit is not None,
                         cut_gold=omit is not None and omit[0] <= fe <= omit[1], steps=sc, model=r.model))
    with open(ROWS, "w") as f:
        for row in rows: f.write(json.dumps(row, ensure_ascii=False) + "\n")
    st = dict(manifest=len(t2), kept=len(kept), dropped=dict(drop), seen_task_traces=sum(k["seen_task"] for k in kept), new_task_traces=sum(not k["seen_task"] for k in kept),
              tasks=len({k["task"] for k in kept}), traces_with_text_checked=sum(k["n_refs"] > 0 for k in kept), cut=sum(k["cut"] for k in kept),
              first_error_in_cut_region=sum(k["cut_gold"] for k in kept), median_steps=float(np.median([k["steps"] for k in kept])) if kept else 0,
              models=dict(collections.Counter(k["model"] for k in kept)))
    json.dump(dict(stats=st, kept=kept), open(f"{ROOT}/results/t2_build.json", "w"), indent=1); print(json.dumps(st, indent=1)); sys.exit()

# ======================================================================= score
import torch, pickle
import tagger as TG, cache_feats as CF, eval as E
rows = [json.loads(l) for l in open(ROWS)]; tids = sorted({r["_meta"]["trace_id"] for r in rows}); st_of = {r["_meta"]["trace_id"]: r["state"] for r in rows}
FC = f"{ROOT}/local/feats/t2_feats.pkl"
if os.path.exists(FC): FEATS = pickle.load(open(FC, "rb"))
else:
    FEATS = {}
    from kev.checkpoint import Checkpoint, LoadOptions        # frozen tagger: PyTorch conv path, as its cached features
    tok, model = Checkpoint(CF.RUN).load("cuda", LoadOptions(dtype=torch.bfloat16)); lm = model.lm.eval()
    FEATS["frozen"] = {t: (lambda o: (o[0], o[1]))(CF.featurize(lm, tok, st_of[t])) for t in tids}; del model, lm; torch.cuda.empty_cache()
    import ft_backbone as FB, fla_conv; fla_conv.patch()      # fine-tuned tagger: fla conv path, as it was trained
    tok, plm = FB.load(f"{ROOT}/artifacts/tagger_ft/lora.pt"); FEATS["ft"] = {t: FB.featurize(plm, tok, st_of[t]) for t in tids}
    pickle.dump(FEATS, open(FC, "wb"))
arts = {"fine-tuned": (TG.load(f"{ROOT}/artifacts/tagger_ft"), {t: {"ks": v[0], "X": v[1].astype(np.float32)[None]} for t, v in FEATS["ft"].items()}, [12]),
        "frozen": (TG.load(), {t: {"ks": v[0], "X": v[1]} for t, v in FEATS["frozen"].items()}, CF.LAYERS)}
subsets = {"all": rows, "tasks seen with other agents": [r for r in rows if r["_meta"]["seen_task"]], "new tasks": [r for r in rows if not r["_meta"]["seen_task"]]}
J = {}
for nm, (art, T, layers) in arts.items():
    for gate_off in (False, True):
        P = {p["id"]: p for p in TG.row_preds(art, T, layers, rows, gate_off=gate_off)}
        for sn, rs in subsets.items():
            for r in E.evaluate(rs, P):
                if r["block"] != "headline": continue
                J.setdefault(nm, {}).setdefault(sn, {})[f"{r['qtype']}{'_gate_off' if gate_off else ''}"] = {"n": r.get("n"), **{k: list(map(float, v)) for k, v in r["metrics"].items()}}
b = json.load(open(f"{ROOT}/results/t2_build.json"))["stats"]
f = lambda v: f"{v[0]:.2f} ({v[1]:.2f}-{v[2]:.2f})"
L = ["# Terminus2: held-out new-framework test (scripts/t2_eval.py)", "",
     f"CodeTraceBench Terminus2 runs (terminal-agent sessions; no Terminus2 run was used for training or tuning). {b['kept']} of {b['manifest']} runs pass the alignment filters and have at least one incorrect step "
     f"({b['tasks']} tasks; {b['seen_task_traces']} runs on tasks the training agents also did, {b['new_task_traces']} on new tasks). Dropped: {b['dropped']}. "
     f"Gold first error in a cut-out middle region: {b['first_error_in_cut_region']} of {b['kept']} (those rows are left out of Hit@1 as in the main evaluation). The kept runs may be easier than the dropped ones (selection by archive completeness).", "",
     "| model | subset | first-error Hit@1 (gate on) | which-step Hit@1 (gate off) | first-error NLL | step AUROC |", "|---|---|---|---|---|---|"]
for nm in arts:
    for sn in subsets:
        d = J[nm][sn]; fe, fo, se = d.get("first_error_step", {}), d.get("first_error_step_gate_off", {}), d.get("step_is_error", {})
        L.append(f"| {nm} | {sn} | {f(fe['hit1']) if fe else '-'} | {f(fo['hit1']) if fo else '-'} | {fe['nll'][0]:.3f} | {f(se['auroc']) if se.get('auroc') else '-'} |")
json.dump(J, open(f"{ROOT}/results/t2_eval.json", "w"), indent=1)
open(f"{ROOT}/results/t2_eval.md", "w", encoding="utf8").write("\n".join(L) + "\n"); print("\n".join(L))
