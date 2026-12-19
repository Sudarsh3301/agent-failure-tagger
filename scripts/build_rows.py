"""Build Kev training/eval rows (first_error_step, step_is_error) from AgentProcessBench, CodeTraceBench,
Who&When and Who&When Pro (alfworld).  Usage: python build_rows.py [--check]

Row = Kev's labelled-record format (kev/data.py load_records; skills/kev-finetune/references/data-format.md):
  {"state", "questions": {qid: {"type", "instructions", ["criteria"], "label"}}, "_meta": {...}}
load_records merges `_meta` into the record's own meta, and the trainer/api ignore unknown _meta keys, so all eval metadata
lives there.  Train with: python -m kev.train --data train.jsonl --max_state 8192 --p_none 0 --p_none_distract 0 --p_distract 0
(Kev's default augmentation would delete the true step option and relabel it "other"; permutation is harmless).
"""
import collections, glob, io, json, random, re, sys, tarfile
import pandas as pd, zstandard
from tokenizers import Tokenizer
from render import render, steps_from_messages, _text

import os
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_L = os.path.join(_ROOT, "local")
D = os.path.join(_L, "data")
WWP = os.path.join(D, "who-when-pro", "data_release", "text", "alfworld")  # extract data_release.tar.gz there
TOK = os.path.join(_L, "tok", "tokenizer.json")  # Qwen/Qwen3.5-0.8B-Base tokenizer.json
OUT = os.path.join(_L, "rows")
MAX_STATE = 8192                                   # kev.train --max_state; Kev row limit = max_state + 640, packed = max_state + 1664
MAX_OPTIONS = 255                                  # kev/api.py MAX_OPTIONS (choice criteria 1..255)
tok = Tokenizer.from_file(TOK)
_SPECIAL = re.compile(r"<\|([A-Za-z0-9_]+)\|>")    # kev.model.user_tokens rewrites these before tokenizing
_cache = {}


def ntok(s):
    if s not in _cache:
        _cache[s] = len(tok.encode(_SPECIAL.sub(r"<¦\1¦>", s), add_special_tokens=False).ids)
    return _cache[s]


def branch_len(instr, options):                    # kev.model.encode: <q> instr, (<opt> o </opt>)*, <decide>
    return 1 + ntok(instr) + sum(2 + ntok(o) for o in options) + 1


def kev_fits(state, instr, options):               # kev.model.fits with training_context(MAX_STATE)
    S, br = 1 + ntok(state), branch_len(instr, options)
    return S <= MAX_STATE and S + br <= MAX_STATE + 640 and S + br <= MAX_STATE + 1664


FE = ["Which step is the first error step in this agent trace? Answer none if there is no error.",
      "Find the earliest step where the agent went wrong. Answer with its step number, or none if every step is fine.",
      "At which step does this trace first go wrong? Choose none if there is no faulty step."]
SE = ["Is step {k} an error?", "Did the agent make a mistake at step {k}?", "Is step {k} of this trace a faulty step?"]


# ---------------- loaders: each returns dicts {source, subset, group, trace_id, trace, forbidden, first_err, labels}
# labels: per-step list, 1 = error, 0 = not error, None = excluded (or whole list None when the source has none)
def load_apb():
    out, dropped = [], 0
    for sub in ["bfcl", "gaia_dev", "hotpotqa", "tau2"]:
        for l in open(f"{D}/AgentProcessBench/{sub}/test.jsonl"):
            r = json.loads(l)
            asst = [i for i, m in enumerate(r["messages"]) if m.get("role") == "assistant"]
            tr = steps_from_messages(r["messages"])
            if not tr["task"].strip():   # tau2: the agent speaks first, so the task is the (policy) system prompt
                tr["task"] = next((_text(m["content"]) for m in r["messages"] if m["role"] == "system"), "")
            sl = {int(k): v for k, v in r["step_labels"].items()}
            if len(asst) != len(tr["steps"]) or set(sl) != set(asst):
                dropped += 1; continue
            labs = [{-1: 1, 1: 0, 0: None}[sl[i]] for i in asst]
            fe = next((j + 1 for j, v in enumerate(labs) if v == 1), None)
            out.append(dict(source="agentprocessbench", subset=sub, group=f"apb/{sub}/{r['query_index']}",
                            trace_id=f"apb/{sub}/{r['query_index']}/{r['sample_index']}", trace=tr, forbidden=[],
                            first_err=fe, labels=labs))
    return out, {"apb_label_mismatch": dropped}


def _read_tar(p):
    return tarfile.open(fileobj=io.BytesIO(zstandard.ZstdDecompressor().stream_reader(open(p, "rb")).read()))


def ctb_trace(tf, agent):  # re-implements CodeTracer's step parsers (see gate_lengths.py); only these two align with labels
    files = [m for m in tf.getmembers() if m.isfile()]
    if agent == "SWE-agent":
        j = json.load(tf.extractfile([m for m in files if m.name.endswith(".traj")][0]))
        task = next((_text(h.get("content")) for h in j["history"] if h.get("role") == "user"), "")
        return {"task": task, "steps": [{"actor": "agent", "action": s.get("action", ""), "obs": s.get("observation", "")} for s in j["trajectory"]]}
    cand = [m for m in files if m.name.endswith(".traj.json")]
    if not cand:
        raise FileNotFoundError("no .traj.json (terminal-bench style artifact)")
    msgs = json.load(tf.extractfile(cand[0])).get("messages") or []
    task = next((_text(m.get("content")) for m in msgs if m.get("role") == "user"), "")
    steps = []
    for i, m in enumerate(msgs):  # step = assistant message containing a ```bash block
        if m.get("role") == "assistant" and isinstance(m.get("content"), str) and "```bash" in m["content"]:
            b = re.search(r"```bash\s*\n(.*?)\n?```", m["content"], re.DOTALL)
            obs = _text(msgs[i + 1].get("content")) if i + 1 < len(msgs) and msgs[i + 1].get("role") == "user" else ""
            steps.append({"actor": "agent", "action": b.group(1) if b else m["content"], "obs": obs})
    return {"task": task, "steps": steps}


def ctb_labels(r):  # -> (incorrect ids, unuseful ids), 1-based step ids
    inc, unu = set(), set()
    for st in r["incorrect_stages"]:
        inc |= {int(x) for x in st["incorrect_step_ids"]}
        unu |= {int(x) for x in st["unuseful_step_ids"]}
    return inc, unu


def ctb_gold(inc, unu, n):  # per-step labels aligned to rendered numbering 1..n, and first error
    assert all(1 <= i <= n for i in inc | unu), "label id outside step range"
    labs = [1 if i in inc else None if i in unu else 0 for i in range(1, n + 1)]
    return labs, (min(inc) if inc else None)


def load_ctb():
    m = pd.read_parquet(f"{D}/CodeTraceBench/bench_manifest.full.parquet")
    m = m[m.agent.isin(["mini-SWE-agent", "SWE-agent"])]
    out, dropped = [], collections.Counter()
    for _, r in m.iterrows():
        try:
            tr = ctb_trace(_read_tar(f"{D}/CodeTraceBench/{r.artifact_path}"), r.agent)
        except Exception:
            dropped["ctb_no_traj_json" if isinstance(__import__("sys").exc_info()[1], FileNotFoundError) else "ctb_parse_error"] += 1; continue
        n = len(tr["steps"])
        if n != r.step_count or n == 0:
            dropped["ctb_step_count_mismatch"] += 1; continue
        inc, unu = ctb_labels(r)
        if not all(1 <= i <= n for i in inc | unu):
            dropped["ctb_label_out_of_range"] += 1; continue
        labs, fe = ctb_gold(inc, unu, n)
        out.append(dict(source="codetracebench", subset=r.agent, group=f"ctb/{r.task_name}", trace_id=f"ctb/{r.traj_id}",
                        trace=tr, forbidden=[r.traj_id, r.task_slug], first_err=fe, labels=labs))
    return out, dict(dropped)


def load_wwp():
    # the `reasoning` field is NOT rendered: it is None on 0 of 311 gold steps vs 72% of other steps, and reads
    # "Repetitive loop: ..." on 46 gold steps and no other step, so it carries the label.
    out = []
    for p in sorted(glob.glob(f"{WWP}/*/*.json")):
        j = json.load(open(p))
        acts = [t for t in j["trajectory"] if t["kind"] == "action"]
        assert [t["step_number"] for t in acts] == list(range(1, len(acts) + 1))   # 1-based, consecutive
        g = j["ground_truth"]["step"]
        assert 1 <= g <= len(acts)
        steps = [{"actor": "agent", "action": "ACTION: " + _text(t["action"]), "obs": _text(t["observation"])} for t in acts]
        out.append(dict(source="who_and_when_pro", subset="alfworld", group=f"wwp/{j['id']}", trace_id=f"wwp/{j['id']}",
                        trace={"task": j["task"].get("query", ""), "steps": steps}, forbidden=[j["id"]], first_err=g, labels=None))
    return out, {}


def load_ww():
    out, dropped = [], 0
    for f in ["Algorithm-Generated", "Hand-Crafted"]:
        for i, r in pd.read_parquet(f"{D}/Who_and_When/{f}.parquet").iterrows():
            hist = list(r["history"]); ms = int(r["mistake_step"])
            if ms >= len(hist):   # Hand-Crafted has 3 rows whose mistake_step is past the end of history
                dropped += 1; continue
            steps = [{"actor": h.get("name") or h.get("role", "?"), "action": _text(h.get("content")), "obs": ""} for h in hist]
            rs = str(r["mistake_reason"])
            out.append(dict(source="who_and_when", subset=f, group=f"ww/{f}/{i}", trace_id=f"ww/{f}/{i}",
                            trace={"task": r["question"], "steps": steps}, forbidden=[rs] if len(rs) > 20 else [],
                            first_err=ms + 1, labels=None))   # mistake_step is 0-based into history; rendered numbering is 1-based
    return out, {"ww_mistake_step_out_of_range": dropped}


# ---------------- splits, cutting, rows
def split_groups(groups, rng):
    g = sorted(groups); rng.shuffle(g)
    a, b = round(.7 * len(g)), round(.8 * len(g))
    return {x: "train" if i < a else "val" if i < b else "test" for i, x in enumerate(g)}


def fit_trace(rec):
    """Render within MAX_STATE incl. <state> token and the largest first_error_step branch; cut middle steps if needed.
    Label-blind: uses only step count and text. -> (text, omit or None, full_tokens) or None if impossible."""
    steps, n = rec["trace"]["steps"], len(rec["trace"]["steps"])
    opts = [str(i) for i in range(1, n + 1)] + ["none"]
    if len(opts) > MAX_OPTIONS:
        return "options"
    budget = MAX_STATE - 1 - max(branch_len(p, opts) for p in FE)
    full = render(rec["trace"], rec["forbidden"]); ft = ntok(full)
    if ft <= budget:
        return full, None, ft
    if n < 4:
        return "uncuttable"
    lo, hi, best = 1, n - 3, None          # m = number of final steps kept; largest that fits (token count is monotone in m)
    while lo <= hi:
        mid = (lo + hi) // 2
        if ntok(render(rec["trace"], rec["forbidden"], (3, n - mid))) <= budget:
            best, lo = mid, mid + 1
        else:
            hi = mid - 1
    if best is None:
        return "uncuttable"
    om = (3, n - best)
    return render(rec["trace"], rec["forbidden"], om), om, ft


def make_rows(rec, split, text, omit, ft):
    n, tid = len(rec["trace"]["steps"]), rec["trace_id"]
    ood = rec["source"].startswith("who_and_when")
    cut = lambda k: omit is not None and omit[0] <= k <= omit[1]
    base = dict(source=rec["source"], subset=rec["subset"], group=rec["group"], trace_id=tid, n_steps=n, ood=ood,
                cut=omit is not None, omitted=list(omit) if omit else None, full_tokens=ft)
    rng = random.Random(f"0:{tid}")
    para = lambda: rng.randrange(3) if split == "train" else 0
    rows = []

    def add(qtype, qid, q, answer, cut_gold, p, extra=None):
        if cut_gold and split != "test":
            return
        rows.append({"state": text, "questions": {qid: {**q, "label": answer}},
                     "_meta": {**base, "id": f"{tid}/{qtype}{extra or ''}", "split": split, "qtype": qtype, "answer": answer,
                               "cut_gold": cut_gold, "paraphrase": p}})
    fe = rec["first_err"]
    p = para()
    opts = [str(i) for i in range(1, n + 1)] + ["none"]
    add("first_error_step", "first_error_step",
        {"type": "choice", "instructions": FE[p], "criteria": {o: None for o in opts}},
        "none" if fe is None else str(fe), fe is not None and cut(fe), p)
    labs = rec["labels"]
    if labs:
        pos = [k for k, v in enumerate(labs, 1) if v == 1]
        neg = [k for k, v in enumerate(labs, 1) if v == 0 and not cut(k)]       # negatives drawn from visible steps only
        pick = sorted(rng.sample(neg, min(len(neg), 3 * len(pos) if pos else 2)))
        for k in pos + pick:
            p = para()
            ans = labs[k - 1] == 1
            add("step_is_error", "step_is_error", {"type": "noul", "instructions": SE[p].format(k=k)}, ans, cut(k), p, f"/{k}")
    return rows


def main():
    recs, dropped = [], {}
    for fn in (load_apb, load_ctb, load_wwp, load_ww):
        r, d = fn(); recs += r; dropped.update(d)
    rng = random.Random(0)
    splits = {}
    for sub in ["bfcl", "gaia_dev", "hotpotqa", "tau2"]:          # APB: groups (subset, query_index), split within each subset
        splits.update(split_groups({r["group"] for r in recs if r["source"] == "agentprocessbench" and r["subset"] == sub}, rng))
    splits.update(split_groups({r["group"] for r in recs if r["source"] == "codetracebench"}, rng))
    splits.update({r["group"]: "test" for r in recs if r["source"].startswith("who_and_when")})   # OOD: test only
    rows = {"train": [], "val": [], "test": []}
    stat = collections.defaultdict(lambda: collections.defaultdict(list))
    for rec in recs:
        res = fit_trace(rec)
        if isinstance(res, str):
            dropped[f"{rec['source']}_{res}"] = dropped.get(f"{rec['source']}_{res}", 0) + 1; continue
        text, omit, ft = res
        sp = splits[rec["group"]]
        s = stat[rec["source"]]
        s["full_tokens"].append(ft); s["final_tokens"].append(1 + ntok(text)); s["cut"].append(omit is not None)
        n = len(rec["trace"]["steps"])
        s["cut_gold"].append(omit is not None and rec["first_err"] is not None and omit[0] <= rec["first_err"] <= omit[1])
        for row in make_rows(rec, sp, text, omit, ft):
            (q,) = row["questions"].values()
            assert kev_fits(row["state"], q["instructions"], list(q["criteria"]) if "criteria" in q else ["no", "yes"])
            rows[sp].append(row)
    # dedupe: drop val/test rows whose state text also occurs in train, and test rows whose state occurs in val
    tr_states = {r["state"] for r in rows["train"]}
    rows["val"], nv = [r for r in rows["val"] if r["state"] not in tr_states], len(rows["val"])
    rows["val"], nv = rows["val"], nv - len(rows["val"])
    va_states = {r["state"] for r in rows["val"]}
    nt0 = len(rows["test"])
    rows["test"] = [r for r in rows["test"] if r["state"] not in tr_states and r["state"] not in va_states]
    dropped["dedup_val_in_train"], dropped["dedup_test_in_train_or_val"] = nv, nt0 - len(rows["test"])
    print("dedupe removed rows: val", nv, "test", nt0 - len(rows["test"]))
    import os; os.makedirs(OUT, exist_ok=True)
    for sp, rs in rows.items():
        with open(f"{OUT}/{sp}.jsonl", "w") as f:
            for r in rs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    json.dump(splits, open(f"{OUT}/splits.json", "w"), indent=0, sort_keys=True)
    # ---- stats
    st = {"dropped": dropped, "rows": {}, "none_rate": {}, "step_is_error_positive_rate": {}, "tokens": {}, "cut": {}}
    cnt = collections.Counter(); nn = collections.defaultdict(lambda: [0, 0]); pr = collections.defaultdict(lambda: [0, 0])
    for sp, rs in rows.items():
        for r in rs:
            m = r["_meta"]; cnt[f"{sp}/{m['source']}/{m['qtype']}"] += 1
            if m["qtype"] == "first_error_step":
                nn[f"{sp}/{m['source']}"][0] += m["answer"] == "none"; nn[f"{sp}/{m['source']}"][1] += 1
            else:
                pr[f"{sp}/{m['source']}"][0] += m["answer"] is True; pr[f"{sp}/{m['source']}"][1] += 1
    st["rows"] = dict(sorted(cnt.items()))
    st["none_rate"] = {k: round(a / b, 3) for k, (a, b) in sorted(nn.items())}
    st["step_is_error_positive_rate"] = {k: round(a / b, 3) for k, (a, b) in sorted(pr.items())}
    for src, s in stat.items():
        q = lambda xs, f: int(pd.Series(xs).quantile(f))
        st["tokens"][src] = {"full_p50": q(s["full_tokens"], .5), "full_p90": q(s["full_tokens"], .9),
                             "final_p50": q(s["final_tokens"], .5), "final_p90": q(s["final_tokens"], .9), "n_traces": len(s["cut"])}
        st["cut"][src] = {"cut_rate": round(sum(s["cut"]) / len(s["cut"]), 4), "n_cut": sum(s["cut"]),
                          "first_error_in_cut_region": sum(s["cut_gold"])}
    json.dump(st, open(f"{OUT}/stats.json", "w"), indent=1)
    print(json.dumps(st, indent=1))


# ---------------- self-check
def check():
    # CTB gold mapping: incorrect -> error, unuseful -> excluded, others -> not error; first error = min incorrect id
    labs, fe = ctb_gold({3, 5}, {2}, 6)
    assert labs == [0, None, 1, 0, 1, 0] and fe == 3
    assert ctb_gold(set(), {1}, 2) == ([None, 0], None)
    # APB mapping with a mid-trace system+user pair (bfcl multi-turn): step i = i-th assistant message
    msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": "q"}, {"role": "assistant", "content": "a1"},
            {"role": "tool", "content": "o1"}, {"role": "assistant", "content": "a2"}, {"role": "user", "content": "q2"},
            {"role": "assistant", "content": "a3"}]
    tr = steps_from_messages(msgs); asst = [i for i, m in enumerate(msgs) if m["role"] == "assistant"]
    sl = {2: 1, 4: -1, 6: 0}
    labs = [{-1: 1, 1: 0, 0: None}[sl[i]] for i in asst]
    assert len(tr["steps"]) == 3 and labs == [0, 1, None] and tr["steps"][1]["action"] == "a2"
    # cut keeps numbering, steps 1-2, tail; label-blind
    big = {"task": "t", "steps": [{"actor": "a", "action": "x " * 150, "obs": "y " * 100} for _ in range(120)]}
    rec = dict(trace=big, forbidden=[])
    text, om, ft = fit_trace(rec)
    assert om and om[0] == 3 and f"[... steps 3\u2013{om[1]} omitted ...]" in text and f"[{om[1] + 1}]" in text and "[2]" in text and f"[{om[1]}]" not in text
    assert 1 + ntok(text) + max(branch_len(p, [str(i) for i in range(1, 121)] + ["none"]) for p in FE) <= MAX_STATE
    # leak check
    try:
        render({"task": "job_078", "steps": []}, forbidden=["job_078"]); raise SystemExit("leak check did not fire")
    except AssertionError:
        pass
    # output checks (when rows exist)
    import os
    if os.path.exists(f"{OUT}/splits.json"):
        splits = json.load(open(f"{OUT}/splits.json")); seen = {}
        for sp in ["train", "val", "test"]:
            for l in open(f"{OUT}/{sp}.jsonl"):
                r = json.loads(l); m = r["_meta"]
                assert splits[m["group"]] == sp, "row split != splits.json"
                assert seen.setdefault(m["group"], sp) == sp, "group in two splits"
                if not m["ood"]: assert sp == splits[m["group"]]
                if m["ood"]: assert sp == "test"
                (qid, q), = r["questions"].items()
                if q["type"] == "choice":
                    assert q["label"] in q["criteria"] and (q["label"] == "none" or 1 <= int(q["label"]) <= m["n_steps"])
                    assert len(q["criteria"]) == m["n_steps"] + 1 <= MAX_OPTIONS
                assert not m["cut_gold"] or sp == "test"
                assert ("[... steps" in r["state"]) == m["cut"]
                for f in (m["trace_id"].split("/", 1)[1],):   # record-specific label-bearing ids must not be in the state
                    if m["source"] in ("codetracebench", "who_and_when_pro"):
                        assert f not in r["state"], "label-bearing id leaked"
        st = {sp: {json.loads(l)["state"] for l in open(f"{OUT}/{sp}.jsonl")} for sp in ["train", "val", "test"]}
        assert not (st["train"] & st["val"] or st["train"] & st["test"] or st["val"] & st["test"]), "state text shared across splits"
    print("build_rows.py self-check ok")


if __name__ == "__main__":
    check() if "--check" in sys.argv else main()
