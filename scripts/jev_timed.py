"""Jev calls with the saved-run protocol (scripts/jev_judge.py: one request per trace state, <=25 questions per request, same question text and model),
plus wall-clock latency per request. Never touches local/preds/jev_test*.jsonl.
python scripts/jev_timed.py ROWS TAG [--limit-traces N] [--workers 1] [--exclude wwp2_test] [--in-domain]
  ROWS  = local/rows/ROWS.jsonl ; output local/preds/jev_TAG.jsonl (resumable) + jev_TAG.usage.jsonl (tokens, latency_s, workers)
  States are shuffled with seed 0, so --limit-traces N is a random sample. --workers 1 = sequential (clean latency)."""
import argparse, json, os, random, sys, time, threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import requests
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from jev_judge import ROOT, RATE, CHUNK, key, api_question, post

ap = argparse.ArgumentParser(); ap.add_argument("rows"); ap.add_argument("tag"); ap.add_argument("--limit-traces", type=int); ap.add_argument("--workers", type=int, default=1)
ap.add_argument("--exclude"); ap.add_argument("--in-domain", action="store_true"); ap.add_argument("--model", default="jev-1.16.0"); a = ap.parse_args()
assert not a.tag.startswith("test"), "never write into jev_test*"
rows = [json.loads(l) for l in open(f"{ROOT}/local/rows/{a.rows}.jsonl", encoding="utf8")]
if a.in_domain: rows = [r for r in rows if not r["_meta"]["ood"]]
if a.exclude: ex = {x["trace_id"] for x in json.load(open(f"{ROOT}/local/rows/wwp2_exclude.json"))[a.exclude]}; rows = [r for r in rows if r["_meta"]["trace_id"] not in ex]
out_p = f"{ROOT}/local/preds/jev_{a.tag}.jsonl"; use_p = out_p.replace(".jsonl", ".usage.jsonl")
done = {json.loads(l)["id"] for l in open(out_p)} if os.path.exists(out_p) else set()
by_state = defaultdict(list)
for r in rows: by_state[r["state"]].append(r)
states = list(by_state); random.Random(0).shuffle(states); states = states[: a.limit_traces]
states = [st for st in states if any(r["_meta"]["id"] not in done for r in by_state[st])]
print(f"{len(states)} traces to call, ~{sum(len(s) for s in states) / 4:,.0f} input tokens (chars/4), est ${sum(len(s) for s in states) / 4 * RATE:.4f}", flush=True)
K, lock, tot = key(), threading.Lock(), {"tok": 0, "n": 0, "err": 0}

def one(st):
    s = requests.Session(); rs_all = by_state[st]
    for i in range(0, len(rs_all), CHUNK):
        rs = rs_all[i:i + CHUNK]; qs = {f"q{j}": api_question(next(iter(r["questions"].values()))) for j, r in enumerate(rs)}
        assert all("label" not in q for q in qs.values())
        t0 = time.perf_counter()
        try: resp = post(s, K, {"model": a.model, "state": st, "questions": qs})
        except RuntimeError as e:
            with lock: tot["err"] += 1
            print("ERROR", rs[0]["_meta"]["trace_id"], e, file=sys.stderr); return
        lat = time.perf_counter() - t0; u = resp["usage"]
        with lock:
            with open(out_p, "a") as f:
                for j, r in enumerate(rs):
                    ans = resp["answers"][f"q{j}"]
                    f.write(json.dumps({"id": r["_meta"]["id"], "probs": ans["probabilities"]} if r["_meta"]["qtype"] == "first_error_step" else {"id": r["_meta"]["id"], "p_true": ans["noul"]}) + "\n")
            with open(use_p, "a") as f:
                f.write(json.dumps({"trace": rs[0]["_meta"]["trace_id"], "nq": len(rs), "chunk": i // CHUNK, "model": resp["model"], "latency_s": lat, "workers": a.workers, "state_chars": len(st), **u}) + "\n")
            tot["tok"] += u["input_tokens"]; tot["n"] += 1
            if tot["n"] % 25 == 0: print(f"{tot['n']} requests, tokens {tot['tok']}", flush=True)

T0 = time.time()
with ThreadPoolExecutor(a.workers) as ex: list(ex.map(one, states))
print(f"done: {tot['n']} requests, {tot['err']} errors, input tokens {tot['tok']}, std-rate ${tot['tok'] * RATE:.4f}, wall {time.time() - T0:.0f}s", flush=True)
