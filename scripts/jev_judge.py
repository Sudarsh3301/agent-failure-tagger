"""Jev (TypeSafe System One) baseline: one request per trace state, all its questions together.
python scripts/jev_judge.py SPLIT [--limit-traces N] [--model jev-1.16.0]
Writes local/preds/jev_SPLIT.jsonl (resumable) and local/preds/jev_SPLIT.usage.jsonl. Key is read from .env (var `jev`)."""
import argparse, json, os, sys, time
from collections import defaultdict
import requests

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
URL = "https://api.typesafe.ai/v1/systemone"
RATE = 0.042 / 1e6          # $/input token, standard rate (conservative; jev-1.16.0 is half price until 2026-12-31)
HARD_STOP = 4.00
CHUNK = 25                  # questions per request


def key():
    for l in open(os.path.join(ROOT, ".env"), encoding="utf8"):
        if l.split("=", 1)[0].strip() == "jev":
            return l.split("=", 1)[1].strip().strip("\"'")
    sys.exit("no jev var in .env")


def api_question(q):
    """Strip the label; choice options need a description string."""
    if q["type"] == "choice":
        crit = {o: ("No step is an error" if o == "none" else f"Step {o} is the first error step") for o in q["criteria"]}
        return {"type": "choice", "instructions": q["instructions"], "criteria": crit}
    return {"type": "noul", "instructions": q["instructions"]}


def post(s, k, body, tries=6):
    for i in range(tries):
        try:
            r = s.post(URL, json=body, headers={"Authorization": f"Bearer {k}"}, timeout=180)
        except requests.RequestException as e:
            err = type(e).__name__
        else:
            if r.status_code == 200:
                return r.json()
            err = f"HTTP {r.status_code} {r.text[:300]}"
            if r.status_code not in (429, 500, 502, 503, 529):
                raise RuntimeError(err)
        print("retry", i, err, file=sys.stderr); time.sleep(2 ** i)
    raise RuntimeError("gave up: " + err)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("split"); ap.add_argument("--limit-traces", type=int); ap.add_argument("--model", default="jev-1.16.0")
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(f"{ROOT}/local/rows/{a.split}.jsonl", encoding="utf8")]
    out_p = f"{ROOT}/local/preds/jev_{a.split}.jsonl"
    done = {json.loads(l)["id"] for l in open(out_p)} if os.path.exists(out_p) else set()
    by_state = defaultdict(list)
    for r in rows:
        if r["_meta"]["id"] not in done:
            by_state[r["state"]].append(r)
    states = list(by_state)[: a.limit_traces]
    reqs = [(st, by_state[st][i:i + CHUNK]) for st in states for i in range(0, len(by_state[st]), CHUNK)]
    est = sum(len(st) / 4 for st, _ in reqs) * RATE
    print(f"{len(reqs)} requests, ~{sum(len(st) for st, _ in reqs) / 4:,.0f} input tokens, est ${est:.3f}")
    k, s, spent, toks = key(), requests.Session(), 0.0, 0
    for n, (st, rs) in enumerate(reqs):
        if spent + len(st) / 4 * RATE > HARD_STOP:
            sys.exit(f"hard stop: spend ${spent:.3f}")
        qs = {f"q{i}": api_question(next(iter(r["questions"].values()))) for i, r in enumerate(rs)}
        assert all("label" not in q and "_meta" not in q for q in qs.values())
        body = {"model": a.model, "state": st, "questions": qs}
        try:
            resp = post(s, k, body)
        except RuntimeError as e:
            print(f"ERROR request {n} ({rs[0]['_meta']['trace_id']}): {e}", file=sys.stderr); continue
        u = resp["usage"]; spent += u["input_tokens"] * RATE; toks += u["input_tokens"]
        with open(out_p, "a") as f:
            for i, r in enumerate(rs):
                ans, qt = resp["answers"][f"q{i}"], r["_meta"]["qtype"]
                if qt == "first_error_step":
                    p = ans["probabilities"]; assert abs(sum(p.values()) - 1) < 0.02, p
                    f.write(json.dumps({"id": r["_meta"]["id"], "probs": p}) + "\n")
                else:
                    f.write(json.dumps({"id": r["_meta"]["id"], "p_true": ans["noul"]}) + "\n")
        with open(out_p.replace(".jsonl", ".usage.jsonl"), "a") as f:
            f.write(json.dumps({"trace": rs[0]["_meta"]["trace_id"], "nq": len(rs), "model": resp["model"], **u}) + "\n")
        if n % 20 == 0:
            print(f"{n + 1}/{len(reqs)} model={resp['model']} tokens={toks} spent=${spent:.4f}", flush=True)
    print(f"done: tokens={toks} spent(std rate)=${spent:.4f} model={resp['model']}")


if __name__ == "__main__":
    main()
