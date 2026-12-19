"""Cache frozen Kev-0.8B per-step hidden-state means (one forward pass per trace, no training).
python cache_feats.py val|train [--per-source-train 200]   -> local/feats/{split}.pkl
Model: jaredpalmer/kev-0.8b backbone (Qwen3.5-0.8B-Base + Kev LoRA), run on the raw rendered state text (no Kev packing/heads).
Per trace: X [n_layers, n_steps, d] fp16 = mean over the step's token hidden states; layers listed in LAYERS (hidden_states idx, 24 = final normed)."""
import os, re, sys, json, time, pickle, random, argparse, collections
import numpy as np, torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUN, MAXTOK = "jaredpalmer/kev-0.8b", 8192
LAYERS = [12, 16, 19, 20, 21, 22, 23, 24]
STEP = re.compile(r"^\[(\d+)\] ([^\n:]{1,80}?): ?(.*)$")


def step_spans(state):
    """-> [(k, char_start, char_end)] using the same header rule as baselines.parse_steps (numbers strictly increase)."""
    spans, last, pos, open_ = [], 0, 0, None
    for line in state.split("\n"):
        m = STEP.match(line)
        if m and int(m[1]) > last:
            if open_: spans.append((*open_, pos))
            open_ = (int(m[1]), pos); last = int(m[1])
        elif open_ and line.startswith("[... steps"):
            spans.append((*open_, pos)); open_ = None
        pos += len(line) + 1
    if open_: spans.append((*open_, len(state)))
    return spans


def self_check():
    s = "TASK: x\n\n[1] a: do\n    -> obs\n[2] b: go\nmore\n[... steps 3-4 omitted]\n[5] a: end\n"
    sp = step_spans(s)
    assert [k for k, _, _ in sp] == [1, 2, 5], sp
    assert s[sp[0][1]:sp[0][2]].startswith("[1] a") and "[2]" not in s[sp[0][1]:sp[0][2]] and "omitted" not in s[sp[1][1]:sp[1][2]]
    from baselines import parse_steps
    assert sorted(parse_steps(s)) == [k for k, _, _ in sp]


def load_rows(split):
    traces = collections.OrderedDict()
    for l in open(f"{ROOT}/local/rows/{split}.jsonl"):
        r = json.loads(l); m = r["_meta"]; q = next(iter(r["questions"].values()))
        t = traces.setdefault(m["trace_id"], {"state": r["state"], "source": m["source"], "group": m["group"], "n_steps": m["n_steps"], "se": {}, "fe": None})
        if m["qtype"] == "step_is_error": t["se"][int(m["id"].rsplit("/", 1)[1])] = bool(q["label"])
        else: t["fe"] = q["label"]
    return traces


@torch.no_grad()
def featurize(lm, tok, state):
    spans = step_spans(state)
    enc = tok(state, return_offsets_mapping=True, add_special_tokens=False)
    ids, off = enc["input_ids"], np.array(enc["offset_mapping"])
    cut = 0
    if len(ids) > MAXTOK:   # drop oldest tokens; steps starting before the cut are dropped
        cut = len(ids) - MAXTOK; ids, off = ids[cut:], off[cut:]
        spans = [s for s in spans if s[1] >= off[0][0]]
    hs = lm(input_ids=torch.tensor([ids], device="cuda"), output_hidden_states=True).hidden_states
    cs = [torch.cat([torch.zeros(1, hs[0].shape[-1], device="cuda"), h[0].float().cumsum(0)]) for h in (hs[i] for i in LAYERS)]
    ks, X = [], []
    for k, a, b in spans:
        i, j = np.searchsorted(off[:, 0], a, "left"), np.searchsorted(off[:, 0], b, "left")   # tokens starting inside [a,b)
        if j <= i: continue
        ks.append(k); X.append(torch.stack([(c[j] - c[i]) / (j - i) for c in cs]).half().cpu().numpy())
    return ks, np.stack(X, 1), len(ids), cut   # X: [n_layers, n_steps, d]


if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    self_check()
    ap = argparse.ArgumentParser(); ap.add_argument("split"); ap.add_argument("--per-source-train", type=int, default=200); ap.add_argument("--all", action="store_true")
    a = ap.parse_args()
    assert a.split in ("val", "train", "test")   # test only for the one-shot final run
    traces = load_rows(a.split)
    reuse = {}
    if a.split == "train" and a.all:   # every train trace; reuse already-cached ones
        reuse = pickle.load(open(f"{ROOT}/local/feats/train400.pkl", "rb"))["traces"]
        traces = collections.OrderedDict((k, v) for k, v in traces.items() if k not in reuse)
    elif a.split == "train":   # stratified: half error / half clean per source
        rng = random.Random(0); keep = {}
        for src in {t["source"] for t in traces.values()}:
            for err in (True, False):
                pool = [k for k, t in traces.items() if t["source"] == src and (t["fe"] != "none") == err]
                rng.shuffle(pool); keep.update({k: traces[k] for k in pool[: a.per_source_train // 2]})
        traces = keep
    from kev.checkpoint import Checkpoint, LoadOptions
    torch.backends.cuda.enable_flash_sdp(True); torch.backends.cuda.enable_mem_efficient_sdp(True)
    tok, model = Checkpoint(RUN).load("cuda", LoadOptions(dtype=torch.bfloat16)); lm = model.lm.eval()
    out, t0, ncut = dict(reuse), time.time(), 0
    torch.cuda.reset_peak_memory_stats()
    for n, (tid, t) in enumerate(traces.items()):
        ks, X, ntok, cut = featurize(lm, tok, t["state"]); ncut += cut > 0
        out[tid] = {"ks": ks, "X": X, "se": t["se"], "fe": t["fe"], "source": t["source"], "group": t["group"], "ntok": ntok, "cut_tokens": cut}
        if n % 25 == 0: print(f"{a.split} {n}/{len(traces)} {time.time()-t0:.0f}s", flush=True)
    dt = time.time() - t0
    os.makedirs(f"{ROOT}/local/feats", exist_ok=True)
    with open(f"{ROOT}/local/feats/{a.split}.pkl", "wb") as f: pickle.dump({"layers": LAYERS, "traces": out}, f)
    sz = os.path.getsize(f"{ROOT}/local/feats/{a.split}.pkl") / 2**20
    print(f"DONE {a.split}: {len(out)} traces ({len(traces)} new), {dt:.0f}s ({dt/max(len(traces),1):.2f} s/new trace), peak_vram_GB={torch.cuda.max_memory_allocated()/2**30:.2f}, "
          f"size_MB={sz:.0f}, traces_cut={ncut}, steps_total={sum(len(o['ks']) for o in out.values())}", flush=True)
