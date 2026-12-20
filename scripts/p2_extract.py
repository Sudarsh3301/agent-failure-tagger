"""P2 extraction: fine-tuned backbone (ft_full_s0, tag last, cap 8192, fla conv) features for wwp2_train (minus old-test task leaks) + wwp2_dev. Same pooling as ft_refit.py.
python p2_extract.py [--limit N] [--out PATH]"""
import os, sys, json, time, pickle, argparse, random
import numpy as np, torch, torch.nn as nn
ap = argparse.ArgumentParser(); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--out", default="~/afm/runs/ft_full_s0/feats_last_cap8192_wwp2.pkl")
ap.add_argument("--test", action="store_true", help="extract wwp2_test minus local/rows/wwp2_exclude.json[wwp2_test] instead of wwp2_train+wwp2_dev"); A = ap.parse_args()
D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, D); ROOT = os.path.dirname(D); CK = os.path.expanduser("~/afm/runs/ft_full_s0"); OUT = os.path.expanduser(A.out); CAP = 8192
from cache_feats import step_spans
import fla_conv; fla_conv.patch()
from kev.checkpoint import Checkpoint, LoadOptions
from peft import LoraConfig, get_peft_model
task = lambda s: " ".join(s[:(s.find("\n[1]") if "\n[1]" in s else len(s))].split())
rows = lambda s: [json.loads(l) for l in open(f"{ROOT}/local/rows/{s}.jsonl", encoding="utf8")]
leak = {task(r["state"]) for r in rows("test") if r["_meta"]["source"] == "who_and_when_pro" and r["_meta"]["qtype"] == "first_error_step"}
states = {}; nleak = 0
if A.test:
    excl = {x["trace_id"] for x in json.load(open(f"{ROOT}/local/rows/wwp2_exclude.json"))["wwp2_test"]}
    for r in rows("wwp2_test"):
        if r["_meta"]["trace_id"] in excl: nleak += 1; continue   # nleak = excluded duplicates here
        states[r["_meta"]["trace_id"]] = r["state"]
else:
  for s in ("wwp2_train", "wwp2_dev"):
    for r in rows(s):
        if s == "wwp2_train" and task(r["state"]) in leak: nleak += 1; continue
        states[r["_meta"]["trace_id"]] = r["state"]
print("leaked train traces dropped:", nleak, "kept:", len(states), flush=True)
ids = sorted(states)
if A.limit: ids = random.Random(0).sample(ids, A.limit)
tok, model = Checkpoint("jaredpalmer/kev-0.8b").load("cuda", LoadOptions(dtype=torch.bfloat16)); lm = model.lm
lm.layers = nn.ModuleList(list(lm.layers)[:12]); lm.config.num_hidden_layers = 12; lm.config.layer_types = lm.config.layer_types[:12]; lm.norm = nn.Identity()
for p in lm.parameters(): p.requires_grad_(False)
plm = get_peft_model(lm, LoraConfig(r=16, lora_alpha=32, lora_dropout=.05, target_modules=["in_proj_qkv", "in_proj_z", "out_proj", "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
miss = plm.load_state_dict(torch.load(f"{CK}/last/lora.pt"), strict=False); assert not [k for k in miss.missing_keys if "lora_" in k] and not miss.unexpected_keys, miss
plm.eval()
@torch.no_grad()
def pooled(state, cap):
    spans = step_spans(state); enc = tok(state, return_offsets_mapping=True, add_special_tokens=False); ids_, off = enc["input_ids"], np.array(enc["offset_mapping"])
    if len(ids_) > cap: c = len(ids_) - cap; ids_, off = ids_[c:], off[c:]; spans = [s for s in spans if s[1] >= off[0][0]]
    h = plm(input_ids=torch.tensor([ids_], device="cuda"), use_cache=False).last_hidden_state[0].float(); ks, V = [], []
    for k, s0, s1 in spans:
        i, j = np.searchsorted(off[:, 0], s0, "left"), np.searchsorted(off[:, 0], s1, "left")
        if j > i: ks.append(k); V.append(h[i:j].mean(0))
    return ks, torch.stack(V).half().cpu().numpy()
feats = pickle.load(open(OUT + ".part", "rb")) if os.path.exists(OUT + ".part") else {}
t0 = time.time(); todo = [t for t in ids if t not in feats]
for n, t in enumerate(todo):
    feats[t] = pooled(states[t], CAP)
    if n % 100 == 0: print(f"{n}/{len(todo)} {time.time()-t0:.0f}s", flush=True)
    if n % 400 == 399: pickle.dump(feats, open(OUT + ".part", "wb"))
secs = time.time() - t0; print(f"DONE {len(todo)} traces {secs:.0f}s = {secs/max(len(todo),1):.3f}s/trace, leak_dropped={nleak}", flush=True)
pickle.dump({"feats": feats, "secs": secs, "n": len(todo), "leak_dropped": nleak}, open(OUT, "wb"))
if os.path.exists(OUT + ".part"): os.remove(OUT + ".part")
