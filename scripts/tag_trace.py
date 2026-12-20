"""Tag one agent trace: python tag_trace.py trace.json [--model ft|frozen] [--format auto|normalized|messages|whowhen] | --selfcheck   (WSL venv, GPU)
Models: ft (default) = Kev-0.8B + LoRA fine-tune of its first 12 layers, heads refit on its features (artifacts/tagger_ft/); frozen = the frozen Kev-0.8B tagger (artifacts/tagger/).
Formats (via render.py): normalized {"task", "steps": [{"actor","action","obs"}]}; messages (OpenAI-style list, or {"messages": [...]}; each assistant turn = one step);
whowhen {"question", "history": [{"name"/"role","content"}]}.
Prints {"has_error", "first_error_step", "first_error_dist", "step_error_probs", "n_steps"} (+ "flag", P(run failed), when the artifact has the Flag stack, the default ft model: pass --source for the CodeTraceBench input; without it the trace is treated as not CodeTraceBench). With --source S [--coverage 0.8|0.9] also candidate_steps, candidate_coverage,
candidate_source (+ candidate_note for who_and_when*): LAC conformal sets, per-source thresholds from the model's conformal.json. The ft model has no out-of-domain sets (candidate_note says so;
use --model frozen). Long traces: oldest tokens beyond 8192 are dropped (as in cache_feats.py)."""
import os, sys, json, pickle, argparse
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tagger as TG, cache_feats as CF
from render import render, steps_from_messages, _text

FT_DIR = os.path.join(TG.ROOT, "artifacts", "tagger_ft"); DEFAULT_MODEL = "ft"   # ft: not worse than frozen on any test set (results/ft_ship_v2.md; v3 results/ft_ship_v3.md)


def to_trace(j, fmt="auto"):
    if fmt == "auto":
        fmt = "whowhen" if isinstance(j, dict) and "history" in j else "normalized" if isinstance(j, dict) and "steps" in j else "messages"
    if fmt == "normalized": return {"task": j.get("task", ""), "steps": [{"actor": s.get("actor", "agent"), "action": s.get("action", ""), "obs": s.get("obs", "")} for s in j["steps"]]}
    if fmt == "whowhen":
        return {"task": j.get("question", ""), "steps": [{"actor": h.get("name") or h.get("role", "?"), "action": _text(h.get("content")), "obs": ""} for h in j["history"]]}
    return steps_from_messages(j["messages"] if isinstance(j, dict) else j)


def load_model(name):
    """-> (art, feat): feat(state) -> (ks, H [n_steps, d] float32 layer-12 step vectors)."""
    if name == "ft":
        import ft_backbone as FB
        art = TG.load(FT_DIR)
        if art["config"].get("conv") == "fla_triton": import fla_conv; fla_conv.patch()   # match the conv path the adapter was trained with
        tok, plm = FB.load(f"{FT_DIR}/lora.pt")
        def feat(state): ks, X = FB.featurize(plm, tok, state, art["config"]["max_tokens"]); return ks, X.astype(np.float32)
        return art, feat
    from kev.checkpoint import Checkpoint, LoadOptions
    torch.backends.cuda.enable_flash_sdp(True); torch.backends.cuda.enable_mem_efficient_sdp(True)
    art = TG.load(); tok, model = Checkpoint(CF.RUN).load("cuda", LoadOptions(dtype=torch.bfloat16)); lm = model.lm.eval(); li = CF.LAYERS.index(art["config"]["layer"])
    def feat(state): ks, X, _, _ = CF.featurize(lm, tok, state); return ks, X[li].astype(np.float32)
    return art, feat


def tag_state(art, feat, state, gate_off=False, source=None):
    ks, H = feat(state)
    return TG.apply(art, state, ks, H, gate_off, source)


SOURCES = ("agentprocessbench", "codetracebench", "who_and_when", "who_and_when_pro")


def load_conformal(art): return json.load(open(f"{art['dir']}/conformal.json", encoding="utf8"))


def candidates(o, conf, source, coverage):
    """LAC set: options with p >= 1 - qhat (per-source threshold from the model's conformal.json); top-1 if empty.
    o must come from TG.apply with gate_off=True for OOD sources (steps only), else gate on (adds 'none')."""
    s = conf["sources"][source]; q = s["thresholds"][str(coverage)]["qhat"]
    p = {str(k): float(v) for k, v in zip(o["ks"], o["dist"])}
    if s["domain"] == "in_domain": p["none"] = 1 - o["gate"]
    p = {x: max(v, 1e-6) for x, v in p.items()}; z = sum(p.values()); p = {x: v / z for x, v in p.items()}
    cs = {x for x, v in p.items() if v >= 1 - q} or {max(p, key=p.get)}
    return sorted(cs, key=lambda x: (x == "none", int(x) if x != "none" else 0)), p, q


def result(o, n):
    dist = {str(k): float(v) for k, v in zip(o["ks"], o["dist"])}; dist["none"] = 1 - o["gate"]; top = max(dist, key=dist.get)
    return {"has_error": o["gate"], "first_error_step": None if top == "none" else int(top), "first_error_dist": dist,
            "step_error_probs": [float(p) for p in o["step_probs"]], "n_steps": n, **({"flag": o["flag"]} if "flag" in o else {})}


def tag_full(art, feat, state, n, source=None, coverage=0.8):
    """result() plus candidate fields when source is given (one backbone pass; OOD sets re-apply the heads with the gate off)."""
    ks, H = feat(state); o = TG.apply(art, state, ks, H, source=source); r = result(o, n)
    if "flag" in o and not source: r["flag_note"] = "no --source given: Flag treats this trace as not CodeTraceBench (the stack has a CodeTraceBench input)"
    if source:
        conf = load_conformal(art); s = conf["sources"][source]; ood = s["domain"] == "ood"
        if s["thresholds"] is None: r["candidate_note"] = f"No candidate sets for this source with the {os.path.basename(art['dir'])} model ({s['note']})."; return r
        cs, _, _ = candidates(TG.apply(art, state, ks, H, gate_off=True, source=source) if ood else o, conf, source, coverage)
        r.update(candidate_steps=[x if x == "none" else int(x) for x in cs], candidate_coverage=coverage, candidate_source=source)
        if ood: r["candidate_note"] = "Out-of-domain source: sets are large (median 5-12 steps) and low in usefulness; 'none' is never offered."
    return r


def selfcheck(art, feat, name):
    """2 val traces (one per in-domain source): live backbone vs cached val features through the same artefact; then the CLI path on a tiny synthetic trace."""
    c = CF.load_rows("val")
    if name == "ft": cached = pickle.load(open(f"{CF.ROOT}/local/feats/val_ft.pkl", "rb"))["traces"]; cache = lambda t: (cached[t][0], cached[t][1].astype(np.float32))
    else:
        cached = pickle.load(open(f"{CF.ROOT}/local/feats/val.pkl", "rb"))["traces"]; li = CF.LAYERS.index(12); cache = lambda t: (cached[t]["ks"], cached[t]["X"][li].astype(np.float32))
    for src in ("agentprocessbench", "codetracebench"):
        t = next(k for k, v in c.items() if v["source"] == src); st = c[t]["state"]
        live = tag_state(art, feat, st, source=src); ks, H = cache(t); ref = TG.apply(art, st, ks, H, source=src)
        assert live["ks"] == ref["ks"], (live["ks"], ref["ks"])
        d = max(abs(live["gate"] - ref["gate"]), np.abs(live["dist"] - ref["dist"]).max(), np.abs(live["step_probs"] - ref["step_probs"]).max(), abs(live.get("flag", 0) - ref.get("flag", 0)), abs(live.get("flag_has_error", 0) - ref.get("flag_has_error", 0)))
        print(f"selfcheck[{name}] {t}: n_steps={len(ref['ks'])} gate live {live['gate']:.4f} cached {ref['gate']:.4f}" + (f"; flag live {live['flag']:.4f} cached {ref['flag']:.4f}" if "flag" in ref else "") + f"; max abs diff {d:.4f}"); assert d < 0.02
        conf = load_conformal(art)
        for cov in (0.8, 0.9):
            sl, pl, q = candidates(live, conf, src, cov); sr, pr, _ = candidates(ref, conf, src, cov)
            assert sl == sr, (src, cov, sl, sr, {x: round(v, 4) for x, v in pl.items()}, {x: round(v, 4) for x, v in pr.items()})
            top = max(pr, key=pr.get); assert sr and (pr[top] < 1 - q or top in sr)  # top-1 is in the set whenever p >= threshold; set is never empty
            print(f"selfcheck[{name}] {src} cov {cov}: set {sr} (live == cached), qhat {q:.4f}, top-1 {top} p {pr[top]:.3f}")
    j = [{"role": "user", "content": "list files"}, {"role": "assistant", "content": "ls"}, {"role": "tool", "content": "a.py"}, {"role": "assistant", "content": "done"}]
    st = render(to_trace(j)); r = tag_full(art, feat, st, 2); assert ("flag" in r) == bool(art.get("flag")) and (not art.get("flag") or 0 <= r["flag"] <= 1); assert r["n_steps"] == 2 and len(r["step_error_probs"]) == 2 and abs(sum(r["first_error_dist"].values()) - 1) < 1e-6
    assert "candidate_steps" not in r
    for src in SOURCES:
        rc = tag_full(art, feat, st, 2, src, 0.9); extra = {k: v for k, v in rc.items() if not k.startswith("candidate_")}
        if load_conformal(art)["sources"][src]["thresholds"] is None: assert "candidate_steps" not in rc and "candidate_note" in rc and name == "ft"   # ft: no OOD sets
        else:
            assert rc["candidate_steps"] and set(map(str, rc["candidate_steps"])) <= {"1", "2", "none"}
            assert ("none" in rc["candidate_steps"]) <= (not src.startswith("who")) and ("candidate_note" in rc) == src.startswith("who")
        strip = lambda d: {k: v for k, v in d.items() if k not in ("flag", "flag_note")}; assert strip(extra) == strip(r)   # flag itself may differ: a given source sets the CodeTraceBench input
    print(f"selfcheck[{name}] ok")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("trace", nargs="?"); ap.add_argument("--format", default="auto"); ap.add_argument("--selfcheck", action="store_true")
    ap.add_argument("--model", choices=("frozen", "ft"), default=DEFAULT_MODEL, help="ft = LoRA fine-tuned Kev-0.8B + refit heads (default); frozen = frozen Kev-0.8B tagger")
    ap.add_argument("--source", choices=SOURCES, help="trace family; adds candidate_steps (conformal sets). Sets are calibrated per source and need it; without it they are omitted")
    ap.add_argument("--coverage", type=float, choices=(0.8, 0.9), default=0.8, help="target coverage of the candidate set (with --source)"); a = ap.parse_args()
    art, feat = load_model(a.model)
    if a.selfcheck: selfcheck(art, feat, a.model); sys.exit()
    if not a.trace: ap.error("trace file required (or --selfcheck)")
    tr = to_trace(json.load(open(a.trace, encoding="utf8")), a.format)
    if not tr["steps"]: sys.exit("no steps found in trace")
    print(json.dumps(tag_full(art, feat, render(tr), len(tr["steps"]), a.source, a.coverage), indent=1))
