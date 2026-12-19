"""Step 1: fit the frozen final model F (probe_final PF config; train + OOD dev-half traces x7, as probe_p2 V3) and save artifacts/tagger/.
python final_fit.py"""
import os, sys, json, joblib, sklearn
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import probe_final as PF, tagger as TG, render as R
ROOT, REPS = PF.ROOT, 7
split = json.load(open(f"{ROOT}/local/rows/ood_split.json"))
layers, Ttr = PF.ld("train")["layers"], PF.ld("train")["traces"]
rt, rv, rtr = PF.rows_of("test"), PF.rows_of("val"), PF.rows_of("train")
states = {}
for r in rt + rv + rtr: states.setdefault(r["_meta"]["trace_id"], r["state"])
Tall = PF.ld("test")["traces"]
okt = sorted({r["_meta"]["trace_id"] for r in rt if split.get(r["_meta"]["trace_id"]) == "dev" and r["_meta"]["qtype"] == "first_error_step"
              and r["_meta"]["answer"] != "none" and not r["_meta"]["cut_gold"]})
assert len(Ttr) == 1322 and not set(okt) & set(Ttr)
T = dict(Ttr)
for t in okt:
    T[t] = Tall[t]
    for i in range(REPS - 1): T[f"{t}#r{i}"] = Tall[t]; states[f"{t}#r{i}"] = states[t]
predict = PF.fit(T, layers, states)
art = predict.parts
os.makedirs(TG.ART, exist_ok=True)
joblib.dump(art, f"{TG.ART}/tagger.joblib", compress=3)
nsrc = {s: sum(Tall[t]["source"] == s for t in okt) for s in ("who_and_when", "who_and_when_pro")}
cfg = dict(backbone="jaredpalmer/kev-0.8b", backbone_base="Qwen/Qwen3.5-0.8B-Base", backbone_note="frozen; Qwen3.5-0.8B-Base + Kev decision-model LoRA (merged), run on raw rendered text, no Kev heads",
           layer=PF.LAYER, pooling="mean of step token hidden states (layer 12 of 24)", max_tokens=8192, truncation="oldest tokens dropped",
           render=dict(TASK_CHARS=R.TASK_CHARS, ACTION_CHARS=R.ACTION_CHARS, OBS_CHARS=R.OBS_CHARS), hidden_weight=PF.WH,
           heads="which-step LR(C=1) and step_is_error LR(C=1) on TF-IDF(1-2gram, 50k) + scaled hidden*0.05; gate LR(C=.01) on mean-pooled hidden; P(none)=1-gate, P(k)=gate*first-error dist",
           training=dict(in_domain_train_traces=len(Ttr), ood_dev_traces=nsrc, ood_dev_weight=REPS, source="probe_final PF config + probe_p2 V3 recipe"), sklearn=sklearn.__version__)
json.dump(cfg, open(f"{TG.ART}/config.json", "w"), indent=1)
# equivalence of the saved artefact with PF's own predict on all val traces
Tva = PF.ld("val")["traces"]; a = TG.load()
p1 = {p["id"]: p for p in predict(Tva, rv)}; p2 = {p["id"]: p for p in TG.row_preds(a, Tva, layers, rv)}
d = max(abs(p1[i]["p_true"] - p2[i]["p_true"]) if "p_true" in p1[i] else max(abs(p1[i]["probs"][o] - p2[i]["probs"][o]) for o in p1[i]["probs"]) for i in p1)
print("max |PF.predict - tagger.row_preds| on val:", d); assert d < 1e-9
print("artefact bytes:", {f: os.path.getsize(f"{TG.ART}/{f}") for f in os.listdir(TG.ART)}, "dev traces trained on:", nsrc)
