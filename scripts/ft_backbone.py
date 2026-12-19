"""Fine-tuned backbone for the F-ft tagger: Kev-0.8B cut to its first 12 layers + the unmerged LoRA adapter (artifacts/tagger_ft/lora.pt).
featurize() = layer-12 mean-pooled step vectors, same code the cached fine-tuned features were made with (ft_refit.py)."""
import os, numpy as np, torch, torch.nn as nn
from cache_feats import step_spans, RUN

TARGETS = ["in_proj_qkv", "in_proj_z", "out_proj", "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def load(adapter, device="cuda"):
    from kev.checkpoint import Checkpoint, LoadOptions
    from peft import LoraConfig, get_peft_model
    tok, model = Checkpoint(RUN).load(device, LoadOptions(dtype=torch.bfloat16)); lm = model.lm
    lm.layers = nn.ModuleList(list(lm.layers)[:12]); lm.config.num_hidden_layers = 12; lm.config.layer_types = lm.config.layer_types[:12]; lm.norm = nn.Identity()
    for p in lm.parameters(): p.requires_grad_(False)
    plm = get_peft_model(lm, LoraConfig(r=16, lora_alpha=32, lora_dropout=.05, target_modules=TARGETS))
    miss = plm.load_state_dict(torch.load(adapter), strict=False); assert not [k for k in miss.missing_keys if "lora_" in k] and not miss.unexpected_keys, miss
    return tok, plm.eval()


@torch.no_grad()
def featurize(plm, tok, state, cap=8192):
    """-> (ks, X [n_steps, d] fp16)"""
    spans = step_spans(state); enc = tok(state, return_offsets_mapping=True, add_special_tokens=False); ids, off = enc["input_ids"], np.array(enc["offset_mapping"])
    if len(ids) > cap: c = len(ids) - cap; ids, off = ids[c:], off[c:]; spans = [s for s in spans if s[1] >= off[0][0]]
    h = plm(input_ids=torch.tensor([ids], device="cuda"), use_cache=False).last_hidden_state[0].float(); ks, V = [], []
    for k, s0, s1 in spans:
        i, j = np.searchsorted(off[:, 0], s0, "left"), np.searchsorted(off[:, 0], s1, "left")
        if j > i: ks.append(k); V.append(h[i:j].mean(0))
    return ks, torch.stack(V).half().cpu().numpy()
