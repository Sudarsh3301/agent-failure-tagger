"""Unit tests: each Triton fusion vs the transformers eager reference on random bf16 inputs at the real sizes (hidden 1024, head_v 128, 16 v-heads, MLP 3584).
python bench/test_fused.py  (via bench/run.sh test_fused python bench/test_fused.py)"""
import cProfile, torch, torch._dynamo, sys, os, json
sys.path.append(os.getcwd() + "/scripts")
import torch.nn.functional as F
import transformers.models.qwen3_5.modeling_qwen3_5 as Q
from kernels import fused_qwen35 as K
torch.manual_seed(0); dev = "cuda"; bf = torch.bfloat16; res = {}


def rep(name, ref, out, tol_note=""):
    d = (ref.float() - out.float()).abs(); r = {"max_abs": d.max().item(), "frac_bit_exact": (ref == out).float().mean().item(), "max_rel_to_absmax": (d.max() / ref.float().abs().max()).item()}; res[name] = r
    print(f"{name}: {r}"); return r


for R in (1, 77, 1024, 4099):
    # 1. residual add + zero-centred RMSNorm (D=1024; weight ~ small, as stored)
    norm = Q.Qwen3_5RMSNorm(1024, 1e-6).to(dev, bf); norm.weight.data = (torch.randn(1024, device=dev) * 0.5).to(bf)
    a = (torch.randn(R, 1024, device=dev) * 3).to(bf); b = (torch.randn(R, 1024, device=dev) * 2).to(bf)
    s_ref = a + b; n_ref = norm(s_ref); s, n = K.add_rmsnorm(a, b, norm.weight, 1e-6)
    rep(f"add_rmsnorm.sum[R={R}]", s_ref, s); rep(f"add_rmsnorm.norm[R={R}]", n_ref, n)
    s0, n0 = K.add_rmsnorm(a, None, norm.weight, 1e-6); rep(f"rmsnorm_only[R={R}]", norm(a), n0)
    # 2. gated RMSNorm on (R*16, 128)
    gn = Q.Qwen3_5RMSNormGated(128, 1e-6).to(dev, bf); gn.weight.data = (torch.randn(128, device=dev) * 0.3 + 1).to(bf)
    x = (torch.randn(R * 16, 128, device=dev) * 2).to(bf); z = (torch.randn(R * 16, 128, device=dev) * 2).to(bf)
    rep(f"gated_rmsnorm[R={R * 16}]", gn(x, z), K.gated_rmsnorm(x, z, gn.weight, 1e-6))
    gn32 = Q.Qwen3_5RMSNormGated(128, 1e-6).to(dev); gn32.weight.data = torch.randn(128, device=dev) * 0.3 + 1   # fp32-weight variant
    rep(f"gated_rmsnorm_fp32w[R={R * 16}]", gn32(x, z), K.gated_rmsnorm(x, z, gn32.weight, 1e-6))
    # 3. SwiGLU on concatenated [gate|up] (I=3584)
    gate = (torch.randn(R, 3584, device=dev) * 2).to(bf); up = (torch.randn(R, 3584, device=dev) * 2).to(bf)
    rep(f"swiglu[R={R}]", F.silu(gate) * up, K.swiglu(torch.cat([gate, up], -1)))
    # 4. GDN gate (H=16) with the real parameter scales (A_log = log U(0.01,16), dt_bias ~ O(1))
    A_log = torch.log(torch.empty(16, device=dev).uniform_(0.01, 16)); dt_bias = torch.randn(16, device=dev)
    aa = (torch.randn(1, R, 16, device=dev) * 3).to(bf); bb = (torch.randn(1, R, 16, device=dev) * 3).to(bf)
    g_ref = -A_log.float().exp() * F.softplus(aa.float() + dt_bias); beta_ref = bb.sigmoid(); g, beta = K.gdn_gate(aa, bb, A_log, dt_bias)
    rep(f"gdn_gate.g[R={R}]", g_ref, g); rep(f"gdn_gate.beta[R={R}]", beta_ref, beta)
    # bf16-stored params variant (A_log / dt_bias in bf16, as when the model is cast)
    A16, d16 = A_log.to(bf), dt_bias.to(bf); g_ref = -A16.float().exp() * F.softplus(aa.float() + d16); g, _ = K.gdn_gate(aa, bb, A16, d16); rep(f"gdn_gate.g_bf16params[R={R}]", g_ref, g)

# pass criteria: bf16 outputs: max abs diff <= 1 bf16 ulp of the output magnitude (rel 2^-7 of absmax), fp32 g: rel 1e-5
bad = {k: v for k, v in res.items() if v["max_rel_to_absmax"] > (1e-5 if ".g[" in k or "g_bf16" in k else 2 ** -7)}
print("FAILED:", list(bad) if bad else "none"); json.dump({"results": res, "failed": list(bad)}, open("results/test_fused.json", "w"), indent=1); sys.exit(1 if bad else 0)
