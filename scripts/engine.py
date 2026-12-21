"""Throughput engine for the failure tagger: same outputs as tag_trace's single-trace path, less overhead.
Pieces: load() (optionally merges the LoRA), Fast (own forward over the transformers Qwen3.5 layers: fused Triton ops, packed varlen via cu_seqlens),
Graphed (CUDA graphs over padded token buckets), Scorer (tokenise -> hidden -> segment-mean pooling; single or packed batches)."""
import os, sys, numpy as np, torch, torch.nn.functional as F
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, f"{ROOT}/scripts")
import tagger as TG, ft_backbone as FB, fla_conv
import transformers.models.qwen3_5.modeling_qwen3_5 as Q
from cache_feats import step_spans
from fla.modules.convolution import causal_conv1d
from kernels import fused_qwen35 as K
FT_DIR = f"{ROOT}/artifacts/tagger_ft"


def load(merge=True):
    """-> art, tok, lm (Qwen3_5TextModel, 12 layers; LoRA merged into bf16 weights if merge, else peft-wrapped modules in place)"""
    art = TG.load(FT_DIR)
    if art["config"].get("conv") == "fla_triton": fla_conv.patch()
    tok, plm = FB.load(f"{FT_DIR}/lora.pt")
    return art, tok, (plm.merge_and_unload() if merge else plm.base_model.model)


# ---- eager reference versions of the four fused ops (same API as kernels.fused_qwen35) ----
class Ref:
    @staticmethod
    def add_rmsnorm(res, branch, w, eps):
        s = res if branch is None else res + branch; x = s.float()
        return s, (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * (1.0 + w.float())).type_as(s)
    @staticmethod
    def gated_rmsnorm(x, z, w, eps):
        dt = x.dtype; h = x.float(); h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + eps); h = w * h.to(dt)
        return (h * F.silu(z.float())).to(dt)
    @staticmethod
    def swiglu(gu): g, u = gu.chunk(2, -1); return F.silu(g) * u
    @staticmethod
    def gdn_gate(a, b, A_log, dt_bias): return -A_log.float().exp() * F.softplus(a.float() + dt_bias), b.sigmoid()


class Fast:
    """Own forward over lm's layers/weights. hidden(ids[1,T]) -> [T, D] bf16; with cu (int32 cu_seqlens, host list bounds) the T tokens are several packed traces."""
    def __init__(self, lm, fused=True):
        self.lm, self.ops, self.L = lm, (K if fused else Ref), list(lm.layers); self.attn_eager = self.attn; self.eps = lm.config.rms_norm_eps
        for L in self.L: L.gu_w = torch.cat([L.mlp.gate_proj.weight, L.mlp.up_proj.weight]).contiguous()

    def compile(self):
        """torch.compile the per-layer glue (Inductor, dynamic shapes); fla ops are graph breaks (wrapped with torch.compiler.disable by the caller)"""
        self.attn_eager = self.attn; self.gdn, self.attn, self.mlp_ = torch.compile(self.gdn, dynamic=True), torch.compile(self.attn, dynamic=True), None

    def gdn(self, m, x, cu):
        B, T, _ = x.shape; ops = self.ops
        qkv = m.in_proj_qkv(x); z = m.in_proj_z(x).reshape(-1, m.head_v_dim); b = m.in_proj_b(x); a = m.in_proj_a(x)
        qkv = causal_conv1d(qkv, m.conv1d.weight.squeeze(1), m.conv1d.bias, activation=m.activation, cu_seqlens=cu)[0]
        q, k, v = torch.split(qkv, [m.key_dim, m.key_dim, m.value_dim], dim=-1)
        q, k, v = (t.reshape(B, T, -1, d) for t, d in ((q, m.head_k_dim), (k, m.head_k_dim), (v, m.head_v_dim)))
        g, beta = ops.gdn_gate(a, b, m.A_log, m.dt_bias)
        r = m.num_v_heads // m.num_k_heads
        if r > 1: q, k = q.repeat_interleave(r, dim=2), k.repeat_interleave(r, dim=2)
        o, _ = Q.torch_chunk_gated_delta_rule(q, k, v, g=g, beta=beta, initial_state=None, output_final_state=False, use_qk_l2norm_in_kernel=True, cu_seqlens=cu)
        o = ops.gated_rmsnorm(o.reshape(-1, m.head_v_dim), z, m.norm.weight, m.layer_norm_epsilon)
        return m.out_proj(o.reshape(B, T, -1))

    def attn(self, m, x, pe):
        return m(hidden_states=x, position_embeddings=pe, attention_mask=None)[0]

    def attn_packed(self, m, x, pe, bounds):   # per-trace attention (eager: python-int bounds would recompile the compiled path)
        return torch.cat([self.attn_eager(m, x[:, s:e], (pe[0][:, s:e], pe[1][:, s:e])) for s, e in bounds], 1)

    @torch.no_grad()
    def hidden(self, ids, pos=None, cu=None, bounds=None):
        lm, ops, T = self.lm, self.ops, ids.shape[1]; h = lm.embed_tokens(ids)
        if pos is None: pos = torch.arange(T, device=ids.device)[None]
        pe = lm.rotary_emb(h, pos[None].expand(3, ids.shape[0], T)); res, n = ops.add_rmsnorm(h, None, self.L[0].input_layernorm.weight, self.eps)
        for i, L in enumerate(self.L):
            mix = self.gdn(L.linear_attn, n, cu) if L.block_type == "linear_attention" else (self.attn(L.self_attn, n, pe) if bounds is None else self.attn_packed(L.self_attn, n, pe, bounds))
            res, n = ops.add_rmsnorm(res, mix, L.post_attention_layernorm.weight, self.eps)
            m = L.mlp.down_proj(ops.swiglu(F.linear(n, L.gu_w)))
            if i + 1 < len(self.L): res, n = ops.add_rmsnorm(res, m, self.L[i + 1].input_layernorm.weight, self.eps)
            else: res = res + m
        return res[0]


class Graphed:
    """CUDA graphs of Fast.hidden over right-padded token buckets. Right padding cannot change earlier tokens (causal conv, GDN, attention); pooling reads only the real rows."""
    def __init__(self, fast, buckets, device="cuda"):
        self.buckets, self.g, self.out = sorted(buckets), {}, {}; self.buf = torch.zeros(1, self.buckets[-1], dtype=torch.long, device=device); pool = torch.cuda.graph_pool_handle()
        for Tb in reversed(self.buckets):
            inp = self.buf[:, :Tb]
            for _ in range(2): fast.hidden(inp)   # warm-up: triton autotune/compile at this shape
            torch.cuda.synchronize(); g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, pool=pool): self.out[Tb] = fast.hidden(inp)
            self.g[Tb] = g
    def hidden(self, ids):
        T = ids.shape[1]; Tb = next(b for b in self.buckets if b >= T); self.buf[0, :T] = ids[0]; self.g[Tb].replay(); return self.out[Tb][:T]


def plan(tok, state, cap):
    """tokenise + step ranges exactly as ft_backbone.featurize -> ids, ks, [(i, j)] token ranges"""
    spans = step_spans(state); enc = tok(state, return_offsets_mapping=True, add_special_tokens=False); ids, off = enc["input_ids"], np.array(enc["offset_mapping"])
    if len(ids) > cap: c = len(ids) - cap; ids, off = ids[c:], off[c:]; spans = [s for s in spans if s[1] >= off[0][0]]
    ks, rg = [], []
    for k, s0, s1 in spans:
        i, j = np.searchsorted(off[:, 0], s0, "left"), np.searchsorted(off[:, 0], s1, "left")
        if j > i: ks.append(k); rg.append((int(i), int(j)))
    return ids, ks, rg


def pool(h, segs, counts, nsteps):
    """h [T, D] bf16 on GPU; segs: int64 np [T] step index (nsteps = not in a step); counts: int64 np [nsteps] -> [nsteps, D] fp32 means (one index_add + one div)"""
    D = h.shape[1]; V = torch.zeros(nsteps + 1, D, dtype=torch.float32, device=h.device).index_add_(0, torch.from_numpy(segs).to(h.device, non_blocking=True), h.float())
    return V[:nsteps] / torch.from_numpy(counts).to(h.device)[:, None].float()


def seg_of(T, rg, off0=0):
    segs = np.full(T, -1, np.int64); cnt = np.zeros(len(rg), np.int64)
    for n, (i, j) in enumerate(rg): segs[i:j] = n + off0; cnt[n] = j - i
    return segs, cnt


class Scorer:
    def __init__(self, tok, hidden, cap=8192, budget=0, fast=None): self.tok, self.hidden, self.cap, self.budget, self.fast = tok, hidden, cap, budget, fast
    @torch.no_grad()
    def feat(self, state):   # single trace; same contract as tag_trace's feat: -> ks, X float32 [n_steps, d]
        ids, ks, rg = plan(self.tok, state, self.cap); h = self.hidden(torch.tensor([ids], device="cuda")); segs, cnt = seg_of(len(ids), rg); segs[segs < 0] = len(rg)
        return ks, pool(h, segs, cnt, len(rg)).half().cpu().numpy().astype(np.float32)
    @torch.no_grad()
    def feat_batch(self, states):
        """packed varlen batches (cu_seqlens), length-sorted, token budget per batch -> list of (ks, X) in input order, batch ids"""
        P = [plan(self.tok, s, self.cap) for s in states]; order = sorted(range(len(P)), key=lambda i: len(P[i][0])); out = [None] * len(P); bid = [0] * len(P); b = []; tot = 0; groups = []
        for i in order:
            if b and tot + len(P[i][0]) > self.budget: groups.append(b); b, tot = [], 0
            b.append(i); tot += len(P[i][0])
        if b: groups.append(b)
        for gi, g in enumerate(groups):
            lens = [len(P[i][0]) for i in g]; cu = np.concatenate([[0], np.cumsum(lens)]); ids = torch.tensor([sum((P[i][0] for i in g), [])], device="cuda")
            pos = torch.cat([torch.arange(n) for n in lens])[None].cuda(); cut = torch.tensor(cu, dtype=torch.int32, device="cuda")
            h = self.fast.hidden(ids, pos, cut, [(int(a), int(c)) for a, c in zip(cu[:-1], cu[1:])]) if len(g) > 1 else self.fast.hidden(ids)
            segs, cnts, off = [], [], 0
            for i, st in zip(g, cu[:-1]):
                s, c = seg_of(len(P[i][0]), P[i][2], off); s[s < 0] = -1; segs.append(s); cnts.append(c); off += len(c)
            segs = np.concatenate(segs); segs[segs < 0] = off; X = pool(h, segs, np.concatenate(cnts), off).half().cpu().numpy().astype(np.float32); o = 0
            for i in g: n = len(P[i][2]); out[i] = (P[i][1], X[o:o + n]); o += n; bid[i] = gi
        return out, bid
