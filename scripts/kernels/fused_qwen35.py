"""Triton fusions for the Qwen3.5 elementwise chains, written to match the transformers modules' rounding points:
  add_rmsnorm      residual add (bf16-rounded) + zero-centred RMSNorm (fp32 math, bf16 out)        <- Qwen3_5RMSNorm + the residual add
  gated_rmsnorm    RMSNorm(x) -> bf16 -> *w (bf16 round) -> * silu(z) in fp32 -> bf16              <- Qwen3_5RMSNormGated
  swiglu           silu(gate) (bf16 round) * up -> bf16, input is the concatenated [gate|up] GEMM output
  gdn_gate         g = -exp(A_log) * softplus(a + dt_bias) in fp32 and beta = sigmoid(b) (bf16 round)
"""
import torch, triton, triton.language as tl


@triton.jit
def _add_rms(A, B, W, S, N, D, eps, HAS_B: tl.constexpr, BLOCK: tl.constexpr):
    r = tl.program_id(0).to(tl.int64); cols = tl.arange(0, BLOCK); m = cols < D
    a = tl.load(A + r * D + cols, mask=m, other=0.)
    if HAS_B:
        b = tl.load(B + r * D + cols, mask=m, other=0.)
        a = (a.to(tl.float32) + b.to(tl.float32)).to(a.dtype)       # bf16 residual add, rounded like the eager add
        tl.store(S + r * D + cols, a, mask=m)
    x = a.to(tl.float32)
    rs = tl.math.rsqrt(tl.sum(x * x, 0) / D + eps)
    w = tl.load(W + cols, mask=m, other=0.).to(tl.float32)
    tl.store(N + r * D + cols, (x * rs * (1.0 + w)).to(a.dtype), mask=m)


def add_rmsnorm(res, branch, weight, eps):
    """res, branch [..., D] bf16 -> (res+branch, rmsnorm0(res+branch)); branch=None -> (res, rmsnorm0(res))"""
    D = res.shape[-1]; R = res.numel() // D; n = torch.empty_like(res); s = torch.empty_like(res) if branch is not None else res
    _add_rms[(R,)](res, branch if branch is not None else res, weight, s, n, D, eps, HAS_B=branch is not None, BLOCK=triton.next_power_of_2(D), num_warps=4)
    return s, n


@triton.jit
def _gated_rms(X, Z, W, O, R, D: tl.constexpr, eps, W_BF16: tl.constexpr, ROWS: tl.constexpr):
    rows = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS); cols = tl.arange(0, D); m = rows[:, None] < R
    off = rows[:, None] * D + cols[None, :]
    x = tl.load(X + off, mask=m, other=0.); z = tl.load(Z + off, mask=m, other=0.).to(tl.float32); dt = x.dtype
    x32 = x.to(tl.float32); rs = tl.math.rsqrt(tl.sum(x32 * x32, 1) / D + eps)
    xn = (x32 * rs[:, None]).to(dt); w = tl.load(W + cols)
    if W_BF16: h = (w.to(tl.float32)[None, :] * xn.to(tl.float32)).to(dt).to(tl.float32)   # bf16 weight * bf16 -> rounded to bf16
    else: h = w.to(tl.float32)[None, :] * xn.to(tl.float32)                                # fp32 weight promotes, no bf16 round
    tl.store(O + off, (h * (z * tl.sigmoid(z))).to(dt), mask=m)


def gated_rmsnorm(x, z, weight, eps):
    """x, z [R, D] (D=128) -> out [R, D] same dtype as x"""
    R, D = x.shape; o = torch.empty_like(x); ROWS = 8
    _gated_rms[(triton.cdiv(R, ROWS),)](x, z, weight, o, R, D, eps, W_BF16=weight.dtype == torch.bfloat16, ROWS=ROWS, num_warps=4)
    return o


@triton.jit
def _swiglu(GU, O, I, BLOCK: tl.constexpr):
    r = tl.program_id(0).to(tl.int64); c = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK); m = c < I
    g = tl.load(GU + r * 2 * I + c, mask=m, other=0.); u = tl.load(GU + r * 2 * I + I + c, mask=m, other=0.).to(tl.float32); g32 = g.to(tl.float32)
    s = (g32 * tl.sigmoid(g32)).to(g.dtype).to(tl.float32)              # silu rounded to bf16, as the eager act_fn output
    tl.store(O + r * I + c, (s * u).to(g.dtype), mask=m)


def swiglu(gu):
    """gu [..., 2I] = [gate|up] -> silu(gate)*up [..., I]"""
    I = gu.shape[-1] // 2; R = gu.numel() // (2 * I); o = gu.new_empty(*gu.shape[:-1], I)
    _swiglu[(R, triton.cdiv(I, 1024))](gu, o, I, BLOCK=1024, num_warps=4)
    return o


@triton.jit
def _gate(A, Bb, ALOG, DT, G, BETA, n, H: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK); m = i < n; h = i % H
    a = tl.load(A + i, mask=m, other=0.).to(tl.float32); b = tl.load(Bb + i, mask=m, other=0.); al = tl.load(ALOG + h).to(tl.float32); dt = tl.load(DT + h).to(tl.float32)
    x = a + dt; sp = tl.where(x > 20.0, x, tl.log(1.0 + tl.exp(x)))
    tl.store(G + i, -tl.exp(al) * sp, mask=m)
    b32 = b.to(tl.float32); tl.store(BETA + i, tl.sigmoid(b32).to(b.dtype), mask=m)


def gdn_gate(a, b, A_log, dt_bias):
    """a, b [..., H] bf16 -> g fp32, beta (b.dtype)"""
    H = a.shape[-1]; n = a.numel(); g = torch.empty(a.shape, dtype=torch.float32, device=a.device); beta = torch.empty_like(b)
    _gate[(triton.cdiv(n, 1024),)](a, b, A_log, dt_bias, g, beta, n, H=H, BLOCK=1024, num_warps=4)
    return g, beta
