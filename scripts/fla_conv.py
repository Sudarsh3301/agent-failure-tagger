"""Swap transformers' PyTorch causal_conv1d fallback in Qwen3.5 Gated DeltaNet layers for fla's Triton kernel (no causal-conv1d build needed).
About 10% faster train and inference on the RTX 3050; hidden states match the fallback to cosine .9998 (bf16 rounding), not exactly,
so train, extract and refit with the same path (local/speed/bench_conv.log)."""
import transformers.models.qwen3_5.modeling_qwen3_5 as Q
from fla.modules.convolution import causal_conv1d


def fla_causal_conv1d_fn(x, weight, bias=None, activation=None, **kw):   # x [B, D, T] -> [B, D, T], same contract as the fallback
    return causal_conv1d(x.transpose(1, 2).contiguous(), weight, bias, activation=activation)[0].transpose(1, 2)


def patch(): Q.causal_conv1d_fn = fla_causal_conv1d_fn
