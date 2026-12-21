# Engine re-profile: merge + fused Triton + torch.compile + CUDA graphs (9.06 traces/s)

Measurement only. 30 traces (341-7510 tokens, same linspace selection as Day 1), RTX 3050 6 GB laptop. Layer 1 = same config with graphs OFF under torch.profiler (a graph replay is opaque to op-level profiling); layer 2 = graphs ON, CUDA events + profiler. nsys is not installed. Buckets use the Day 1 rules plus `fused_triton` (our kernels `_add_rms/_gated_rms/_swiglu/_gate`) and matmul split into bf16 tensor-core vs fp32 sgemm. Day 1 matmul split derived from `profile_kernels_all.json` (all-30 only).

## Before / after: share of GPU kernel time (all 30 traces)

| bucket | Day 1 baseline | now (graphs off, same kernels) |
|---|---|---|
| GDN (fla chunk kernels) | 5.2% | 12.2% |
| full attention | 2.9% | 7.1% |
| matmul bf16 tensor-core | 27.4% | 64.6% |
| matmul fp32 sgemm | 9.2% | 0.0% |
| conv | 1.4% | 3.2% |
| fused Triton (add_rms, gated_rms, swiglu, gate) | 0.0% | 7.7% |
| norm/elementwise (rest, incl. Inductor glue) | 53.8% | 5.0% |
| pooling/heads/other | 0.1% | 0.2% |
| memcpy/memset | 0.0% | 0.0% |

| absolute (ms/trace, sum of kernels) | 224 busy | 94 |

Kernels/trace: Day 1 1389, now 324 (graphs-off compiled). Mean kernel: 161 us -> 290 us.

### Short (<1k tokens, n=8) and long (>4k, n=4), now

| bucket | short <1k | mid 1k-4k | long >4k |
|---|---|---|---|
| GDN (fla chunk kernels) | 12.7% | 12.7% | 11.6% |
| full attention | 1.6% | 4.1% | 11.5% |
| matmul bf16 tensor-core | 70.0% | 66.6% | 61.4% |
| matmul fp32 sgemm | 0.0% | 0.0% | 0.0% |
| conv | 3.1% | 3.3% | 3.1% |
| fused Triton (add_rms, gated_rms, swiglu, gate) | 7.3% | 8.0% | 7.5% |
| norm/elementwise (rest, incl. Inductor glue) | 5.0% | 5.1% | 4.8% |
| pooling/heads/other | 0.2% | 0.2% | 0.2% |
| memcpy/memset | 0.1% | 0.0% | 0.0% |

## Idle, host overhead, padding

Graphs OFF (profiled kernels vs unprofiled wall): GPU idle / wall = all 21% (Day 1: 13%), short_lt1k 54% (Day 1: 43%), long_gt4k 15% (Day 1: 13%)

Graphs ON (wall per trace = tokenise + H2D + replay + pooling + D2H + heads; replay = CUDA-event time of the graph launch; kernel sum = profiler, outlier trace excluded):

| subset | wall ms/trace | replay ms/trace | host+CPU overhead (wall - replay) | idle inside replay (1 - kernel sum/replay) | padding (bucket - real)/bucket |
|---|---|---|---|---|---|
| all (n=30) | 111.0 | 99.6 | 10.3% of wall | see below | 5.8% |
| short_lt1k (n=8) | 34.8 | 28.2 | 19.0% of wall | see below | 18.8% |
| mid_1k_4k (n=18) | 96.5 | 85.3 | 11.6% of wall | see below | 7.0% |
| long_gt4k (n=4) | 329.2 | 306.7 | 6.8% of wall | see below | 1.6% |

Idle inside replay, all subsets pooled, outlier excluded (n=29): 0.3% of replay time (0.29 ms/trace); excluded: 1 trace whose profiled graph kernel sum was 1.17 s vs 0.068 s replay (profiler artifact).
Padding over the full 300-trace benchmark: 584,846 real / 623,872 computed tokens = 6.3% waste. Cost is roughly proportional to bucket tokens, so about that share of replay time [unverified; not measured directly].

## Achieved FLOP/s (2 x 254.2M x tokens, Day 1 formula)

| subset | wall, real tokens | replay only, real tokens | replay only, computed tokens (incl. padding) | % of 21.5 peak (wall) | % of 18.3 ceiling (wall) | % of 18.3 ceiling (replay, real) | % of 18.3 ceiling (replay, computed) |
|---|---|---|---|---|---|---|---|
| all | 9.20 TFLOP/s | 10.26 | 10.89 | 42.8% | 50.3% | 56.1% | 59.6% |
| short_lt1k | 7.21 TFLOP/s | 8.91 | 10.96 | 33.5% | 39.4% | 48.7% | 60.0% |
| mid_1k_4k | 9.27 TFLOP/s | 10.49 | 11.28 | 43.1% | 50.7% | 57.4% | 61.7% |
| long_gt4k | 9.53 TFLOP/s | 10.23 | 10.40 | 44.3% | 52.2% | 56.0% | 56.9% |

Day 1 baseline: 4.14 TFLOP/s (19.2% of peak, 22.6% of ceiling). Full-benchmark figure from bench_engine: 17,667 tok/s x 508.4 MFLOP = 8.98 TFLOP/s.

## Top 15 kernels now (graphs off, ms/trace averaged over 30)

| # | kernel | bucket | ms/trace | calls/trace |
|---|---|---|---|---|
| 1 | `void cutlass::Kernel2<cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_256x128_32x3` | matmul_bf16 | 33.9 | 13.7 |
| 2 | `void cutlass::Kernel2<cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_128x128_32x4` | matmul_bf16 | 8.8 | 11.2 |
| 3 | `void pytorch_flash::flash_fwd_kernel<Flash_fwd_kernel_traits<256, 64, 64, 4, fal` | full_attention | 6.6 | 3.0 |
| 4 | `ampere_bf16_s1688gemm_bf16_128x128_ldg8_f2f_stages_32x1_tn` | matmul_bf16 | 5.4 | 15.2 |
| 5 | `ampere_bf16_s1688gemm_bf16_128x128_ldg8_f2f_tn` | matmul_bf16 | 5.3 | 9.1 |
| 6 | `ampere_bf16_s16816gemm_bf16_256x128_ldg8_f2f_stages_32x3_tn` | matmul_bf16 | 3.7 | 6.6 |
| 7 | `_swiglu` | fused_triton | 3.4 | 12.0 |
| 8 | `chunk_gated_delta_rule_fwd_kernel_h_blockdim64` | gdn_fla | 3.0 | 9.0 |
| 9 | `void at::native::elementwise_kernel<128, 4, at::native::gpu_kernel_impl_nocast<a` | norm_elementwise | 3.0 | 27.0 |
| 10 | `causal_conv1d_fwd_kernel` | conv | 3.0 | 9.0 |
| 11 | `chunk_fwd_kernel_o` | gdn_fla | 3.0 | 9.0 |
| 12 | `_add_rms` | fused_triton | 2.5 | 24.0 |
| 13 | `void cutlass::Kernel2<cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_128x256_32x3` | matmul_bf16 | 2.3 | 3.1 |
| 14 | `recompute_w_u_fwd_kernel` | gdn_fla | 2.3 | 9.0 |
| 15 | `l2norm_fwd_kernel` | gdn_fla | 2.0 | 18.0 |

## Observations

1. [measured] bf16 tensor-core GEMMs are now 65% of kernel time (Day 1: ~28%); fp32 sgemm is gone and norm/elementwise fell from 54% to 5% (+7.7% in our fused kernels). The engine is now mostly matmul-bound.
2. [measured] Replay-only FLOP/s is 10.3 TFLOP/s = 56% of the 18.3 matmul ceiling, while matmuls are ~65% of time. Hypothesis [unverified]: the GEMMs themselves run below the ceiling (shapes with N=1024-ish projections, tile choice; the top cutlass kernel 256x128 dominates), and GDN+attention+conv (~22%) add non-GEMM work not in the FLOP count. A per-GEMM TFLOP/s measurement would separate these.
3. [measured] Host/CPU overhead is 10% of wall overall, 19% for <1k traces (~6.6 ms/trace, tokenise + H2D/D2H + pooling + heads) vs 7% for >4k; idle inside the replay is ~0.3%, so graphs removed the launch gaps. What is left is CPU-side work outside the graph.
4. [measured] Padding is 6.3% of computed tokens on the full set, 19% on <1k traces (256-token buckets), 1.6% on >4k. Upper bound on what finer buckets could return is about that share of GPU time; it is small next to the matmul share.
5. [measured] Non-matmul GPU work: GDN 12%, attention 7% overall rising to 11% for >4k (quadratic part), fused Triton 8%, conv 3%. Elementwise is no longer the main cost; the Day 1 hypothesis (unmerged fp32 LoRA) is consistent with the fp32 sgemm disappearing after the merge.
