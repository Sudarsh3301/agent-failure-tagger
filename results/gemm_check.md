# GEMM check: isolated bf16 linear efficiency and INT8 feasibility

Measurement only. RTX 3050 6 GB laptop, bf16 `F.linear` (cuBLAS/cutlass) timed with CUDA events, warm-up 10, median of 50. Ceiling 18.3 TFLOP/s (bench/peak_probe.py 4096^3). Weights random (timing only). LoRA merged; shapes read from the loaded model.

Config: {'hidden_size': 1024, 'intermediate_size': 3584, 'num_hidden_layers': 12}; linear params/model 248.8M.

## Shapes (K=in, N=out) after merge, 12 layers

| K | N | per model | projections | GFLOP @1k tok |
|---|---|---|---|---|
| 1024 | 16 | 18 | in_proj_a, in_proj_b | 0.03 |
| 1024 | 512 | 6 | k_proj, v_proj | 1.07 |
| 1024 | 2048 | 9 | in_proj_z | 4.29 |
| 1024 | 4096 | 3 | q_proj | 8.59 |
| 1024 | 6144 | 9 | in_proj_qkv | 12.88 |
| 1024 | 7168 | 12 | mlp.gate_up_fused | 15.03 |
| 2048 | 1024 | 12 | o_proj, out_proj | 4.29 |
| 3584 | 1024 | 12 | mlp.down_proj | 7.52 |

Layer types: full_attentionx3, linear_attentionx9

## M distribution (bench_set, 300 traces, 256-buckets)

mean real tokens 1949, mean bucket tokens 2080. Bucket histogram: {256: 14, 512: 20, 768: 32, 1024: 16, 1280: 56, 1536: 38, 1792: 12, 2048: 23, 2304: 14, 2560: 13, 2816: 7, 3072: 2, 3328: 6, 3584: 8, 3840: 1, 4096: 3, 4352: 4, 4608: 6, 4864: 2, 5120: 2, 5376: 2, 5632: 1, 5888: 3, 6400: 1, 7680: 9, 7936: 5}

## Per-M efficiency (whole-model GEMM set, summed over shape counts)

| M | model GEMM ms | TFLOP/s | % of 18.3 |
|---|---|---|---|
| 256 | 22.53 | 5.65 | 30.9 |
| 512 | 45.53 | 5.60 | 30.6 |
| 1024 | 36.15 | 14.09 | 77.0 |
| 2048 | 65.96 | 15.45 | 84.4 |
| 4096 | 131.16 | 15.54 | 84.9 |
| 8192 | 250.07 | 16.30 | 89.1 |
| bucket-dist weighted avg | 69.71 | 14.84 | 81.1 |

Per-shape bf16 (TFLOP/s, % of ceiling):

| M | 1024x16 | 1024x512 | 1024x2048 | 1024x4096 | 1024x6144 | 1024x7168 | 2048x1024 | 3584x1024 |
|---|---|---|---|---|---|---|---|---|
| 256 | 0.0 (0%) | 3.3 (18%) | 6.9 (38%) | 8.5 (46%) | 6.6 (36%) | 9.2 (50%) | 4.9 (27%) | 6.0 (33%) |
| 512 | 0.2 (1%) | 3.8 (21%) | 2.7 (15%) | 3.0 (17%) | 5.7 (31%) | 9.5 (52%) | 5.7 (31%) | 6.1 (33%) |
| 1024 | 0.5 (3%) | 13.2 (72%) | 11.3 (62%) | 15.5 (85%) | 15.8 (86%) | 16.3 (89%) | 12.9 (71%) | 13.0 (71%) |
| 2048 | 0.9 (5%) | 8.5 (46%) | 14.6 (80%) | 16.4 (90%) | 16.0 (88%) | 16.2 (88%) | 15.0 (82%) | 16.3 (89%) |
| 4096 | 0.9 (5%) | 14.5 (79%) | 15.9 (87%) | 15.9 (87%) | 16.1 (88%) | 16.1 (88%) | 14.6 (80%) | 16.0 (87%) |
| 8192 | 1.2 (7%) | 14.8 (81%) | 16.0 (87%) | 16.0 (87%) | 16.0 (88%) | 16.1 (88%) | 17.6 (96%) | 18.2 (99%) |

## Isolated vs profiled (same 30 traces as profile_engine, real T, graphs off)

| | ms/trace | TFLOP/s |
|---|---|---|
| isolated cuBLAS GEMMs (sum shape x count) | 67.96 | 14.72 |
| profiled matmul_bf16 kernels | 60.69 | 16.48 |
| ratio profiled/isolated | 0.893 | |

## INT8 (same shapes; `torch._int_mm` int8xint8->int32, M>16, K,N multiples of 8 satisfied)

W8A8 path = per-token absmax quantise (eager torch ops: amax, div, round, clamp, to int8) + `_int_mm` + dequant (int32->fp32 * x_scale * w_scale -> bf16). 'compiled' = same glue under torch.compile.

| M | K | N | bf16 ms | _int_mm ms | _int_mm x | W8A8 ms | W8A8 x | W8A8 compiled x |
|---|---|---|---|---|---|---|---|---|
| 256 | 1024 | 16 | 0.235 | 0.087 | 2.68 | 0.302 | 0.78 | 1.23 |
| 256 | 1024 | 512 | 0.082 | 0.068 | 1.20 | 0.506 | 0.16 | 0.29 |
| 256 | 1024 | 2048 | 0.156 | 0.059 | 2.63 | 0.431 | 0.36 | 0.76 |
| 256 | 1024 | 4096 | 0.253 | 0.169 | 1.49 | 0.724 | 0.35 | 0.50 |
| 256 | 1024 | 6144 | 0.487 | 0.205 | 2.38 | 1.052 | 0.46 | 1.47 |
| 256 | 1024 | 7168 | 0.409 | 0.203 | 2.01 | 0.858 | 0.48 | 0.75 |
| 256 | 2048 | 1024 | 0.217 | 0.173 | 1.25 | 0.583 | 0.37 | 1.13 |
| 256 | 3584 | 1024 | 0.314 | 0.111 | 2.82 | 0.606 | 0.52 | 1.53 |
| 512 | 1024 | 16 | 0.097 | 0.091 | 1.07 | 0.367 | 0.26 | 0.35 |
| 512 | 1024 | 512 | 0.142 | 0.103 | 1.38 | 0.351 | 0.40 | 0.18 |
| 512 | 1024 | 2048 | 0.785 | 0.334 | 2.35 | 1.052 | 0.75 | 1.03 |
| 512 | 1024 | 4096 | 1.417 | 0.548 | 2.58 | 1.702 | 0.83 | 2.12 |
| 512 | 1024 | 6144 | 1.132 | 0.434 | 2.61 | 1.389 | 0.81 | 1.73 |
| 512 | 1024 | 7168 | 0.792 | 0.356 | 2.22 | 1.292 | 0.61 | 0.88 |
| 512 | 2048 | 1024 | 0.376 | 0.152 | 2.48 | 1.029 | 0.37 | 0.66 |
| 512 | 3584 | 1024 | 0.620 | 0.284 | 2.18 | 1.143 | 0.54 | 2.17 |
| 1024 | 1024 | 16 | 0.069 | 0.053 | 1.30 | 0.419 | 0.16 | 0.35 |
| 1024 | 1024 | 512 | 0.081 | 0.080 | 1.01 | 0.552 | 0.15 | 0.37 |
| 1024 | 1024 | 2048 | 0.381 | 0.199 | 1.91 | 1.584 | 0.24 | 1.14 |
| 1024 | 1024 | 4096 | 0.554 | 0.300 | 1.84 | 1.588 | 0.35 | 0.92 |
| 1024 | 1024 | 6144 | 0.815 | 0.485 | 1.68 | 2.119 | 0.38 | 0.88 |
| 1024 | 1024 | 7168 | 0.923 | 0.538 | 1.72 | 2.396 | 0.39 | 0.87 |
| 1024 | 2048 | 1024 | 0.332 | 0.193 | 1.72 | 0.985 | 0.34 | 0.92 |
| 1024 | 3584 | 1024 | 0.579 | 0.301 | 1.92 | 1.578 | 0.37 | 1.15 |
| 2048 | 1024 | 16 | 0.073 | 0.066 | 1.10 | 1.523 | 0.05 | 0.24 |
| 2048 | 1024 | 512 | 0.253 | 0.172 | 1.47 | 0.924 | 0.27 | 0.79 |
| 2048 | 1024 | 2048 | 0.587 | 0.302 | 1.94 | 1.769 | 0.33 | 0.99 |
| 2048 | 1024 | 4096 | 1.048 | 0.614 | 1.71 | 3.211 | 0.33 | 1.01 |
| 2048 | 1024 | 6144 | 1.606 | 0.994 | 1.62 | 4.069 | 0.39 | 1.01 |
| 2048 | 1024 | 7168 | 1.858 | 1.133 | 1.64 | 4.668 | 0.40 | 1.01 |
| 2048 | 2048 | 1024 | 0.572 | 0.252 | 2.27 | 1.814 | 0.32 | 1.22 |
| 2048 | 3584 | 1024 | 0.924 | 0.373 | 2.48 | 2.726 | 0.34 | 1.47 |
| 4096 | 1024 | 16 | 0.151 | 0.106 | 1.42 | 1.236 | 0.12 | 0.53 |
| 4096 | 1024 | 512 | 0.296 | 0.170 | 1.74 | 1.723 | 0.17 | 0.42 |
| 4096 | 1024 | 2048 | 1.082 | 0.568 | 1.90 | 3.479 | 0.31 | 1.05 |
| 4096 | 1024 | 4096 | 2.155 | 1.260 | 1.71 | 5.822 | 0.37 | 1.06 |
| 4096 | 1024 | 6144 | 3.200 | 2.007 | 1.59 | 8.033 | 0.40 | 1.03 |
| 4096 | 1024 | 7168 | 3.741 | 2.347 | 1.59 | 9.189 | 0.41 | 1.03 |
| 4096 | 2048 | 1024 | 1.180 | 0.446 | 2.64 | 3.469 | 0.34 | 1.26 |
| 4096 | 3584 | 1024 | 1.885 | 0.644 | 2.93 | 5.305 | 0.36 | 1.71 |
| 8192 | 1024 | 16 | 0.219 | 0.162 | 1.35 | 2.387 | 0.09 | 0.71 |
| 8192 | 1024 | 512 | 0.581 | 0.278 | 2.09 | 3.339 | 0.17 | 0.92 |
| 8192 | 1024 | 2048 | 2.147 | 1.208 | 1.78 | 6.744 | 0.32 | 1.03 |
| 8192 | 1024 | 4096 | 4.302 | 2.665 | 1.61 | 11.422 | 0.38 | 1.02 |
| 8192 | 1024 | 6144 | 6.429 | 4.140 | 1.55 | 16.150 | 0.40 | 1.01 |
| 8192 | 1024 | 7168 | 7.450 | 4.763 | 1.56 | 18.344 | 0.41 | 1.02 |
| 8192 | 2048 | 1024 | 1.956 | 0.732 | 2.67 | 6.828 | 0.29 | 1.39 |
| 8192 | 3584 | 1024 | 3.307 | 1.152 | 2.87 | 10.465 | 0.32 | 1.57 |

Whole-model sums per M:

| M | bf16 ms | _int_mm ms | x | W8A8 ms | x | W8A8 compiled ms | x |
|---|---|---|---|---|---|---|---|
| 256 | 22.53 | 10.71 | 2.10 | 48.56 | 0.46 | 22.75 | 0.99 |
| 512 | 45.53 | 20.31 | 2.24 | 77.34 | 0.59 | 45.48 | 1.00 |
| 1024 | 36.15 | 20.87 | 1.73 | 108.46 | 0.33 | 41.04 | 0.88 |
| 2048 | 65.96 | 36.83 | 1.79 | 205.64 | 0.32 | 65.32 | 1.01 |
| 4096 | 131.16 | 71.14 | 1.84 | 369.22 | 0.36 | 120.83 | 1.09 |
| 8192 | 250.07 | 140.48 | 1.78 | 730.96 | 0.34 | 227.57 | 1.10 |
| bucket-dist avg | 69.71 | 38.67 | 1.80 | 202.03 | 0.35 | | |

## Amdahl [derived]

Matmul share of GPU kernel time = 64.6% (profile_engine). GEMM speed-up over the real bucket distribution: raw `_int_mm` 1.80x, eager W8A8 0.35x.

| GEMM path | GEMM speed-up | end-to-end replay speed-up |
|---|---|---|
| raw _int_mm (upper bound, no quant glue) | 1.80x | 1.404x |
| W8A8 eager | 0.35x | 0.449x |

**Compiled W8A8 (quant+dequant fused by Inductor), per M [derived]:** M=256: GEMM 0.99x -> e2e 0.994x; M=512: GEMM 1.00x -> e2e 1.001x; M=1024: GEMM 0.88x -> e2e 0.920x; M=2048: GEMM 1.01x -> e2e 1.006x; M=4096: GEMM 1.09x -> e2e 1.054x; M=8192: GEMM 1.10x -> e2e 1.062x. Bucket-distribution weighted figure for compiled was not computed (compiled only timed on the 6 grid Ms).

## Observations

1. [measured] The engine's GEMMs already run as well as isolated cuBLAS: profiled matmul 60.7 ms/trace vs 68.0 ms isolated (0.89x; profiled kernel time excludes launch gaps, so lower is expected), 16.5 vs 14.7 TFLOP/s.
2. [measured] For M>=1024, the big shapes reach 85-90% of the 18.3 ceiling (M=8192 down/o_proj 96-99%). Weakest: M<=512 (31% overall; noisy, single run, first shapes measured may include clock ramp), N=16 in_proj_a/b (<7%, ~2% of GEMM time at M=4096) and N=512 k/v_proj (46-81%).
3. [hypothesis] The gap between 10.3 TFLOP/s replay and 18.3 ceiling is mostly non-GEMM time (GDN, attention, conv, fused ops ~35% of kernel time, not in the FLOP count), not slow GEMMs: GEMMs at ~16.5 TFLOP/s x 64.6% share ~ 10.7 TFLOP/s overall. This revises profile_engine hypothesis 2.
4. [measured] Raw _int_mm is 1.8x faster than bf16 on the bucket distribution (1.2-2.9x per shape, best on K=3584 down_proj), but eager W8A8 is 0.35x (quant glue costs more than the GEMM) and torch.compile'd W8A8 is only 0.88-1.10x. [derived] End-to-end: raw upper bound 1.40x, compiled W8A8 about 0.96-1.06x, eager 0.45x. [hypothesis] Gains need fused quant (producer fused into preceding add_rmsnorm/swiglu Triton kernels) and pre-quantised activations; the 1.40x ceiling would also need accuracy validation (not measured here).
5. [measured] Step 6 skipped for time; inductor logged 'Not enough SMs to use max_autotune_gemm mode' on this 20-SM GPU, so Triton GEMM templates are off by default here.

Caveats: single run, random weights, laptop GPU clocks may vary; M=256/512 numbers are noisy. INT8 accuracy not evaluated.
