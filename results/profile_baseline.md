# Profile of the baseline (torch.profiler, 30 traces spread over 341-7922 tokens)

One profiler session per trace, same pipeline as `bench_baseline.md`. Bucketing is by kernel name (first match wins, lower-cased), only for kernels inside the backbone forward; kernels outside it count as pooling/heads (the heads themselves run on CPU, so this bucket is just the pooling reductions); memcpy/memset kept apart.
- full_attention: `flash|fmha|sdpa|attention|softmax`
- conv: `conv`
- gdn_fla: `chunk_|gated_delta|wy_fast|recompute_w_u|solve_tril|merge_\d+x\d+|scaled_dot_kkt|l2norm|fused_recurrent|cumsum|fwd_kernel|fla`
- matmul: `gemm|cutlass|xmma|cublas|gemv|nvjet|s16816|ampere_|sm80_|wgmma|splitk|matmul`
- norm_elementwise: `.*`

**Share of GPU kernel time**

| bucket | all (30) (n=30) | <1k (n=8) | 1k-4k (n=18) | >4k (n=4) |
|---|---|---|---|---|
| gdn_fla | 5.2 % | 5.3 % | 5.4 % | 5.1 % |
| full_attention | 2.9 % | 0.7 % | 1.7 % | 4.9 % |
| matmul | 36.6 % | 40.0 % | 36.6 % | 36.0 % |
| conv | 1.4 % | 1.3 % | 1.4 % | 1.3 % |
| norm_elementwise | 53.8 % | 52.6 % | 54.9 % | 52.6 % |
| pooling_heads_other | 0.1 % | 0.1 % | 0.1 % | 0.1 % |
| memcpy_memset | 0.0 % | 0.0 % | 0.0 % | 0.0 % |

**Idle / launch overhead** (busy = union of kernel intervals; wall measured unprofiled, so it includes CPU tokenise, pooling, heads)

| | all (30) | <1k | 1k-4k | >4k |
|---|---|---|---|---|
| GPU busy / unprofiled wall | 86.5 % | 56.8 % | 92.0 % | 87.5 % |
| GPU idle / wall | 13.5 % | 43.2 % | 8.0 % | 12.5 % |
| kernels per trace | 1389 | 1392 | 1386 | 1401 |
| mean kernel (µs) | 161 | 41 | 139 | 498 |

**Top 15 kernels** (ms per trace, calls per trace, averaged over all 30)

| # | kernel | bucket | ms/trace | calls/trace |
|---|---|---|---|---|
| 1 | `void cutlass::Kernel2<cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_256x128_32x3_tn_align8>(cut` | matmul | 32.2 | 18 |
| 2 | `void at::native::unrolled_elementwise_kernel<at::native::CUDAFunctor_add<float>, std::array<cha` | norm_elementwise | 26.5 | 75 |
| 3 | `void at::native::vectorized_elementwise_kernel<4, at::native::bfloat16_copy_kernel_cuda(at::Ten` | norm_elementwise | 21.2 | 125 |
| 4 | `void at::native::vectorized_elementwise_kernel<4, at::native::AUnaryFunctor<float, float, float` | norm_elementwise | 21.2 | 77 |
| 5 | `void at::native::unrolled_elementwise_kernel<at::native::direct_copy_kernel_cuda(at::TensorIter` | norm_elementwise | 14.7 | 170 |
| 6 | `ampere_sgemm_32x128_tn` | matmul | 10.7 | 59 |
| 7 | `void at::native::elementwise_kernel<128, 2, at::native::gpu_kernel_impl_nocast<at::native::Bina` | norm_elementwise | 8.8 | 78 |
| 8 | `void cutlass::Kernel2<cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_128x128_32x4_tn_align8>(cut` | matmul | 8.2 | 14 |
| 9 | `void pytorch_flash::flash_fwd_kernel<Flash_fwd_kernel_traits<256, 64, 64, 4, false, false, cutl` | full_attention | 6.6 | 3 |
| 10 | `ampere_bf16_s1688gemm_bf16_128x128_ldg8_f2f_stages_32x1_tn` | matmul | 5.9 | 17 |
| 11 | `ampere_bf16_s16816gemm_bf16_256x128_ldg8_f2f_stages_32x3_tn` | matmul | 5.7 | 7 |
| 12 | `ampere_bf16_s1688gemm_bf16_128x128_ldg8_f2f_tn` | matmul | 5.4 | 9 |
| 13 | `void at::native::vectorized_elementwise_kernel<4, at::native::(anonymous namespace)::pow_tensor` | norm_elementwise | 5.3 | 39 |
| 14 | `void at::native::vectorized_elementwise_kernel<4, at::native::(anonymous namespace)::silu_kerne` | norm_elementwise | 4.3 | 21 |
| 15 | `ampere_sgemm_128x32_tn` | matmul | 4.2 | 48 |

Full kernel list: `results/profile_kernels_all.json`.

**Observations**
1. Norm/elementwise kernels take 54 % of GPU time, more than matmuls (37 %). The largest are fp32 adds (12 %), bf16 copies/casts (18 %) and pow/silu. Hypothesis [unverified]: the unmerged fp32 LoRA path and RMSNorm/gating run as many un-fused element-wise ops with dtype casts; fusing or merging LoRA is a candidate.
2. 25 % of the "matmul" bucket is fp32 `sgemm` kernels (no tensor cores, 9 % of all GPU time); those look like LoRA A/B matmuls running in fp32 [unverified]. The bf16 tensor-core GEMMs are the rest.
3. GDN (fla chunk kernels) is only 5 % and conv 1 %; full attention grows from 1 % (<1k) to 5 % (>4k) but stays small at 8k. A faster GDN kernel alone has little to gain here.
4. ~1389 kernels per trace regardless of length, so short traces are launch-bound: GPU idle is 43 % of wall under 1k tokens vs 13 % over 4k. Batching/packing short traces or CUDA graphs would act on this.
5. Shares are almost the same across lengths, so cost is nearly linear in tokens; the 12 layers' per-token work (projections plus element-wise) rather than quadratic attention sets the speed. The profiler inflates CPU-side gaps, hence busy is compared to unprofiled wall.
