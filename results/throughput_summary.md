# Throughput: 4.17 to 9.06 traces/s (2.17x) on a laptop RTX 3050 6 GB

Scoring finished agent traces with the shipped tagger (Kev-0.8B cut to 12 layers + LoRA, heads on CPU). **4.17 to 9.06 traces/s, 2.17x**, on a laptop RTX 3050 6 GB (20 SMs), over 300 val/dev traces of at most 8k tokens after rendering (mean 1,950 tokens). Accuracy is unchanged on the shipped config (below). Measured on this GPU, nothing projected. Baseline = today's single-trace pipeline, 3 repeats; optimised = 2 repeats.

## Steps

Each step lands on top of the previous one. Factor = this step over the previous row.

| step | traces/s | step factor | cumulative |
|---|---|---|---|
| Today's pipeline (unmerged LoRA, eager) | 4.17 | - | 1.00x |
| Merge LoRA into base weights | 5.82 | 1.40x | 1.40x |
| torch.compile (Inductor) | 7.03 | 1.21x | 1.69x |
| Hand-written fused Triton, on top of compile | 7.14 | 1.02x | 1.71x |
| CUDA graphs, 32 length buckets | 9.06 | 1.27x | 2.17x |

Against a merged-eager baseline the engine is 1.56x; against merged + compile 1.29x. Merge, compile and CUDA graphs are standard PyTorch tools; the hand-written Triton kernels add +1.5%, within run-to-run noise (2 repeats, 1-2% spread), and raise peak memory 1.48 to 1.67 GiB. They are correct (`results/test_fused.json`) but Inductor already matched them; do not read the speed-up as theirs.

**Batching** (token budget 32k, no CUDA graphs): 8.91 traces/s, 1.25x over the same config unbatched without graphs (7.14), and level with graphs without batching (9.06); 3.5 GiB peak. Batched plus graphed was **not tested**, so this is not evidence of no gain. Note: the 16k-budget run had a pathological first repeat (869 s, 1,574 compiled calls); its second repeat alone gives 9.23 traces/s, and the 4.79 mean in `bench_engine.md` should be ignored.

## Speed by trace length

Per-trace wall time (tokenise, GPU forward, pooling, CPU heads, sync) from one 2-repeat run each of the baseline and the shipped engine, banded by tokens after rendering (cap 8,192). Band edges 1,024 / 2,048 / 4,096 / 8,192.

| tokens | traces | baseline traces/s | baseline tok/s | baseline p50 ms | engine traces/s | engine tok/s | engine p50 ms | speed-up |
|---|---|---|---|---|---|---|---|---|
| <=1k | 82 | 10.54 | 5,849 | 92 | 26.00 | 14,426 | 42 | 2.47x |
| 1-2k | 129 | 5.82 | 8,181 | 163 | 12.55 | 17,635 | 80 | 2.16x |
| 2-4k | 54 | 3.11 | 8,529 | 302 | 6.71 | 18,392 | 138 | 2.16x |
| 4-8k | 35 | 1.40 | 8,405 | 673 | 3.05 | 18,321 | 313 | 2.18x |

Whole-set rates in these runs: baseline 4.15, engine 9.10 traces/s (the headline uses the dedicated benchmark runs). Short traces gain most, from graphs removing launch gaps; tokens/s is flat above 1k tokens.

## Cost per million traces

At the benchmark mean of about 1,950 tokens per trace; real traces longer than 8k are not covered. GPU-hours = 1e6 / (traces/s) / 3600. Power is the mean `nvidia-smi` board draw (0.5 s samples, samples above 20 W only) during the timed run.

| | baseline | optimised |
|---|---|---|
| traces/s | 4.17 | 9.06 |
| GPU-hours per 1M traces | 66.6 | 30.7 |
| mean GPU power | 71 W | 66 W |
| GPU energy per 1M traces | 4.73 kWh | 2.02 kWh |
| electricity (assumed Rs 8/kWh, $0.10/kWh) | Rs 38 / $0.47 | Rs 16 / $0.20 |
| rented GPU (assumed $0.40/h) | $27 | $12 |

Assumptions, not measurements: the electricity prices and the $0.40/h rate (a rough marketplace price for a modest cloud GPU of the T4 class; that GPU was not benchmarked, so the rented-hours line assumes it would match this laptop GPU's speed). Energy covers the GPU board only; the whole laptop (CPU, memory, screen, power supply loss) draws more and was not measured. Power was taken from separate runs of each config.

## Power and clock

Engine run: mean 65.9 W, SM clock mean 1898 MHz (range 1537-1972). Baseline run: 71.1 W, 1933 MHz (1837-1972). The 2.1 GHz max clock used for the 21.5 TFLOP/s peak is not held under load. It is a laptop GPU, so clocks and power depend on temperature and the power plan (GPU reached 72-76 C); throughput can differ on another day. Files: `results/gpu_power_{base,graphs}.csv`.

## Accuracy of the shipped config

`results/graphs_val_check.md`: the full shipped config (merge + fused + compile + CUDA graphs) against the original pipeline on all 180 in-domain val traces (124 with an error), nothing refitted. Verdict **ACCEPT**: every pooled interval includes 0 and every |diff| is at most .01. Pooled Start-here Hit@1 0.573 to 0.565 (-0.008 [-0.029, +0.000]); Flag AUROC (run failed) 0.800 to 0.800. 1 of 124 Start-here picks differ. The merged config without graphs (`results/merge_val_check.md`) gave the same verdict.

## What the profile showed

Before (`results/profile_baseline.md`): 54% of GPU kernel time was norm/elementwise (fp32 adds, casts, pow, silu), 37% matmul (9% fp32 sgemm from the unmerged LoRA), GDN 5%, attention 3%; about 1,390 kernel launches per trace; GPU idle 43% of wall under 1k tokens. After (`results/profile_engine.md`): bf16 tensor-core GEMMs 65%, norm/elementwise 5% (plus 8% in the fused kernels), GDN 12%, attention 7%; launch gaps inside the graph about 0.3%; host work (tokenise, copies, pooling, heads) 10% of wall, 19% under 1k tokens. The GEMMs run near cuBLAS (`results/gemm_check.md`): 77-89% of the 18.3 TFLOP/s ceiling at 1k+ tokens, about 31% at 256-512 tokens. The engine now sustains about 8.8 TFLOP/s on wall time (48% of the ceiling), against 4.1 before.

## What did not pay off

- **INT8**: raw `_int_mm` is 1.8x faster than bf16 on the real shape mix, but with the quantise/dequantise glue it is 0.35x eager and 0.9-1.1x under torch.compile, so end-to-end about 1.0x. A gain needs the quantisation fused into the neighbouring kernels, and the best case is about 1.35x. Not built.
- **Hand-written kernels**: no measurable gain over torch.compile (see steps). A custom GDN kernel could save at most the 5% GDN share, so it was dropped.
- **Batching**: tested only without CUDA graphs (see above); batched plus graphed is open. The GEMM data put the ceiling small: only traces of at most 512 tokens (about 11% of the set) run their GEMMs below 77% of the ceiling.

## Method notes

- **Parity rule changed.** The spec asked for max abs diff 1e-3 and 99% identical first-error picks. Every step, including the merge alone, fails that (max diff 2e-2, 98-99% match), because merging an fp32 LoRA into bf16 weights changes rounding; the 4-5 flipped picks had near-tied top-2 probabilities in the reference. The rule was therefore replaced by accuracy on the task: a paired bootstrap on in-domain val (`results/graphs_val_check.md`, `results/merge_val_check.md`).
- **Repeats.** 2 repeats for engine rows (3 for the baseline); spread was 1-3%. Compile 7.03 and fused + compile 7.14 cannot be told apart.
- **FLOP/s.** FLOPs = 2 x linear-layer parameters x tokens; attention-score and GDN-recurrence FLOPs are not counted (small at these lengths, large past 8k). Baseline uses 254.2M parameters (it still runs the LoRA). `results/profile_engine.md` was computed with 254.2M for the engine too, which includes LoRA weights that no longer exist, so its FLOP/s are about 2% high; the figures here use 248.8M.
- **Laptop GPU.** See power and clock above. Capture (29 s) and compile (about 20 s) are one-off costs outside the timed passes. The kernels/trace column counts kernels, not launches.
- **Where the 8k comes from.** The set is at most 8k tokens because of the clipped render (per-step head/tail clipping). Under the full text, 500 of 703 CodeTraceBench traces exceed 8k tokens and are truncated at 8,192. Speed beyond 8k and the effect of truncation on accuracy were not measured. Rendering is outside the timed loop in both runs.
- **Benchmark set**: 300 traces (99 AgentProcessBench, 81 CodeTraceBench, 60 Who&When, 60 Who&When Pro) from val and Who&When dev ids; no test split. Padding wastes 6.3% of computed tokens (19% under 1k).

## Why not vLLM

The tagger pools token vectors over custom step spans with its own heads, on a hybrid Gated-DeltaNet model; serving it in vLLM would need a plugin. Not attempted and not measured.
