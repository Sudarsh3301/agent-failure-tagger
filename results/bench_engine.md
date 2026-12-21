# Day-2 engine steps (benchmark: 300 traces, 584,846 tokens; RTX 3050 6 GB laptop)

| step | traces/s | tokens/s | p50 / p95 ms | peak GiB | kernels/trace | repeats | max abs diff | argmax match | parity | note |
|---|---|---|---|---|---|---|---|---|---|---|
| 1_merge_lora | 5.82 | 11352 | 118 / 505 | 1.48 | 820 | 2 | 2.77e-02 | 0.987 | FAILS | warmup+compile 3s; |
| 2_compile | 7.03 | 13714 | 96 / 396 | 1.48 | 349 | 2 | 2.03e-02 | 0.987 | FAILS | vs merged: 2.3e-02 / 0.993; warmup+compile 16s; dynamo frames {'calls_captured': 264, 'unique_graphs': 6}; recompile counters {}; |
| 3_fused_triton | 6.82 | 13298 | 99 / 422 | 1.67 | 386 | 2 | 2.14e-02 | 0.983 | FAILS | vs merged: 1.6e-02 / 0.990; warmup+compile 4s; |
| 3b_fused_plus_compile | 7.14 | 13922 | 94 / 392 | 1.67 | 299 | 2 | 2.44e-02 | 0.987 | FAILS | vs merged: 2.1e-02 / 0.987; warmup+compile 21s; dynamo {'calls_captured': 177, 'unique_graphs': 4}, recompiles {}; |
| 4_graphs | 9.06 | 17667 | 78 / 318 | 1.42 | 299 | 2 | 2.63e-02 | 0.983 | FAILS | vs merged: 1.9e-02 / 0.983; capture 29s; warmup+compile 2s; dynamo {'calls_captured': 177, 'unique_graphs': 4}, recompiles {}; CUDA graphs, 32 right-padded buckets (multiples of 256 to 8192), pooling reads real rows only; batch-1 latency path; KEPT. |
| 5_batch32k | 8.91 | 17379 | nan / nan | 3.46 | 162 | 2 | 2.47e-02 | 0.983 | FAILS | vs merged: 2.2e-02 / 0.983; warmup+compile 110s; dynamo {'calls_captured': 41, 'unique_graphs': 3}, recompiles {}; same, token budget 32768: level with graphs-only (9.06) and 1.25x over the same config unbatched without graphs (7.14); 3.5 GiB peak. Batched + graphed was not tested. |
| 5_batch16k | 4.79 | 9332 | nan / nan | 2.29 | 102 | 2 | 2.20e-02 | 0.987 | FAILS | vs merged: 2.1e-02 / 0.987; warmup+compile 135s; dynamo {'calls_captured': 1574, 'unique_graphs': 5}, recompiles {}; repeat 0 took 869 s (pathological compile), repeat 1 alone is 9.23 traces/s, so this mean is not meaningful. |

Notes. Speed-ups are read against the 4.17 traces/s baseline (`bench_baseline.md`). 'FAILS' is the spec's exact-output rule (1e-3 and 99% argmax); bf16 merging changes rounding, so parity is judged on validation accuracy instead (`merge_val_check.md`, `graphs_val_check.md`). Batch rows run without CUDA graphs; batched + graphed was not tested. kernels/trace counts kernels, not launches. 2 repeats per row. Summary: `throughput_summary.md`.
