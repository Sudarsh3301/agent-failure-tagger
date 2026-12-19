# F-ft one-shot test (19 Dec, scripts/ft_ship.py test)

F-ft = F recipe on the fine-tuned layer-12 features (LoRA ft_full_s0 last, seed 0; heads C=0.3, gate C=0.003, hidden weight 0.05). Same test rows and metrics as final_ship.md; F recomputed and checked equal to its stored numbers. Differences are F-ft minus F, 95% paired group-bootstrap CI (2000 resamples, same resamples for both models; groups = task group in-domain, trace OOD). Point (95% CI) elsewhere.

## Points

| test set | metric | F | F-ft |
|---|---|---|---|
| AgentProcessBench | first-error Hit@1, overall | 0.48 (0.41-0.56) | 0.48 (0.41-0.56) |
| AgentProcessBench | first-error Hit@1, error traces | 0.37 (0.26-0.49) | 0.36 (0.26-0.48) |
| AgentProcessBench | step AUROC | 0.89 (0.85-0.92) | 0.89 (0.86-0.92) |
| AgentProcessBench | first-error NLL | 1.476 | 1.323 |
| CodeTraceBench | first-error Hit@1, overall | 0.38 (0.30-0.46) | 0.45 (0.37-0.53) |
| CodeTraceBench | first-error Hit@1, error traces | 0.26 (0.18-0.35) | 0.35 (0.26-0.44) |
| CodeTraceBench | step AUROC | 0.86 (0.84-0.88) | 0.87 (0.85-0.89) |
| CodeTraceBench | first-error NLL | 2.007 | 1.805 |
| Who&When test half (n=87) | which-step Hit@1 (gate off) | 0.30 (0.21-0.40) | 0.30 (0.21-0.40) |
| Who&When test half | gated first-error Hit@1 | 0.30 (0.21-0.40) | 0.30 (0.21-0.40) |
| Who&When Pro test half (n=171) | which-step Hit@1 (gate off) | 0.44 (0.36-0.51) | 0.49 (0.42-0.56) |
| Who&When Pro test half | gated first-error Hit@1 | 0.44 (0.36-0.51) | 0.49 (0.42-0.56) |

## Paired differences F-ft - F

| test set | metric | difference [95% CI] |
|---|---|---|
| AgentProcessBench | first-error Hit@1 overall | +0.000 [-0.055, +0.046] |
| AgentProcessBench | Hit@1 error traces | -0.009 [-0.080, +0.054] |
| AgentProcessBench | Hit@1 clean traces (gate) | +0.011 [-0.050, +0.067] |
| AgentProcessBench | first-error NLL (lower is better) | -0.154 [-0.245, -0.066] |
| AgentProcessBench | none-rate | -0.015 [-0.046, +0.020] |
| AgentProcessBench | gate AUROC | +0.044 [+0.016, +0.074] |
| AgentProcessBench | step AUROC | +0.006 [-0.001, +0.015] |
| CodeTraceBench | first-error Hit@1 overall | +0.075 [+0.021, +0.132] |
| CodeTraceBench | Hit@1 error traces | +0.088 [+0.017, +0.161] |
| CodeTraceBench | Hit@1 clean traces (gate) | +0.040 [-0.033, +0.135] |
| CodeTraceBench | first-error NLL (lower is better) | -0.202 [-0.263, -0.143] |
| CodeTraceBench | none-rate | -0.027 [-0.076, +0.024] |
| CodeTraceBench | gate AUROC | +0.031 [+0.006, +0.060] |
| CodeTraceBench | step AUROC | +0.012 [+0.005, +0.018] |
| Who&When test half | which-step Hit@1 | +0.000 [-0.069, +0.069] |
| Who&When Pro test half | which-step Hit@1 | +0.047 [-0.018, +0.117] |

## Conformal coverage and size on in-domain test, F-ft thresholds (calibrated on val)

| source | target | coverage | mean size | median | singleton | n |
|---|---|---|---|---|---|---|
| agentprocessbench | 0.8 | 0.768 | 2.08 | 2 | 0.27 | 198 |
| agentprocessbench | 0.9 | 0.944 | 3.76 | 3 | 0.06 | 198 |
| codetracebench | 0.8 | 0.765 | 3.24 | 3 | 0.07 | 187 |
| codetracebench | 0.9 | 0.914 | 6.99 | 7 | 0.00 | 187 |

## Decision

Rule: ship F-ft as default unless worse than F with a CI excluding zero on Hit@1 or step AUROC on any test set. Result: **F-ft is the default**.
