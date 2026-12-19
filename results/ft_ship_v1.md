# F-ft one-shot test (19 Dec, scripts/ft_ship.py test)

F-ft = F recipe on the fine-tuned layer-12 features (LoRA, step 600, seed 0). Same test rows and metrics as final_ship.md; F recomputed and checked equal to its stored numbers. Differences are F-ft minus F, 95% paired group-bootstrap CI (2000 resamples, same resamples for both models; groups = task group in-domain, trace OOD). Point (95% CI) elsewhere.

## Points

| test set | metric | F | F-ft |
|---|---|---|---|
| AgentProcessBench | first-error Hit@1, overall | 0.48 (0.41-0.56) | 0.45 (0.38-0.53) |
| AgentProcessBench | first-error Hit@1, error traces | 0.37 (0.26-0.49) | 0.34 (0.23-0.47) |
| AgentProcessBench | step AUROC | 0.89 (0.85-0.92) | 0.89 (0.86-0.92) |
| AgentProcessBench | first-error NLL | 1.476 | 1.455 |
| CodeTraceBench | first-error Hit@1, overall | 0.38 (0.30-0.46) | 0.41 (0.33-0.49) |
| CodeTraceBench | first-error Hit@1, error traces | 0.26 (0.18-0.35) | 0.30 (0.22-0.39) |
| CodeTraceBench | step AUROC | 0.86 (0.84-0.88) | 0.86 (0.84-0.89) |
| CodeTraceBench | first-error NLL | 2.007 | 1.931 |
| Who&When test half (n=87) | which-step Hit@1 (gate off) | 0.30 (0.21-0.40) | 0.29 (0.20-0.39) |
| Who&When test half | gated first-error Hit@1 | 0.30 (0.21-0.40) | 0.29 (0.20-0.39) |
| Who&When Pro test half (n=171) | which-step Hit@1 (gate off) | 0.44 (0.36-0.51) | 0.46 (0.38-0.53) |
| Who&When Pro test half | gated first-error Hit@1 | 0.44 (0.36-0.51) | 0.46 (0.38-0.53) |

## Paired differences F-ft - F

| test set | metric | difference [95% CI] |
|---|---|---|
| AgentProcessBench | first-error Hit@1 overall | -0.035 [-0.090, +0.010] |
| AgentProcessBench | Hit@1 error traces | -0.027 [-0.102, +0.041] |
| AgentProcessBench | Hit@1 clean traces (gate) | -0.046 [-0.096, -0.011] |
| AgentProcessBench | first-error NLL (lower is better) | -0.021 [-0.081, +0.045] |
| AgentProcessBench | none-rate | -0.025 [-0.055, +0.005] |
| AgentProcessBench | gate AUROC | +0.016 [-0.003, +0.034] |
| AgentProcessBench | step AUROC | +0.005 [-0.001, +0.010] |
| CodeTraceBench | first-error Hit@1 overall | +0.032 [+0.000, +0.071] |
| CodeTraceBench | Hit@1 error traces | +0.036 [-0.008, +0.088] |
| CodeTraceBench | Hit@1 clean traces (gate) | +0.020 [+0.000, +0.070] |
| CodeTraceBench | first-error NLL (lower is better) | -0.076 [-0.132, -0.021] |
| CodeTraceBench | none-rate | -0.037 [-0.068, -0.009] |
| CodeTraceBench | gate AUROC | +0.013 [-0.007, +0.032] |
| CodeTraceBench | step AUROC | +0.004 [+0.001, +0.008] |
| Who&When test half | which-step Hit@1 | -0.011 [-0.057, +0.023] |
| Who&When Pro test half | which-step Hit@1 | +0.018 [-0.035, +0.076] |

## Conformal coverage and size on in-domain test, F-ft thresholds (calibrated on val)

| source | target | coverage | mean size | median | singleton | n |
|---|---|---|---|---|---|---|
| agentprocessbench | 0.8 | 0.783 | 2.34 | 2 | 0.19 | 198 |
| agentprocessbench | 0.9 | 0.894 | 3.92 | 4 | 0.07 | 198 |
| codetracebench | 0.8 | 0.797 | 4.07 | 4 | 0.03 | 187 |
| codetracebench | 0.9 | 0.904 | 8.13 | 8 | 0.00 | 187 |

## Decision

Rule: ship F-ft as default unless worse than F with a CI excluding zero on Hit@1 or step AUROC on any test set. Result: **F-ft is the default**.
