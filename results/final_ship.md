# Final model F: test results (19 Dec)

F = frozen Kev-0.8B layer-12 features + TF-IDF, LR heads, trained on in-domain train + all Who&When / Who&When Pro **dev-half** traces (x7). A = same recipe, in-domain train only. Point (95% group-bootstrap CI). OOD groups are traces.

OOD test halves contain only traces with an error, so the gate (clean-trace detection) is not tested there. Constant = best single step on the dev halves {"who_and_when": 2, "who_and_when_pro": 3}. The in-domain test was also scored earlier with the in-domain-only model (A); the OOD test halves are scored here for the first time.

## Headline

| test set | metric | F | A | TF-IDF+LR | Jev | best const (dev) |
|---|---|---|---|---|---|---|
| AgentProcessBench (in-domain) | first-error Hit@1, error traces | 0.37 (0.26-0.49) | 0.34 (0.23-0.47) | 0.37 (0.25-0.50) | 0.48 (0.38-0.58) | - |
| AgentProcessBench (in-domain) | first-error Hit@1, overall | 0.48 (0.41-0.56) | 0.46 (0.39-0.53) | 0.50 (0.43-0.58) | 0.46 (0.38-0.56) | - |
| AgentProcessBench (in-domain) | step AUROC | 0.89 (0.85-0.92) | 0.89 (0.85-0.92) | 0.83 (0.78-0.88) | 0.82 (0.78-0.86) | - |
| CodeTraceBench (in-domain) | first-error Hit@1, error traces | 0.26 (0.18-0.35) | 0.26 (0.18-0.34) | 0.15 (0.09-0.22) | 0.12 (0.07-0.17) | - |
| CodeTraceBench (in-domain) | first-error Hit@1, overall | 0.38 (0.30-0.46) | 0.39 (0.31-0.47) | 0.29 (0.22-0.38) | 0.10 (0.06-0.15) | - |
| CodeTraceBench (in-domain) | step AUROC | 0.86 (0.84-0.88) | 0.86 (0.84-0.88) | 0.82 (0.79-0.85) | 0.71 (0.68-0.75) | - |
| Who&When test half (OOD) (n=87) | which-step Hit@1 (gate off) | 0.30 (0.21-0.40) | 0.13 (0.07-0.21) | 0.11 (0.06-0.18) | 0.25 (0.16-0.34) | 0.21 (0.13-0.29) |
| Who&When test half (OOD) | gated first-error Hit@1 | 0.30 (0.21-0.40) | 0.11 (0.06-0.20) | 0.11 (0.06-0.20) | 0.22 (0.14-0.31) | 0.21 (0.13-0.29) |
| Who&When Pro test half (OOD) (n=171) | which-step Hit@1 (gate off) | 0.44 (0.36-0.51) | 0.12 (0.08-0.17) | 0.05 (0.02-0.09) | 0.26 (0.19-0.33) | 0.12 (0.07-0.17) |
| Who&When Pro test half (OOD) | gated first-error Hit@1 | 0.44 (0.36-0.51) | 0.02 (0.00-0.05) | 0.00 (0.00-0.00) | 0.25 (0.19-0.31) | 0.12 (0.07-0.17) |

## In-domain detail (test; error traces / clean traces)

| source | method | Hit@1 overall | acc_err | acc_clean | within ±2 | step AUROC | ECE |
|---|---|---|---|---|---|---|---|
| agentprocessbench | F | 0.48 (0.41-0.56) | 0.37 (0.26-0.49) | 0.63 (0.48-0.77) | 0.59 (0.52-0.65) | 0.89 (0.85-0.92) | 0.10 (0.08-0.20) |
| agentprocessbench | A | 0.46 (0.39-0.53) | 0.34 (0.23-0.47) | 0.61 (0.47-0.74) | 0.56 (0.48-0.63) | 0.89 (0.85-0.92) | 0.11 (0.09-0.18) |
| agentprocessbench | TF-IDF+LR | 0.50 (0.43-0.58) | 0.37 (0.25-0.50) | 0.67 (0.53-0.80) | 0.58 (0.50-0.66) | 0.83 (0.78-0.88) | 0.05 (0.04-0.15) |
| agentprocessbench | Jev | 0.46 (0.38-0.56) | 0.48 (0.38-0.58) | 0.45 (0.28-0.61) | 0.64 (0.56-0.72) | 0.82 (0.78-0.86) | 0.22 (0.15-0.33) |
| codetracebench | F | 0.38 (0.30-0.46) | 0.26 (0.18-0.35) | 0.70 (0.54-0.82) | 0.43 (0.34-0.51) | 0.86 (0.84-0.88) | 0.06 (0.05-0.15) |
| codetracebench | A | 0.39 (0.31-0.47) | 0.26 (0.18-0.34) | 0.74 (0.61-0.85) | 0.45 (0.37-0.54) | 0.86 (0.84-0.88) | 0.06 (0.04-0.14) |
| codetracebench | TF-IDF+LR | 0.29 (0.22-0.38) | 0.15 (0.09-0.22) | 0.68 (0.49-0.86) | 0.31 (0.23-0.40) | 0.82 (0.79-0.85) | 0.09 (0.06-0.17) |
| codetracebench | Jev | 0.10 (0.06-0.15) | 0.12 (0.07-0.17) | 0.06 (0.00-0.15) | 0.22 (0.17-0.28) | 0.71 (0.68-0.75) | 0.74 (0.69-0.79) |

## OOD test halves, detail (gated: Hit@1, within ±2, ECE)

| source | method | gated Hit@1 | within ±2 | ECE | which-step Hit@1 |
|---|---|---|---|---|---|
| who_and_when | F | 0.30 (0.21-0.40) | 0.61 (0.52-0.71) | 0.11 (0.08-0.21) | 0.30 (0.21-0.40) |
| who_and_when | A | 0.11 (0.06-0.20) | 0.34 (0.24-0.45) | 0.33 (0.26-0.39) | 0.13 (0.07-0.21) |
| who_and_when | TF-IDF+LR | 0.11 (0.06-0.20) | 0.44 (0.33-0.54) | 0.36 (0.30-0.42) | 0.11 (0.06-0.18) |
| who_and_when | Jev | 0.22 (0.14-0.31) | 0.59 (0.48-0.69) | 0.38 (0.30-0.48) | 0.25 (0.16-0.34) |
| who_and_when_pro | F | 0.44 (0.36-0.51) | 0.64 (0.56-0.70) | 0.06 (0.06-0.15) | 0.44 (0.36-0.51) |
| who_and_when_pro | A | 0.02 (0.00-0.05) | 0.03 (0.01-0.05) | 0.62 (0.58-0.66) | 0.12 (0.08-0.17) |
| who_and_when_pro | TF-IDF+LR | 0.00 (0.00-0.00) | 0.00 (0.00-0.00) | 0.59 (0.59-0.60) | 0.05 (0.02-0.09) |
| who_and_when_pro | Jev | 0.25 (0.19-0.31) | 0.47 (0.39-0.54) | 0.32 (0.26-0.38) | 0.26 (0.19-0.33) |

## Checks

- A refit vs stored A predictions, max abs diff: 0.00e+00
- Leak checks: {"who_and_when_task_text_shared_dev_test": 0, "who_and_when_pro_task_text_shared_dev_test": 0, "test_half_states_identical_to_train_val_dev_states": 0}
