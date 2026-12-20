# Baselines (Day-1)
Values: point (95% CI), bootstrap over groups (task groups; trace_id for ood), 1,000 resamples, seed 0. `cut_gold` rows (gold step hidden by the 8k cut) are excluded from every headline number and reported at the end. Uniform's ties are scored as expected value under random tie-breaking (Hit@1 = 1/(n+1) per row), not as 'always step 1'. W&W / WWP are out of domain (test only; WWP and W&W gold is never 'none'). Position prior for ood sources uses the pooled in-domain prior, so it spends P(none) ≈ 0.35 on a class that never occurs there.
Sizes (headline): APB val: 98 rows/20 groups (fe), 598 rows/20 groups (se); APB test: 198 rows/40 groups (fe), 1000 rows/40 groups (se); CTB val: 78 rows/41 groups (fe), 952 rows/41 groups (se); CTB test: 187 rows/82 groups (fe), 2158 rows/82 groups (se); W&W (ood) test: 174 rows/174 groups (fe); WWP (ood) test: 311 rows/311 groups (fe)
## first_error_step: Hit@1
| baseline | APB val | APB test | CTB val | CTB test | W&W (ood) test | WWP (ood) test |
|---|---|---|---|---|---|---|
| Uniform | 0.19 (0.14–0.24) | 0.19 (0.16–0.22) | 0.05 (0.04–0.05) | 0.05 (0.05–0.05) | 0.09 (0.08–0.09) | 0.03 (0.03–0.03) |
| Position prior | 0.29 (0.16–0.41) | 0.33 (0.25–0.41) | 0.29 (0.18–0.42) | 0.27 (0.18–0.35) | 0.00 (0.00–0.00) | 0.00 (0.00–0.00) |
| TF-IDF+LR | 0.45 (0.32–0.58) | 0.50 (0.43–0.58) | 0.35 (0.23–0.47) | 0.29 (0.22–0.38) | 0.11 (0.07–0.16) | 0.00 (0.00–0.00) |
| Floor (always none / base rate) | 0.29 (0.18–0.42) | 0.42 (0.34–0.51) | 0.29 (0.18–0.42) | 0.27 (0.18–0.35) | 0.00 (0.00–0.00) | 0.00 (0.00–0.00) |

## first_error_step: within ±2 steps (none exact-only)
| baseline | APB val | APB test | CTB val | CTB test | W&W (ood) test | WWP (ood) test |
|---|---|---|---|---|---|---|
| Uniform | 0.40 (0.34–0.46) | 0.38 (0.34–0.41) | 0.18 (0.15–0.21) | 0.19 (0.17–0.21) | 0.37 (0.35–0.40) | 0.15 (0.15–0.15) |
| Position prior | 0.33 (0.20–0.46) | 0.35 (0.27–0.43) | 0.29 (0.18–0.42) | 0.27 (0.18–0.35) | 0.00 (0.00–0.00) | 0.00 (0.00–0.00) |
| TF-IDF+LR | 0.50 (0.37–0.64) | 0.58 (0.50–0.66) | 0.40 (0.28–0.52) | 0.31 (0.23–0.40) | 0.39 (0.31–0.46) | 0.00 (0.00–0.00) |
| Floor (always none / base rate) | 0.29 (0.18–0.42) | 0.42 (0.34–0.51) | 0.29 (0.18–0.42) | 0.27 (0.18–0.35) | 0.00 (0.00–0.00) | 0.00 (0.00–0.00) |

## first_error_step: accuracy on traces with an error step
| baseline | APB val | APB test | CTB val | CTB test | W&W (ood) test | WWP (ood) test |
|---|---|---|---|---|---|---|
| Uniform | 0.17 (0.12–0.21) | 0.15 (0.13–0.18) | 0.05 (0.04–0.05) | 0.05 (0.05–0.05) | 0.09 (0.08–0.09) | 0.03 (0.03–0.03) |
| Position prior | 0.17 (0.06–0.30) | 0.14 (0.08–0.22) | 0.00 (0.00–0.00) | 0.00 (0.00–0.00) | 0.00 (0.00–0.00) | 0.00 (0.00–0.00) |
| TF-IDF+LR | 0.39 (0.23–0.55) | 0.37 (0.25–0.50) | 0.16 (0.07–0.28) | 0.15 (0.09–0.22) | 0.11 (0.07–0.16) | 0.00 (0.00–0.00) |
| Floor (always none / base rate) | 0.04 (0.01–0.08) | 0.03 (0.01–0.05) | 0.00 (0.00–0.00) | 0.00 (0.00–0.00) | 0.00 (0.00–0.00) | 0.00 (0.00–0.00) |

## first_error_step: accuracy on clean traces (gold none)
| baseline | APB val | APB test | CTB val | CTB test |
|---|---|---|---|---|
| Uniform | 0.24 (0.14–0.34) | 0.23 (0.18–0.28) | 0.04 (0.03–0.06) | 0.05 (0.04–0.05) |
| Position prior | 0.55 (0.27–0.85) | 0.56 (0.38–0.76) | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) |
| TF-IDF+LR | 0.59 (0.33–0.85) | 0.67 (0.53–0.80) | 0.78 (0.65–0.93) | 0.68 (0.49–0.86) |
| Floor (always none / base rate) | 0.88 (0.75–1.00) | 0.91 (0.87–0.96) | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) |

## first_error_step: how often 'none' is predicted
| baseline | APB val | APB test | CTB val | CTB test | W&W (ood) test | WWP (ood) test |
|---|---|---|---|---|---|---|
| Uniform | 0.19 (0.14–0.24) | 0.19 (0.16–0.22) | 0.05 (0.04–0.05) | 0.05 (0.05–0.05) | 0.09 (0.08–0.09) | 0.03 (0.03–0.03) |
| Position prior | 0.70 (0.57–0.83) | 0.71 (0.58–0.82) | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) |
| TF-IDF+LR | 0.51 (0.38–0.66) | 0.53 (0.42–0.63) | 0.65 (0.54–0.74) | 0.62 (0.52–0.71) | 0.00 (0.00–0.00) | 1.00 (1.00–1.00) |
| Floor (always none / base rate) | 0.93 (0.89–0.97) | 0.95 (0.92–0.97) | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) |

## step_is_error: AUROC
| baseline | APB val | APB test | CTB val | CTB test |
|---|---|---|---|---|
| Uniform | 0.50 (0.50–0.50) | 0.50 (0.50–0.50) | 0.50 (0.50–0.50) | 0.50 (0.50–0.50) |
| Position prior | n/a | n/a | n/a | n/a |
| TF-IDF+LR | 0.86 (0.77–0.91) | 0.83 (0.78–0.88) | 0.89 (0.86–0.91) | 0.82 (0.79–0.85) |
| Floor (always none / base rate) | 0.50 (0.50–0.50) | 0.50 (0.50–0.50) | 0.50 (0.50–0.50) | 0.50 (0.50–0.50) |

## step_is_error: PR-AUC
| baseline | APB val | APB test | CTB val | CTB test |
|---|---|---|---|---|
| Uniform | 0.49 (0.37–0.61) | 0.47 (0.39–0.54) | 0.35 (0.28–0.43) | 0.34 (0.30–0.38) |
| Position prior | n/a | n/a | n/a | n/a |
| TF-IDF+LR | 0.84 (0.70–0.92) | 0.83 (0.75–0.88) | 0.77 (0.68–0.85) | 0.69 (0.63–0.74) |
| Floor (always none / base rate) | 0.49 (0.37–0.61) | 0.47 (0.39–0.54) | 0.35 (0.28–0.43) | 0.34 (0.30–0.38) |

## step_is_error: accuracy at 0.5
| baseline | APB val | APB test | CTB val | CTB test |
|---|---|---|---|---|
| Uniform | 0.49 (0.37–0.61) | 0.47 (0.39–0.54) | 0.35 (0.28–0.43) | 0.34 (0.30–0.38) |
| Position prior | n/a | n/a | n/a | n/a |
| TF-IDF+LR | 0.78 (0.70–0.84) | 0.75 (0.70–0.79) | 0.78 (0.74–0.81) | 0.76 (0.72–0.79) |
| Floor (always none / base rate) | 0.51 (0.39–0.63) | 0.53 (0.46–0.61) | 0.65 (0.57–0.72) | 0.66 (0.62–0.70) |

## Calibration, first_error_step (test; NLL / Brier / top-label ECE, 10 bins)
| baseline | APB | CTB | W&W (ood) | WWP (ood) |
|---|---|---|---|---|
| Uniform | 1.93 / 0.81 / 0.00 | 3.12 / 0.95 / 0.00 | 2.61 / 0.91 / 0.00 | 3.43 / 0.97 / 0.00 |
| Position prior | 1.84 / 0.78 / 0.09 | 2.83 / 0.90 / 0.04 | 3.05 / 1.05 / 0.35 | 3.93 / 1.10 / 0.35 |
| TF-IDF+LR | 1.35 / 0.64 / 0.05 | 2.45 / 0.86 / 0.09 | 3.71 / 1.05 / 0.36 | 4.33 / 1.33 / 0.59 |
| Floor (always none / base rate) | 1.77 / 0.76 / 0.08 | 2.91 / 0.96 / 0.23 | 3.21 / 1.18 / 0.50 | 4.09 / 1.23 / 0.50 |

## Calibration, step_is_error (test; NLL / Brier / top-label ECE, 10 bins)
| baseline | APB | CTB |
|---|---|---|
| Uniform | 0.69 / 0.25 / 0.03 | 0.69 / 0.25 / 0.16 |
| Position prior | n/a / n/a / n/a | n/a / n/a / n/a |
| TF-IDF+LR | 0.50 / 0.17 / 0.03 | 0.48 / 0.16 / 0.02 |
| Floor (always none / base rate) | 0.69 / 0.25 / 0.00 | 0.64 / 0.22 / 0.00 |

(Floor's probabilities are arbitrary by construction; its NLL/ECE are not informative. TF-IDF+LR temperatures were tuned on val, so its val calibration is slightly optimistic; test is untouched.)

## cut_gold rows (test only, excluded above): first_error_step Hit@1
| baseline | APB test | CTB test | W&W (ood) test | WWP (ood) test |
|---|---|---|---|---|
| Uniform | n/a | n/a | 0.01 (0.01–0.01) | n/a |
| Position prior | n/a | n/a | 0.00 (0.00–0.00) | n/a |
| TF-IDF+LR | n/a | n/a | 0.00 (0.00–0.00) | n/a |
| Floor (always none / base rate) | n/a | n/a | 0.00 (0.00–0.00) | n/a |

Rows: APB: 0; CTB: 0; W&W (ood): 7 rows/7 groups; WWP (ood): 0
