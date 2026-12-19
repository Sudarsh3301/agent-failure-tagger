# Conformal first-error sets (19 Dec)

Frozen model F (artifacts/tagger). Set over {none, step 1..n}. APS = deterministic adaptive prediction set (cumulative mass, top-1 always included); LAC = threshold on p(gold). First-k = smallest 'first k steps' set (+ 'none' in-domain) reaching the same finite-sample calibration coverage level.
**In-domain:** calibrated on in-domain VAL (pooled over both sources, n=176), evaluated on in-domain TEST per source. This re-uses the test split for a post-hoc calibration of the frozen model (F was not tuned on it, but test was scored before).
**OOD:** F was trained on the dev halves, so calibration uses out-of-fold dev predictions of probe_p2 V3 5-fold models (n=227; fold models see 4/5 of dev, F sees all of it, so F is somewhat stronger than the calibration models: coverage on test may exceed target). Gate off, 'none' removed, never gold. Calibrated per source, evaluated on the TEST halves with F.

Top-1 Hit@1 on the evaluated rows: agentprocessbench 0.48, codetracebench 0.38, who_and_when 0.30, who_and_when_pro 0.44

## In-domain, pooled val calibration

| source | target | method | n | coverage | mean size | median size | singleton | cov err/clean |
|---|---|---|---|---|---|---|---|---|
| agentprocessbench | 80% | APS | 198 | 0.77 | 3.43 | 3 | 0.30 | 0.73/0.83 |
| agentprocessbench | 80% | LAC | 198 | 0.79 | 2.88 | 3 | 0.12 | 0.72/0.87 |
| agentprocessbench | 80% | first-k (k=9) | 198 | 0.95 | 6.85 | 7 | 0.00 | 0.92/1.00 |
| codetracebench | 80% | APS | 187 | 0.87 | 7.84 | 7 | 0.02 | 0.82/0.98 |
| codetracebench | 80% | LAC | 187 | 0.72 | 3.08 | 3 | 0.07 | 0.64/0.94 |
| codetracebench | 80% | first-k (k=9) | 187 | 0.66 | 9.98 | 10 | 0.00 | 0.54/1.00 |
| agentprocessbench | 90% | APS | 198 | 0.89 | 5.16 | 4 | 0.18 | 0.92/0.85 |
| agentprocessbench | 90% | LAC | 198 | 0.94 | 4.68 | 4 | 0.05 | 0.95/0.94 |
| agentprocessbench | 90% | first-k (k=14) | 198 | 0.98 | 7.89 | 7 | 0.00 | 0.97/1.00 |
| codetracebench | 90% | APS | 187 | 0.96 | 13.47 | 12 | 0.00 | 0.95/1.00 |
| codetracebench | 90% | LAC | 187 | 0.90 | 6.95 | 7 | 0.00 | 0.86/1.00 |
| codetracebench | 90% | first-k (k=14) | 187 | 0.77 | 14.50 | 15 | 0.00 | 0.69/1.00 |

## In-domain, per-source val calibration (variant)

| source | target | method | n | coverage | mean size | median size | singleton | cov err/clean |
|---|---|---|---|---|---|---|---|---|
| agentprocessbench | 80% | APS | 198 | 0.87 | 4.53 | 4 | 0.21 | 0.88/0.85 |
| agentprocessbench | 80% | LAC | 198 | 0.78 | 2.76 | 3 | 0.13 | 0.71/0.87 |
| agentprocessbench | 80% | first-k (k=5) | 198 | 0.87 | 5.04 | 6 | 0.00 | 0.77/1.00 |
| codetracebench | 80% | APS | 187 | 0.78 | 5.66 | 5 | 0.06 | 0.71/0.96 |
| codetracebench | 80% | LAC | 187 | 0.78 | 4.17 | 4 | 0.02 | 0.72/0.94 |
| codetracebench | 80% | first-k (k=15) | 187 | 0.79 | 15.23 | 16 | 0.00 | 0.71/1.00 |
| agentprocessbench | 90% | APS | 198 | 0.93 | 6.67 | 6 | 0.11 | 0.98/0.86 |
| agentprocessbench | 90% | LAC | 198 | 0.92 | 4.20 | 4 | 0.08 | 0.92/0.93 |
| agentprocessbench | 90% | first-k (k=9) | 198 | 0.95 | 6.85 | 7 | 0.00 | 0.92/1.00 |
| codetracebench | 90% | APS | 187 | 0.95 | 10.72 | 10 | 0.00 | 0.93/1.00 |
| codetracebench | 90% | LAC | 187 | 0.92 | 8.70 | 9 | 0.00 | 0.89/1.00 |
| codetracebench | 90% | first-k (k=24) | 187 | 0.91 | 20.18 | 22 | 0.00 | 0.88/1.00 |

## OOD test halves (out-of-fold dev calibration)

| source | target | method | n | coverage | mean size | median size | singleton | cov err/clean |
|---|---|---|---|---|---|---|---|---|
| who_and_when | 80% | APS | 87 | 0.84 | 8.63 | 5 | 0.02 | - |
| who_and_when | 80% | LAC | 87 | 0.82 | 5.53 | 5 | 0.01 | - |
| who_and_when | 80% | first-k (k=13) | 87 | 0.92 | 9.44 | 10 | 0.00 | - |
| who_and_when_pro | 80% | APS | 171 | 0.91 | 11.66 | 12 | 0.03 | - |
| who_and_when_pro | 80% | LAC | 171 | 0.92 | 10.25 | 10 | 0.02 | - |
| who_and_when_pro | 80% | first-k (k=17) | 171 | 0.89 | 17.00 | 17 | 0.00 | - |
| who_and_when | 90% | APS | 87 | 0.89 | 10.93 | 6 | 0.00 | - |
| who_and_when | 90% | LAC | 87 | 0.94 | 10.53 | 8 | 0.00 | - |
| who_and_when | 90% | first-k (k=19) | 87 | 0.95 | 10.61 | 10 | 0.00 | - |
| who_and_when_pro | 90% | APS | 171 | 0.98 | 17.71 | 18 | 0.00 | - |
| who_and_when_pro | 90% | LAC | 171 | 0.98 | 16.68 | 17 | 0.00 | - |
| who_and_when_pro | 90% | first-k (k=22) | 171 | 0.96 | 22.00 | 22 | 0.00 | - |

