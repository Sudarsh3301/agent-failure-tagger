# v3 one-shot test look (20 Dec 2026, scripts/ft_ship_v3.py test)

v3 = fine-tuned layer-12 features, heads C=.3 / gate C=.003 / wh=.05, trained on in-domain train + ALL Who&When dev-half traces (folds 0-4) x7 + Who&When Pro train x1; Flag = model flag + last-2-steps text classifier (stack). v2 = the model shipped before (artifacts/tagger_ft_v2), same metric code. Differences are v3 minus v2 with 95% paired group bootstrap CIs (2000 resamples; groups = task group in-domain, trace for Who&When, task for Terminus2). 'no change' = CI includes 0.

## In-domain test, Start here (post-selection, 6th look)

Error traces only (gold step is not 'none' and visible), argmax over steps. Steps read = steps to read from the pick to the gold step (n_steps if the pick is after it); lower is better.

| source | n | metric | v2 | v3 | v3 - v2 [95% CI] | verdict |
|---|---|---|---|---|---|---|
| AgentProcessBench (APB) | 111 | Hit@1 | 0.505 [0.407, 0.607] | 0.495 [0.385, 0.610] | -0.009 [-0.064, +0.053] | no change |
| AgentProcessBench (APB) | 111 | Top-3 | 0.829 [0.750, 0.897] | 0.838 [0.774, 0.899] | +0.009 [-0.036, +0.056] | no change |
| AgentProcessBench (APB) | 111 | Start@2 | 0.631 [0.545, 0.720] | 0.613 [0.508, 0.716] | -0.018 [-0.081, +0.049] | no change |
| AgentProcessBench (APB) | 111 | steps read | 3.640 [2.826, 4.496] | 4.027 [3.062, 5.049] | +0.387 [-0.138, +0.925] | no change |
| CodeTraceBench (CTB) | 137 | Hit@1 | 0.489 [0.397, 0.587] | 0.453 [0.355, 0.567] | -0.036 [-0.096, +0.024] | no change |
| CodeTraceBench (CTB) | 137 | Top-3 | 0.723 [0.646, 0.807] | 0.701 [0.615, 0.795] | -0.022 [-0.066, +0.020] | no change |
| CodeTraceBench (CTB) | 137 | Start@2 | 0.540 [0.444, 0.641] | 0.518 [0.424, 0.629] | -0.022 [-0.083, +0.043] | no change |
| CodeTraceBench (CTB) | 137 | steps read | 7.934 [6.084, 9.875] | 8.190 [6.269, 10.023] | +0.255 [-0.858, +1.255] | no change |

## In-domain test, Flag AUROC (post-selection, 6th look)

v2 = gate alone. v3 stack = gate logit + TF-IDF on the last 2 steps + log n_steps + source one-hot (the shipped Flag; the stack variant was picked on val). Stack is trained per label.

| label | group | n (positives) | v2 gate | v3 gate alone | v3 stack | stack - v2 [95% CI] | verdict | stack - v3 gate [95% CI] |
|---|---|---|---|---|---|---|---|---|
| has_error | APB | 198 (111) | 0.771 [0.694, 0.840] | 0.753 [0.679, 0.818] | 0.767 [0.694, 0.831] | -0.003 [-0.024, +0.017] | no change | +0.015 [+0.003, +0.027] |
| has_error | CTB | 187 (137) | 0.759 [0.672, 0.835] | 0.714 [0.617, 0.794] | 0.702 [0.601, 0.787] | -0.057 [-0.097, -0.020] | worse | -0.012 [-0.029, +0.002] |
| has_error | pooled | 385 (248) | 0.766 [0.708, 0.818] | 0.736 [0.679, 0.788] | 0.751 [0.696, 0.802] | -0.015 [-0.038, +0.007] | no change | +0.015 [-0.001, +0.033] |
| run_failed | APB | 192 (91) | 0.742 [0.659, 0.811] | 0.736 [0.654, 0.805] | 0.783 [0.709, 0.846] | +0.042 [+0.003, +0.081] | better | +0.047 [+0.009, +0.091] |
| run_failed | CTB | 187 (112) | 0.698 [0.591, 0.794] | 0.697 [0.587, 0.796] | 0.838 [0.760, 0.909] | +0.140 [+0.049, +0.246] | better | +0.141 [+0.052, +0.241] |
| run_failed | pooled | 379 (203) | 0.721 [0.658, 0.780] | 0.716 [0.655, 0.775] | 0.817 [0.765, 0.864] | +0.096 [+0.044, +0.152] | better | +0.101 [+0.050, +0.154] |

## Who&When Pro test (alfagent excluded); matches a text baseline, not claimed as model skill

1237 traces scored (61 excluded duplicates of old Who&When Pro traces from local/rows/wwp2_exclude.json; 0 more dropped because the gold step is outside the 8192-token window). Rule = best train-fitted rule per framework (wwp2_train); TF-IDF = step-text TF-IDF + position/length + framework LR fitted on wwp2_train. Cells are Hit@1 / Start@2. v2 is context only (not trained on Who&When Pro train).

| framework | n | rule | rule | TF-IDF baseline | v3 | v2 (context) |
|---|---|---|---|---|---|---|
| debate | 83 | const=4 | 0.241 / 0.422 | 0.639 / 0.735 | 0.578 / 0.747 | 0.096 / 0.578 |
| dylan | 20 | const=5 | 0.150 / 0.350 | 0.400 / 0.650 | 0.400 / 0.450 | 0.050 / 0.200 |
| macnet | 57 | first | 0.596 / 1.000 | 0.754 / 0.754 | 0.719 / 0.789 | 0.544 / 0.596 |
| magentic-one | 155 | const=16 | 0.535 / 0.535 | 0.768 / 0.813 | 0.735 / 0.787 | 0.271 / 0.703 |
| mathchat | 178 | last | 0.770 / 0.770 | 0.837 / 0.837 | 0.888 / 0.927 | 0.163 / 0.781 |
| metagpt | 13 | first | 0.923 / 1.000 | 0.923 / 1.000 | 0.846 / 0.923 | 0.615 / 0.692 |
| smolagents | 731 | const=4 | 0.544 / 0.673 | 0.874 / 0.886 | 0.822 / 0.897 | 0.393 / 0.691 |
| ALL (pooled) | 1237 | - | 0.555 / 0.666 | 0.827 / 0.851 | 0.793 / 0.866 | 0.328 / 0.686 |

Pooled paired differences (bootstrap by trace):

| comparison | Hit@1 diff [95% CI] | verdict | Start@2 diff [95% CI] | verdict |
|---|---|---|---|---|
| v3 - rule | +0.238 [+0.209, +0.267] | better | +0.200 [+0.171, +0.227] | better |
| v3 - tfidf | -0.034 [-0.057, -0.011] | worse | +0.015 [-0.004, +0.033] | no change |
| v3 - v2 | +0.465 [+0.432, +0.497] | better | +0.180 [+0.151, +0.209] | better |
| tfidf - rule | +0.272 [+0.242, +0.300] | better | +0.185 [+0.157, +0.211] | better |

## Old Who&When test half (which-step, gate off)

| n | metric | v2 | v3 | v3 - v2 [95% CI] | verdict |
|---|---|---|---|---|---|
| 87 | Hit@1 | 0.299 [0.207, 0.402] | 0.207 [0.126, 0.287] | -0.092 [-0.184, +0.000] | no change |
| 87 | Top-3 | 0.586 [0.483, 0.690] | 0.471 [0.379, 0.575] | -0.115 [-0.207, -0.023] | worse |
| 87 | Start@2 | 0.483 [0.379, 0.586] | 0.402 [0.299, 0.506] | -0.080 [-0.218, +0.046] | no change |
| 87 | steps read | 11.414 [7.114, 16.288] | 10.092 [7.068, 13.565] | -1.322 [-4.989, +1.345] | no change |

## Terminus2, zero-shot (never trained or tuned on)

Rows per subset: {'all': 5825, 'tasks seen with other agents': 5248, 'new tasks': 577}. Same metrics as results/t2_eval.md. Point (95% CI).

| model | subset | first-error Hit@1 (gate on) | which-step Hit@1 (gate off) | first-error NLL | step AUROC |
|---|---|---|---|---|---|
| v2 | all | 0.15 (0.09-0.21) | 0.27 (0.20-0.35) | 3.230 | 0.78 (0.75-0.82) |
| v2 | tasks seen with other agents | 0.15 (0.09-0.21) | 0.25 (0.19-0.33) | 3.288 | 0.79 (0.75-0.82) |
| v2 | new tasks | 0.19 (0.05-0.35) | 0.43 (0.17-0.70) | 2.774 | 0.77 (0.68-0.85) |
| v3 | all | 0.20 (0.14-0.27) | 0.28 (0.21-0.34) | 3.296 | 0.78 (0.75-0.82) |
| v3 | tasks seen with other agents | 0.18 (0.12-0.25) | 0.27 (0.20-0.34) | 3.361 | 0.79 (0.75-0.82) |
| v3 | new tasks | 0.38 (0.16-0.62) | 0.38 (0.16-0.62) | 2.785 | 0.77 (0.68-0.85) |

Paired v3 - v2 [95% CI]:

| subset | metric | v3 - v2 | verdict |
|---|---|---|---|
| all | hit1_gate_on | +0.054 [+0.006, +0.103] | better |
| all | hit1_gate_off | +0.005 [-0.038, +0.048] | no change |
| all | step_auroc | +0.000 [-0.000, +0.001] | no change |
| tasks seen with other agents | hit1_gate_on | +0.036 [-0.006, +0.084] | no change |
| tasks seen with other agents | hit1_gate_off | +0.012 [-0.032, +0.059] | no change |
| tasks seen with other agents | step_auroc | +0.000 [-0.000, +0.001] | no change |
| new tasks | hit1_gate_on | +0.190 [-0.048, +0.421] | no change |
| new tasks | hit1_gate_off | -0.048 [-0.222, +0.105] | no change |
| new tasks | step_auroc | +0.002 [+0.000, +0.005] | better |

## v3 vs v3a (first v3, dev folds 1-4 only): old Who&When test half (which-step) and Terminus2

| set | metric | v3a | v3 | v3 - v3a [95% CI] | verdict |
|---|---|---|---|---|---|
| old Who&When (n=87) | Hit@1 | 0.172 [0.103, 0.253] | 0.207 [0.126, 0.287] | +0.034 [-0.011, +0.092] | no change |
| old Who&When (n=87) | Top-3 | 0.494 [0.391, 0.598] | 0.471 [0.379, 0.575] | -0.023 [-0.092, +0.034] | no change |
| old Who&When (n=87) | Start@2 | 0.345 [0.241, 0.448] | 0.402 [0.299, 0.506] | +0.057 [-0.011, +0.138] | no change |
| old Who&When (n=87) | steps read | 11.276 [8.103, 14.956] | 10.092 [7.068, 13.565] | -1.184 [-2.333, -0.207] | better |
| Terminus2 all | hit1_gate_on | 0.156 | 0.204 | +0.048 [+0.011, +0.089] | better |
| Terminus2 all | hit1_gate_off | 0.220 | 0.280 | +0.059 [+0.021, +0.102] | better |
| Terminus2 all | step_auroc | 0.785 | 0.785 | +0.000 [-0.000, +0.000] | no change |
| Terminus2 tasks seen with other agents | hit1_gate_on | 0.127 | 0.182 | +0.055 [+0.018, +0.096] | better |
| Terminus2 tasks seen with other agents | hit1_gate_off | 0.200 | 0.267 | +0.067 [+0.025, +0.112] | better |
| Terminus2 tasks seen with other agents | step_auroc | 0.786 | 0.786 | -0.000 [-0.000, +0.000] | no change |
| Terminus2 new tasks | hit1_gate_on | 0.381 | 0.381 | +0.000 [-0.158, +0.130] | no change |
| Terminus2 new tasks | hit1_gate_off | 0.381 | 0.381 | +0.000 [-0.158, +0.130] | no change |
| Terminus2 new tasks | step_auroc | 0.771 | 0.772 | +0.001 [+0.000, +0.001] | better |

## In-domain conformal coverage on test (v3 thresholds recalibrated on val)

| source | target | coverage | mean size | median | singleton | n |
|---|---|---|---|---|---|---|
| agentprocessbench | 0.8 | 0.773 | 2.32 | 2 | 0.20 | 198 |
| agentprocessbench | 0.9 | 0.919 | 3.54 | 3 | 0.05 | 198 |
| codetracebench | 0.8 | 0.770 | 3.65 | 4 | 0.03 | 187 |
| codetracebench | 0.9 | 0.936 | 8.89 | 9 | 0.00 | 187 |

v2 reproduced by this code (abs diff vs stored ft_ship_v2.json / t2_eval.json): {"agentprocessbench": 0.0, "codetracebench": 0.0, "t2_all_hit1_gate_on": 0.0, "t2_all_step_auroc": 0.0}
