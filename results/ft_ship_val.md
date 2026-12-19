# F-ft vs F on val (19 Dec, scripts/ft_ship.py fit)

F-ft = F recipe (hidden + TF-IDF, LR heads, gate, dev x7, all dev traces) on the fine-tuned layer-12 features. Head settings and the checkpoint were chosen on val (head_sweep.py, ft_full_refit*.md), so these val numbers are optimistic. 95% group-bootstrap CIs (eval.py, 1000 resamples).

| source | metric | F | F-ft |
|---|---|---|---|
| agentprocessbench | Hit@1 overall | 0.531 [0.408, 0.643] | 0.602 [0.500, 0.694] |
| agentprocessbench | Hit@1 error traces | 0.464 [0.319, 0.603] | 0.507 [0.362, 0.644] |
| agentprocessbench | first-error NLL | 1.336 [1.116, 1.578] | 1.196 [0.972, 1.440] |
| agentprocessbench | none-rate | 0.388 [0.250, 0.552] | 0.367 [0.230, 0.531] |
| agentprocessbench | step AUROC | 0.927 [0.892, 0.950] | 0.927 [0.889, 0.952] |
| codetracebench | Hit@1 overall | 0.449 [0.333, 0.588] | 0.474 [0.337, 0.627] |
| codetracebench | Hit@1 error traces | 0.382 [0.250, 0.541] | 0.382 [0.237, 0.549] |
| codetracebench | first-error NLL | 1.895 [1.477, 2.279] | 1.737 [1.321, 2.148] |
| codetracebench | none-rate | 0.308 [0.200, 0.425] | 0.346 [0.229, 0.469] |
| codetracebench | step AUROC | 0.908 [0.874, 0.937] | 0.913 [0.881, 0.939] |

Equivalence check, saved artefact vs PF.predict on val: max |diff| 0.0e+00.
Artefact sizes (bytes): {"config.json": 1232, "conformal.json": 1727, "lora.pt": 20488959, "tagger.joblib": 1220349}
