# F-ft vs F on val (19 Dec, scripts/ft_ship.py fit)

F-ft = F recipe (hidden + TF-IDF, LR heads, gate, dev x7, all dev traces) on the fine-tuned layer-12 features. Val is read, not selected on. 95% group-bootstrap CIs (eval.py, 1000 resamples).

| source | metric | F | F-ft |
|---|---|---|---|
| agentprocessbench | Hit@1 overall | 0.531 [0.408, 0.643] | 0.541 [0.430, 0.640] |
| agentprocessbench | Hit@1 error traces | 0.464 [0.319, 0.603] | 0.493 [0.351, 0.629] |
| agentprocessbench | first-error NLL | 1.336 [1.116, 1.578] | 1.287 [1.059, 1.530] |
| agentprocessbench | none-rate | 0.388 [0.250, 0.552] | 0.316 [0.190, 0.470] |
| agentprocessbench | step AUROC | 0.927 [0.892, 0.950] | 0.931 [0.896, 0.954] |
| codetracebench | Hit@1 overall | 0.449 [0.333, 0.588] | 0.410 [0.273, 0.562] |
| codetracebench | Hit@1 error traces | 0.382 [0.250, 0.541] | 0.364 [0.218, 0.545] |
| codetracebench | first-error NLL | 1.895 [1.477, 2.279] | 1.873 [1.425, 2.312] |
| codetracebench | none-rate | 0.308 [0.200, 0.425] | 0.269 [0.160, 0.387] |
| codetracebench | step AUROC | 0.908 [0.874, 0.937] | 0.909 [0.876, 0.936] |

Equivalence check, saved artefact vs PF.predict on val: max |diff| 0.0e+00.
Artefact sizes (bytes): {"config.json": 1144, "conformal.json": 1730, "lora.pt": 20488959, "tagger.joblib": 1220254}
