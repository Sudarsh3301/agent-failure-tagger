# v3 fit and val checks (scripts/ft_ship_v3.py fit, 20 Dec 2026)

Heads: C=.3, gate C=.003, wh=.05, layer 12 of ft_full_s0 'last'. Train: 1322 in-domain + 227 Who&When dev (all folds 0-4, x7) + 4265 Who&When Pro train (x1, old-test task leaks already dropped). Head fit 59 s. Saved artefact vs PF.fit predict on val: max |diff| 8.0e-08.

## Flag AUROC on val (artefact, live path). Variant picked on this val set, so optimistic.

| label | group | n (positives) | gate alone | stack (shipped) |
|---|---|---|---|---|
| has_error | APB | 98 (69) | 0.860 | 0.882 |
| has_error | CTB | 78 (55) | 0.743 | 0.728 |
| has_error | pooled | 176 (124) | 0.822 | 0.824 |
| run_failed | APB | 98 (56) | 0.774 | 0.789 |
| run_failed | CTB | 78 (48) | 0.661 | 0.826 |
| run_failed | pooled | 176 (104) | 0.729 | 0.797 |

Max abs AUROC difference vs dedup_flag_eval.json (same recipe, fit inside dedup_flag_eval.py): 0.0071.
Artefact sizes (bytes): {"config.json": 1759, "conformal.json": 1693, "lora.pt": 20488959, "tagger.joblib": 1409385}
