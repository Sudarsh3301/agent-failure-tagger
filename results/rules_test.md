# rules_test: simple rules on the in-domain test error traces (scripts/rules_test.py)

Error traces only (answer != none, not cut_gold, in-domain); n matches ft_ship_v3. Best constant step fitted on train only: {"APB": 4, "CTB": 4}. No model is scored here; v3 numbers are copied from results/ft_ship_v3.json.

| source | method | n | Hit@1 | Start@2 |
|---|---|---|---|---|
| APB | first step | 111 | 0.198 | 0.495 |
| APB | last step | 111 | 0.225 | 0.225 |
| APB | middle step | 111 | 0.198 | 0.450 |
| APB | best constant | 111 | 0.279 | 0.486 |
| APB | keyword rule | 111 | 0.342 | 0.450 |
| APB | v3 (from ft_ship_v3) | 111 | 0.495 | 0.613 |
| CTB | first step | 137 | 0.029 | 0.117 |
| CTB | last step | 137 | 0.022 | 0.022 |
| CTB | middle step | 137 | 0.058 | 0.197 |
| CTB | best constant | 137 | 0.080 | 0.197 |
| CTB | keyword rule | 137 | 0.117 | 0.153 |
| CTB | v3 (from ft_ship_v3) | 137 | 0.453 | 0.518 |

Best rule by Hit@1: APB = keyword rule, CTB = keyword rule
