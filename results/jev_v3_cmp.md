# v3 against Jev, same test traces

Jev = saved predictions of jev-1.16.0 (local/preds/jev_test.jsonl, the v2-era run); scored here with the v3 metric code. Start here: failed traces only, argmax over steps, never 'none'. Paired 95% group bootstrap (2000 resamples).

| test set | n | metric | v3 | Jev | v3 - Jev [95% CI] | verdict |
|---|---|---|---|---|---|---|
| APB | 111 | Hit@1 | 0.495 [0.385, 0.610] | 0.495 [0.394, 0.598] | +0.000 [-0.139, +0.142] | no change |
| APB | 111 | Top-3 | 0.838 [0.774, 0.899] | 0.730 [0.633, 0.821] | +0.108 [+0.000, +0.228] | no change |
| APB | 111 | Start@2 | 0.613 [0.508, 0.716] | 0.613 [0.521, 0.706] | +0.000 [-0.125, +0.135] | no change |
| APB | 111 | steps read | 4.027 [3.062, 5.049] | 4.171 [3.294, 5.109] | -0.144 [-1.354, +1.000] | no change |
| CTB | 137 | Hit@1 | 0.453 [0.355, 0.567] | 0.117 [0.066, 0.170] | +0.336 [+0.216, +0.464] | better |
| CTB | 137 | Top-3 | 0.701 [0.615, 0.795] | 0.387 [0.304, 0.472] | +0.314 [+0.200, +0.432] | better |
| CTB | 137 | Start@2 | 0.518 [0.424, 0.629] | 0.197 [0.133, 0.267] | +0.321 [+0.210, +0.437] | better |
| CTB | 137 | steps read | 8.190 [6.269, 10.023] | 11.234 [9.518, 13.057] | -3.044 [-5.127, -1.098] | better |
| Who&When (old test half) | 87 | Hit@1 | 0.207 [0.126, 0.287] | 0.253 [0.161, 0.345] | -0.046 [-0.149, +0.046] | no change |
| Who&When (old test half) | 87 | Top-3 | 0.471 [0.379, 0.575] | 0.552 [0.437, 0.655] | -0.080 [-0.207, +0.057] | no change |
| Who&When (old test half) | 87 | Start@2 | 0.402 [0.299, 0.506] | 0.356 [0.264, 0.460] | +0.046 [-0.069, +0.161] | no change |
| Who&When (old test half) | 87 | steps read | 10.092 [7.068, 13.565] | 12.023 [7.872, 16.736] | -1.931 [-5.644, +0.862] | no change |

Has-error AUROC (v3 Flag has-error output vs Jev 1 - P(no error))

| group | n (positives) | v3 | Jev | v3 - Jev [95% CI] | verdict |
|---|---|---|---|---|---|
| APB | 198 (111) | 0.767 [0.694, 0.831] | 0.795 [0.693, 0.883] | -0.027 [-0.126, +0.084] | no change |
| CTB | 187 (137) | 0.702 [0.601, 0.787] | 0.697 [0.599, 0.779] | +0.005 [-0.101, +0.118] | no change |
| pooled | 385 (248) | 0.751 [0.696, 0.802] | 0.761 [0.691, 0.822] | -0.010 [-0.077, +0.066] | no change |
