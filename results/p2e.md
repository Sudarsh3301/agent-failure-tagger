# P2e: render budget (full text + head/tail clip) vs default clip

Same 1589 traces both arms (train+val in-domain, Who&W dev; 140 old Who&W-Pro dev traces excluded because their source files are gone). Model = eval_v3 recipe on fine-tuned features (ft_full_s0, last, cap 8192), new arm restricted to the old arm's step keys, TF-IDF text also from the new render. Val + Who&W fold 0 only.

## Start here

| source | render | n | Hit@1 | Top-3 | Start@2 | steps read |
|---|---|---|---|---|---|---|
| APB val | old | 69.0 | 0.609 | 0.797 | 0.754 | 3.5 |
| APB val | new | 69.0 | 0.507 | 0.797 | 0.710 | 4.2 |
| CTB val | old | 55.0 | 0.491 | 0.764 | 0.509 | 7.5 |
| CTB val | new | 55.0 | 0.491 | 0.727 | 0.545 | 8.0 |
| W&W fold0 | old | 19.0 | 0.158 | 0.421 | 0.316 | 8.1 |
| W&W fold0 | new | 19.0 | 0.105 | 0.632 | 0.263 | 8.3 |

## Paired bootstrap (by trace, 2000 resamples), new - old

| val set | n | dHit@1 | dStart@2 |
|---|---|---|---|
| val | 124 | -0.056 [-0.137, +0.016] | -0.008 [-0.081, +0.065] |
| APB val | 69 | -0.101 [-0.188, -0.014] | -0.043 [-0.130, +0.043] |
| CTB val | 55 | +0.000 [-0.127, +0.127] | +0.036 [-0.091, +0.164] |

## Length bands (Start@2 / Hit@1)

**val**

| render | <=25 (n=103.0) | 26-47 (n=19.0) | 48+ (n=2.0) |
|---|---|---|---|
| old | 0.680 / 0.602 | 0.474 / 0.316 | 0.500 / 0.500 |
| new | 0.680 / 0.553 | 0.421 / 0.211 | 0.500 / 0.500 |

**W&W fold0**

| render | <=25 (n=18.0) | 26-47 (n=1.0) | 48+ (n=0) |
|---|---|---|---|
| old | 0.333 / 0.167 | 0.000 / 0.000 | - / - |
| new | 0.278 / 0.111 | 0.000 / 0.000 | - / - |

## Flag AUROC (val)

**has labelled error**

| render | APB | CTB | pooled |
|---|---|---|---|
| old | 0.911 (n=98) | 0.726 (n=78) | 0.841 (n=176) |
| new | 0.912 (n=98) | 0.699 (n=78) | 0.835 (n=176) |

**run failed**

| render | APB | CTB | pooled |
|---|---|---|---|
| old | 0.812 (n=98) | 0.619 (n=78) | 0.737 (n=176) |
| new | 0.846 (n=98) | 0.549 (n=78) | 0.738 (n=176) |

## Verdict

Pooled val Start@2 new - old = -0.008 [-0.081, +0.065]; rule: keep if >= +.02 -> **DO NOT KEEP**.
