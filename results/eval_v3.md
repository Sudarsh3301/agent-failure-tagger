# eval_v3: P1 evaluation rebuild (scripts/eval_v3.py)

Start here = argmax over steps (never 'none'), error traces only (gold != none, not cut_gold). Val and Who&W fold 0 only; no test split read. Models: head recipe C=.3 CG=.003 wh=.05, train + Who&W dev folds 1-4 x7. Best constant step fitted per source: {"APB val": 4, "CTB val": 4, "W&W fold0": 2}.

## Start here

| source | method | n | Hit@1 | Top-3 | Start@2 | AnyErr@1 | steps read |
|---|---|---|---|---|---|---|---|
| APB val | model (fine-tuned feats) | 69.0 | 0.623 | 0.826 | 0.739 | 0.839 | 3.8 |
| APB val | model (frozen feats) | 69.0 | 0.551 | 0.797 | 0.739 | 0.758 | 3.6 |
| APB val | first step | 69.0 | 0.261 | - | 0.478 | 0.300 | 4.2 |
| APB val | last step | 69.0 | 0.275 | - | 0.275 | 0.797 | 8.2 |
| APB val | middle step | 69.0 | 0.261 | - | 0.464 | 0.517 | 6.4 |
| APB val | best constant | 69.0 | 0.362 | - | 0.522 | 0.550 | 4.3 |
| APB val | keyword rule | 69.0 | 0.435 | - | 0.464 | 0.812 | 6.2 |
| CTB val | model (fine-tuned feats) | 55.0 | 0.473 | 0.782 | 0.491 | 0.822 | 7.7 |
| CTB val | model (frozen feats) | 55.0 | 0.582 | 0.709 | 0.618 | 0.791 | 5.4 |
| CTB val | first step | 55.0 | 0.000 | - | 0.055 | 0.000 | 12.4 |
| CTB val | last step | 55.0 | 0.018 | - | 0.018 | 0.324 | 23.1 |
| CTB val | middle step | 55.0 | 0.036 | - | 0.073 | 0.595 | 16.4 |
| CTB val | best constant | 55.0 | 0.018 | - | 0.345 | 0.111 | 10.3 |
| CTB val | keyword rule | 55.0 | 0.145 | - | 0.145 | 0.475 | 12.0 |
| W&W fold0 | model (fine-tuned feats) | 43.0 | 0.256 | 0.465 | 0.442 | - | 8.8 |
| W&W fold0 | model (frozen feats) | 43.0 | 0.233 | 0.512 | 0.372 | - | 9.8 |
| W&W fold0 | first step | 43.0 | 0.093 | - | 0.326 | - | 8.9 |
| W&W fold0 | last step | 43.0 | 0.047 | - | 0.047 | - | 20.8 |
| W&W fold0 | middle step | 43.0 | 0.047 | - | 0.163 | - | 15.6 |
| W&W fold0 | best constant | 43.0 | 0.140 | - | 0.279 | - | 8.8 |
| W&W fold0 | keyword rule | 43.0 | 0.047 | - | 0.116 | - | 20.3 |

## Start@2 / Hit@1 by length band (n_steps)

**val (APB+CTB pooled)**

| method | <=25 (n=103.0) | 26-47 (n=19.0) | 48+ (n=2.0) |
|---|---|---|---|
| model (fine-tuned feats) | 0.670 / 0.602 | 0.421 / 0.316 | 0.500 / 0.500 |
| model (frozen feats) | 0.718 / 0.602 | 0.526 / 0.368 | 0.500 / 0.500 |
| first step | 0.350 / 0.175 | 0.000 / 0.000 | 0.000 / 0.000 |
| last step | 0.184 / 0.184 | 0.053 / 0.053 | 0.000 / 0.000 |
| middle step | 0.350 / 0.194 | 0.000 / 0.000 | 0.000 / 0.000 |
| best constant | 0.485 / 0.243 | 0.263 / 0.053 | 0.000 / 0.000 |
| keyword rule | 0.359 / 0.350 | 0.158 / 0.105 | 0.000 / 0.000 |

**W&W fold0**

| method | <=25 (n=18.0) | 26-47 (n=25.0) | 48+ (n=0) |
|---|---|---|---|
| model (fine-tuned feats) | 0.389 / 0.167 | 0.480 / 0.320 | - / - |
| model (frozen feats) | 0.333 / 0.167 | 0.400 / 0.280 | - / - |
| first step | 0.389 / 0.222 | 0.280 / 0.000 | - / - |
| last step | 0.056 / 0.056 | 0.040 / 0.040 | - / - |
| middle step | 0.222 / 0.056 | 0.120 / 0.040 | - / - |
| best constant | 0.222 / 0.167 | 0.320 / 0.120 | - / - |
| keyword rule | 0.278 / 0.111 | 0.000 / 0.000 | - / - |

## Flag AUROC (in-domain val, all traces)

run failed: APB final_label == -1 (label 0 excluded), CTB not solved. n = traces (positives).

**label: has labelled error**

| score | APB | CTB | pooled |
|---|---|---|---|
| model (fine-tuned feats) | 0.909 (n=98, +69) | 0.726 (n=78, +55) | 0.842 (n=176, +124) |
| model (frozen feats) | 0.883 (n=98, +69) | 0.695 (n=78, +55) | 0.815 (n=176, +124) |
| n steps | 0.618 (n=98, +69) | 0.411 (n=78, +55) | 0.531 (n=176, +124) |
| TF-IDF last-2 steps LR | 0.743 (n=98, +69) | 0.636 (n=78, +55) | 0.681 (n=176, +124) |

**label: run failed**

| score | APB | CTB | pooled |
|---|---|---|---|
| model (fine-tuned feats) | 0.820 (n=98, +56) | 0.643 (n=78, +48) | 0.751 (n=176, +104) |
| model (frozen feats) | 0.812 (n=98, +56) | 0.640 (n=78, +48) | 0.746 (n=176, +104) |
| n steps | 0.588 (n=98, +56) | 0.617 (n=78, +48) | 0.590 (n=176, +104) |
| TF-IDF last-2 steps LR | 0.685 (n=98, +56) | 0.794 (n=78, +48) | 0.722 (n=176, +104) |

## Who&W Pro rule table (best train-fitted rule by train Hit@1; scored on wwp2_dev)

| framework | rule | n train | n dev | train Hit@1 | dev Hit@1 | dev Start@2 |
|---|---|---|---|---|---|---|
| alfagent | const=3 | 221 | 29 | 0.140 | 0.103 | 0.310 |
| debate | const=4 | 332 | 30 | 0.334 | 0.267 | 0.400 |
| dylan | const=5 | 123 | 9 | 0.171 | 0.111 | 0.333 |
| macnet | first | 176 | 28 | 0.574 | 0.607 | 1.000 |
| magentic-one | const=16 | 602 | 54 | 0.566 | 0.574 | 0.574 |
| mathchat | last | 669 | 73 | 0.794 | 0.781 | 0.781 |
| metagpt | first | 64 | 4 | 0.797 | 1.000 | 1.000 |
| smolagents | const=4 | 2299 | 242 | 0.553 | 0.570 | 0.665 |
| ALL (dev-weighted) | - | 4486 | 469 | - | 0.552 | 0.650 |
