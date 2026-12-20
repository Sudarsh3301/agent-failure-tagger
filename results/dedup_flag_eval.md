# dedup_flag_eval: duplicate exclusion, text baseline, Flag stack, rule override (scripts/dedup_flag_eval.py, 20 Dec 2026)

CPU only. Scored on wwp2_dev, in-domain val and fold 0 only; wwp2_test, test and t2_test were read for trace ids and task/step text (duplicate list) and never scored. Head config is the p2 w=1 recipe (C=.3, CG=.003, wh=.05).

## Part 1: duplicate exclusion list

Match = same task text and step-text word Jaccard >= .9 against any of the 311 old Who&When Pro traces (dev folds 0-4 and old test half). List: `local/rows/wwp2_exclude.json` (trace id, framework, matched old id, old half, Jaccard, same step count, reason).

| split | alfagent traces | excluded (any old trace) | of which match old dev half | by old half |
|---|---|---|---|---|
| wwp2_dev | 29 | 29 | 21 | {"old_test_half": 8, "dev_trained_folds1-4": 20, "dev_fold0": 1} |
| wwp2_test | 61 | 61 | 32 | {"old_test_half": 29, "dev_trained_folds1-4": 25, "dev_fold0": 7} |

Review's counts were 21 of 29 (dev) and 32 of 61 (test), matched to the old dev half. See the table for the confirmation.

w=1 on wwp2_dev, full dev as in p2 (Hit@1 / Start@2), for reference:

| framework (full dev, as shipped in p2) | n | rule bar Hit@1 / Start@2 | w=1 Hit@1 / Start@2 | TF-IDF baseline Hit@1 / Start@2 | w=1 - rule Start@2 | w=1 - TF-IDF Start@2 |
|---|---|---|---|---|---|---|
| alfagent | 29 | 0.103 / 0.310 | 0.759 / 0.862 | 0.241 / 0.483 | +0.552 | +0.379 |
| debate | 30 | 0.267 / 0.400 | 0.767 / 0.867 | 0.733 / 0.867 | +0.467 | +0.000 |
| dylan | 9 | 0.111 / 0.333 | 0.667 / 0.778 | 0.556 / 0.778 | +0.444 | +0.000 |
| macnet | 28 | 0.607 / 1.000 | 0.750 / 0.750 | 0.571 / 0.571 | -0.250 | +0.179 |
| magentic-one | 54 | 0.574 / 0.574 | 0.685 / 0.722 | 0.778 / 0.778 | +0.148 | -0.056 |
| mathchat | 73 | 0.781 / 0.781 | 0.945 / 0.973 | 0.890 / 0.890 | +0.192 | +0.082 |
| metagpt | 4 | 1.000 / 1.000 | 0.250 / 0.250 | 1.000 / 1.000 | -0.750 | -0.750 |
| smolagents | 242 | 0.570 / 0.665 | 0.826 / 0.926 | 0.934 / 0.934 | +0.260 | -0.008 |
| ALL (pooled) | 469 | 0.552 / 0.650 | 0.808 / 0.883 | 0.825 / 0.853 | +0.232 | +0.030 |

w=1 on de-duplicated wwp2_dev (rule bar unchanged: rules fitted on wwp2_train as in eval_v3, only re-scored):

| framework (de-duplicated dev) | n | rule bar Hit@1 / Start@2 | w=1 Hit@1 / Start@2 | TF-IDF baseline Hit@1 / Start@2 | w=1 - rule Start@2 | w=1 - TF-IDF Start@2 |
|---|---|---|---|---|---|---|
| debate | 30 | 0.267 / 0.400 | 0.767 / 0.867 | 0.733 / 0.867 | +0.467 | +0.000 |
| dylan | 9 | 0.111 / 0.333 | 0.667 / 0.778 | 0.556 / 0.778 | +0.444 | +0.000 |
| macnet | 28 | 0.607 / 1.000 | 0.750 / 0.750 | 0.571 / 0.571 | -0.250 | +0.179 |
| magentic-one | 54 | 0.574 / 0.574 | 0.685 / 0.722 | 0.778 / 0.778 | +0.148 | -0.056 |
| mathchat | 73 | 0.781 / 0.781 | 0.945 / 0.973 | 0.890 / 0.890 | +0.192 | +0.082 |
| metagpt | 4 | 1.000 / 1.000 | 0.250 / 0.250 | 1.000 / 1.000 | -0.750 | -0.750 |
| smolagents | 242 | 0.570 / 0.665 | 0.826 / 0.926 | 0.934 / 0.934 | +0.260 | -0.008 |
| ALL (pooled) | 440 | 0.582 / 0.673 | 0.811 / 0.884 | 0.864 / 0.877 | +0.211 | +0.007 |

Pooled de-duplicated dev, paired bootstrap (trace, 2000): w=1 minus rule Hit@1 +0.230 [+0.175, +0.280], Start@2 +0.211 [+0.164, +0.257].

## Part 3: TF-IDF text baseline row

Baseline: TF-IDF (1-2 grams) of step text + position/length features + framework one-hot, LR on wwp2_train, argmax over steps, scored on the same dev traces. Its column is in the two tables above (full dev and de-duplicated dev). Pooled de-duplicated dev:

- w=1 minus TF-IDF: Hit@1 -0.052 [-0.089, -0.014], Start@2 +0.007 [-0.025, +0.039]
- TF-IDF minus best rule: Hit@1 +0.282 [+0.230, +0.330], Start@2 +0.205 [+0.154, +0.252]

## Part 2: flag stack on the shipped w=1 gate

- Gate re-implementation (rows replicated like prep(): scaler AND LR see dev x7 and wwp2_train x1) vs the shipped w=1 gate: max |diff| = 2.38e-07. flag_v2.py fitted its StandardScaler on un-replicated rows without sample weights and weighted only the LR; this version matches the shipped fit.
- Train-side gate inputs are 5-fold task-grouped OOF with the same w=1 recipe (held-out train traces removed; dev x7 and wwp2_train x1 kept). TF-IDF last-2 is trained on run-failed (OOF the same way); stack = pooled LR on [gate logit, TF-IDF logit, log n_steps, CTB one-hot]; each label's stack is trained on that label (as in flag_v2).
- Shipped w=1 gate AUROC (check, has-error pooled / run-failed APB, CTB, pooled): 0.824 / 0.776, 0.665, 0.731.

| score | has-error APB | CTB | pooled | run-failed APB | CTB | pooled |
|---|---|---|---|---|---|---|
| flag (gate alone) | 0.863 | 0.746 | 0.824 | 0.776 | 0.665 | 0.731 |
| TF-IDF last-2 (label-matched) | 0.743 | 0.636 | 0.681 | 0.685 | 0.794 | 0.722 |
| stack | 0.882 | 0.735 | 0.826 | 0.788 | 0.826 | 0.797 |
| stack - flag [95% CI] | +0.019 [-0.002, +0.045] | -0.011 [-0.037, +0.014] | +0.002 [-0.021, +0.027] | +0.011 [-0.036, +0.059] | +0.160 [+0.042, +0.284] | +0.066 [+0.013, +0.127] |

Verdict: **KEEP the stack** (rule: pooled run-failed CI lower bound > 0 [+0.013] and pooled has-error change >= -.01 [+0.002]).

Operating point at 90% run-failed recall (pooled val): flag alone flags 0.773 of traces at precision 0.691; stack flags 0.761 at precision 0.701 (prevalence 0.591).

Extra (not the verdict): the same stack on a gate fitted WITHOUT wwp2_train (w=0 recipe, the alternative):

| score | has-error APB | CTB | pooled | run-failed APB | CTB | pooled |
|---|---|---|---|---|---|---|
| flag (gate alone) | 0.909 | 0.726 | 0.842 | 0.820 | 0.643 | 0.751 |
| TF-IDF last-2 (label-matched) | 0.743 | 0.636 | 0.681 | 0.685 | 0.794 | 0.722 |
| stack | 0.907 | 0.737 | 0.846 | 0.819 | 0.817 | 0.815 |
| stack - flag [95% CI] | -0.001 [-0.008, +0.005] | +0.010 [-0.007, +0.031] | +0.003 [-0.003, +0.010] | -0.001 [-0.040, +0.035] | +0.174 [+0.056, +0.298] | +0.064 [+0.014, +0.119] |

## Part 4: macnet / metagpt rule override

Rule vs model on wwp2_train, model scored out-of-fold (5-fold, grouped by task group; the head is refit per fold on in-domain train + dev x7 + the other wwp2_train folds; the TF-IDF vocabulary was fit on all text, which is unsupervised). Rule = the train-fitted rule from eval_v3. Override if the rule has higher Start@2 and no lower Hit@1.

| framework | rule | n train | OOF model Hit@1 / Start@2 | rule Hit@1 / Start@2 | rule - model Start@2 [95% CI] | override? |
|---|---|---|---|---|---|---|
| debate | const=4 | 332 | 0.608 / 0.816 | 0.334 / 0.473 | -0.343 [-0.413, -0.274] | no |
| dylan | const=5 | 123 | 0.382 / 0.545 | 0.171 / 0.496 | -0.049 [-0.179, +0.081] | no |
| macnet | first | 176 | 0.699 / 0.750 | 0.574 / 1.000 | +0.250 [+0.188, +0.312] | no |
| magentic-one | const=16 | 602 | 0.708 / 0.796 | 0.566 / 0.568 | -0.228 [-0.264, -0.189] | no |
| mathchat | last | 669 | 0.854 / 0.918 | 0.794 / 0.794 | -0.124 [-0.155, -0.094] | no |
| metagpt | first | 64 | 0.609 / 0.766 | 0.797 / 1.000 | +0.234 [+0.125, +0.328] | **yes** |
| smolagents | const=4 | 2299 | 0.837 / 0.913 | 0.553 / 0.693 | -0.219 [-0.238, -0.199] | no |

Train-selected override: ['metagpt']. Confirmation on de-duplicated dev (pooled, n=440; dev macnet n=28, metagpt n=4):

| policy | n | Hit@1 | Start@2 | Start@2 delta vs w=1 [95% CI] | Hit@1 delta vs w=1 [95% CI] |
|---|---|---|---|---|---|
| w=1 (no override) | 440 | 0.811 | 0.884 | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| override macnet | 440 | 0.802 | 0.900 | +0.016 [+0.005, +0.027] | -0.009 [-0.030, +0.009] |
| override metagpt | 440 | 0.818 | 0.891 | +0.007 [+0.000, +0.016] | +0.007 [+0.000, +0.016] |
| override macnet+metagpt | 440 | 0.809 | 0.907 | +0.023 [+0.011, +0.036] | -0.002 [-0.023, +0.018] |
| train-selected override ['metagpt'] | 440 | 0.818 | 0.891 | +0.007 [+0.000, +0.016] | +0.007 [+0.000, +0.016] |

## Fold 0, renamed: Who&When + old-Pro dev (fold 0)

Trained on folds 1-4. 19 Who&When + 24 old Pro alfworld traces. Hit@1 / Start@2.

| config | all (n=43) | Who&When | old Pro alfworld |
|---|---|---|---|
| w=0 | 0.256 / 0.442 (n=43) | 0.158 / 0.368 (n=19) | 0.333 / 0.500 (n=24) |
| w=1 | 0.279 / 0.442 (n=43) | 0.211 / 0.368 (n=19) | 0.333 / 0.500 (n=24) |

## Settings and how the numbers are reported

- **Heads config:** w=1, C=.3, CG=.003, wh=.05 (train = in-domain train + Who&When dev folds 1-4 x7 + wwp2_train x1 minus the 221 old-test task leaks; sklearn head; layer 12 of `ft_full_s0`). Flag gate uses the same w=1 fit (shipped gate AUROC run-failed pooled .731 reproduced to 2e-7).
- **Flag stack ships: yes.** Pooled run-failed AUROC .731 -> .797 (+.066, 95% CI [+.013, +.127]); has-error .824 -> .826 (+.002). The gain is all CTB (+.160 [+.042, +.284]); APB is +.011 [-.036, +.059]. Caveat: the variant was picked on this val set, so the CI is optimistic. Describe it as "model flag + last-2-steps text classifier". Stack inputs: gate logit, TF-IDF last-2 logit (trained on run-failed), log n_steps, CTB one-hot, pooled LR fitted on 5-fold OOF train inputs. At 90% run-failed recall it flags .761 of traces vs .773 for the gate alone (precision .701 vs .691): a small operating-point gain.
- **Rule override: none by the pre-set rule except metagpt (noise).** Rule: override if train OOF rule Start@2 is higher and Hit@1 is not lower. metagpt "first" passes on train (n=64, Start@2 1.00 vs OOF model .77) but dev n=4, so the dev gain (+.007 pooled, 3 traces) is noise. macnet "first" fails the rule: Start@2 +.25 on train (n=176) but Hit@1 -.125; dev agrees (Start@2 +.016 [+.005, +.027], Hit@1 -.009 [-.030, +.009]). It is a real Start@2-for-Hit@1 trade, not noise. Ship macnet "first" only if Start@2 is the headline metric; otherwise leave the model alone. Default here: no override applied; the macnet call is Sudarsh's.
- **Exclusion list at test time:** `local/rows/wwp2_exclude.json`: wwp2_dev 29/29 alfagent, wwp2_test 61/61 alfagent. Matching old dev half only gives 21 and 32; matching the old test half as well makes every alfagent trace a duplicate (dev: 20 in trained folds 1-4, 1 in fold 0, 8 old-test-half only; test: 25, 7, 29). After exclusion Who&When Pro has no alfagent row; report frameworks debate, dylan, macnet, magentic-one, mathchat, metagpt, smolagents (dev n=440).
- **Numbers to report and labels:**
  1. Who&When Pro dev (de-duplicated, n=440), w=1 Hit@1 .811 / Start@2 .884; rule bar .582 / .673; TF-IDF text baseline .864 / .877. Label as "Who&When Pro (alfagent excluded)". TF-IDF matches the model (Start@2 +.007 [-.025, +.039]) and beats it on Hit@1 (-.052 [-.089, -.014]), so do NOT claim the Who&When Pro result as model skill. Claim only "tagger beats position rules by +.21 Start@2, matches a text baseline; errors are lexically easy". Per-framework: TF-IDF is ahead on smolagents and magentic-one, the model on mathchat and macnet.
  2. Who&When Pro test: one read, with the exclusion list applied, TF-IDF row alongside, labelled the same way.
  3. In-domain val: no loss vs w=0 (CIs include 0). In-domain test: reported as is.
  4. "Who&When + old-Pro dev (fold 0)": n=43 = 19 Who&When (Hit@1 .211 / Start@2 .368) + 24 old Pro alfworld (.333 / .500); w=1 all .279 / .442, w=0 .256 / .442. n is small; one trace = .023.
  5. Flag: val AUROC from the Part 2 table, labelled "val, variant selected on val".
