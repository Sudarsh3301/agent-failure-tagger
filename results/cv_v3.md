# cv_v3: 5-fold task-grouped CV of the v3 recipe, and three CPU bets (scripts/cv_v3.py)

In-domain train+val pooled (1502 traces) in 5 folds grouped by union(source group, task text); 392 groups. Who&When dev-half traces use the existing 5 task-grouped dev folds, held out together with the in-domain fold. Each fold trains on the other in-domain folds + the other Who&When dev traces x7 + wwp2_train x1 (fine-tuned model). Heads C=.3, gate C=.003, wh=.05, layer 12. Start here = argmax over steps, error traces with visible gold; Start@2 = pick is at or before the gold step and within 2. Bootstrap = paired, resampling groups, 2000 resamples. Test splits never read.

n error traces: {'APB': 497, 'CTB': 487, 'W&W': 87, 'oldPro': 140} (pooled in-domain 984). oldPro = old Who&When Pro alfworld dev traces.

## v3 CV baseline vs v3 val numbers

**Contamination caveat.** The fine-tuned backbone (LoRA, ft_full_s0) was trained on all in-domain train traces and the Who&When dev traces (results/ft_full_refit.md section 5: it saw them). Fine-tuned-feature CV numbers on those traces are therefore optimistic (CV Hit@1 ~.75 vs ~.55-.62 on val), while the frozen features are clean. Only the pooled val traces (rows `clean*`; not seen by the LoRA) are an honest out-of-sample check for the fine-tuned model: use them for verdicts that involve it. The per-fold heads and the Flag stack are fold-correct; the features are not. Bet b (frozen only) is unaffected.

Val numbers are results/p2.md (w=1, scored on a single held-out val set / W&W fold 0, trained without val; Hit@1 / Start@2). CV rows use 4/5 of train+val for in-domain, so the in-domain fits see ~equal data; CIs are for the CV mean.

| source | n (CV) | CV Hit@1 [95% CI] | CV Top-3 | CV Start@2 [95% CI] | val n | val Hit@1 / Start@2 |
|---|---|---|---|---|---|---|
| APB | 497 | 0.761 [0.703, 0.807] | 0.940 | 0.825 [0.786, 0.860] | 69 | 0.609 / 0.754 |
| CTB | 487 | 0.749 [0.708, 0.793] | 0.924 | 0.768 [0.726, 0.810] | 55 | 0.545 / 0.564 |
| W&W | 87 | 0.517 [0.425, 0.615] | 0.770 | 0.609 [0.516, 0.700] | 43 | 0.279 / 0.442 |
| oldPro | 140 | 0.714 [0.585, 0.835] | 0.871 | 0.764 [0.655, 0.870] | - | - |
| pooled | 984 | 0.755 [0.719, 0.788] | 0.932 | 0.797 [0.765, 0.825] | - | - |
| clean | 124 | 0.548 [0.450, 0.650] | 0.798 | 0.645 [0.542, 0.742] | - | - |
| clean_APB | 69 | 0.565 [0.431, 0.712] | 0.826 | 0.725 [0.600, 0.855] | 69 | 0.609 / 0.754 |
| clean_CTB | 55 | 0.527 [0.375, 0.681] | 0.764 | 0.545 [0.388, 0.696] | 55 | 0.545 / 0.564 |

wwp2_dev guard (fit on all folds, v3 recipe): de-duplicated n=440 Hit@1 0.814, Start@2 0.891; full dev n=469 Hit@1 0.812, Start@2 0.891 (p2.md w=1 full dev: .808 / .883). The frozen model has no wwp2 features, so bets a and b cannot be scored on wwp2_dev; any ft-only change is unaffected there by construction.

## Bet a: frozen + fine-tuned ensemble

p = alpha * p_ft + (1-alpha) * p_frozen over step probabilities. Frozen model = same recipe on frozen layer-12 features, trained WITHOUT wwp2 (no frozen wwp2 features exist). Cells: Start@2 / Hit@1 point values; diff = model minus fine-tuned-alone with 95% CI (Start@2 | Hit@1).

| model | pooled (n=984) | clean (n=124) | clean_APB (n=69) | clean_CTB (n=55) | APB (n=497) | CTB (n=487) | W&W (n=87) | oldPro (n=140) | pooled Start@2 diff [CI] | clean Start@2 diff [CI] |
|---|---|---|---|---|---|---|---|---|---|---|
| fine-tuned alone (v3) | 0.797 / 0.755 | 0.645 / 0.548 | 0.725 / 0.565 | 0.545 / 0.527 | 0.825 / 0.761 | 0.768 / 0.749 | 0.609 / 0.517 | 0.764 / 0.714 | - | - |
| frozen alone | 0.533 / 0.440 | 0.605 / 0.484 | 0.652 / 0.478 | 0.545 / 0.491 | 0.594 / 0.465 | 0.470 / 0.415 | 0.414 / 0.253 | 0.443 / 0.371 | -0.264 [-0.316, -0.209] | -0.040 [-0.157, +0.072] |
| alpha=0.3 | 0.670 / 0.603 | 0.661 / 0.524 | 0.696 / 0.493 | 0.618 / 0.564 | 0.730 / 0.638 | 0.608 / 0.567 | 0.506 / 0.368 | 0.657 / 0.614 | -0.127 [-0.160, -0.095] | +0.016 [-0.050, +0.092] |
| alpha=0.5 | 0.739 / 0.693 | 0.645 / 0.540 | 0.725 / 0.551 | 0.545 / 0.527 | 0.791 / 0.722 | 0.686 / 0.663 | 0.552 / 0.448 | 0.707 / 0.657 | -0.058 [-0.081, -0.038] | +0.000 [-0.047, +0.044] |
| alpha=0.7 | 0.776 / 0.734 | 0.661 / 0.565 | 0.739 / 0.580 | 0.564 / 0.545 | 0.813 / 0.751 | 0.739 / 0.717 | 0.586 / 0.517 | 0.750 / 0.700 | -0.020 [-0.034, -0.008] | +0.016 [-0.023, +0.055] |

CV-mean pick: alpha=0.7 (pooled in-domain Start@2 0.776; picked on the same folds, so optimistic). Unselected check: alpha=.5.

- alpha=0.7: clean (val-only) pooled Start@2 diff +0.016, CI lower bound -0.023; full-CV pooled lower bound -0.034; per-source Start@2 diff clean_APB +0.014, clean_CTB +0.018, W&W -0.023, oldPro -0.014 -> fails the rules (decided on the clean subset; W&W/oldPro features were seen by the LoRA so they are listed but cannot decide); wwp2_dev guard not measurable (no frozen wwp2 features).
- alpha=0.5: clean (val-only) pooled Start@2 diff +0.000, CI lower bound -0.047; full-CV pooled lower bound -0.081; per-source Start@2 diff clean_APB +0.000, clean_CTB +0.000, W&W -0.057, oldPro -0.057 -> fails the rules (decided on the clean subset; W&W/oldPro features were seen by the LoRA so they are listed but cannot decide); wwp2_dev guard not measurable (no frozen wwp2 features).

**Verdict a: DROP** (keep requires both the selected alpha and alpha=.5 to pass).

## Bet b: multi-layer features on frozen features

Frozen cache holds layers [12, 16, 19, 20, 21, 22, 23, 24]; layers 6 and 9 do not exist, so concatenations are ml3 = {12,16,20} and ml4 = {12,16,20,24} (hidden weight wh scaled by 1/sqrt(#layers); gate C unchanged). Frozen layer 12 alone is the reference. Start@2 / Hit@1.

| features | pooled | clean | clean_APB | clean_CTB | APB | CTB | W&W | oldPro | pooled Start@2 diff vs L12 [CI] | pooled Hit@1 diff [CI] |
|---|---|---|---|---|---|---|---|---|---|---|
| frozen L12 | 0.533 / 0.440 | 0.605 / 0.484 | 0.652 / 0.478 | 0.545 / 0.491 | 0.594 / 0.465 | 0.470 / 0.415 | 0.414 / 0.253 | 0.443 / 0.371 | - | - |
| frozen {12,16,20} | 0.547 / 0.471 | 0.661 / 0.548 | 0.739 / 0.565 | 0.564 / 0.527 | 0.618 / 0.513 | 0.474 / 0.427 | 0.368 / 0.230 | 0.464 / 0.386 | +0.014 [-0.009, +0.036] | +0.030 [+0.006, +0.054] |
| frozen {12,16,20,24} | 0.548 / 0.466 | 0.661 / 0.548 | 0.710 / 0.551 | 0.600 / 0.545 | 0.626 / 0.515 | 0.468 / 0.417 | 0.402 / 0.230 | 0.464 / 0.400 | +0.015 [-0.013, +0.041] | +0.026 [-0.006, +0.057] |

**Verdict b: does not help (pooled Start@2 CI includes 0 or a source loses > .02).** wwp2_dev guard not measurable (frozen only). The fine-tuned model has only layer 12 (ft_full_s0 'last' features), so a win would need a GPU re-extraction (step 3b).

## Bet c: Flag stack tuning (fine-tuned model, fold-correct stack, in-domain OOF)

AUROC point [95% group-bootstrap CI]; diff vs v3 stack (C=1, has-error stack = old: gate + TF-IDF(run-failed) + log n_steps + CTB). 'he_new' = second has-error stack with the TF-IDF last-2 logit trained on has-error.

**run_failed**

| score | pooled (n=1477, pos=816) | APB (n=778, pos=419) | CTB (n=699, pos=397) | clean (n=176, pos=104) | pooled diff vs v3 [CI] | clean diff vs v3 [CI] |
|---|---|---|---|---|---|---|
| gate | 0.768 [0.721, 0.805] | 0.854 [0.807, 0.879] | 0.653 [0.602, 0.705] | 0.692 [0.625, 0.761] | -0.072 [-0.115, -0.036] | -0.086 [-0.171, -0.008] |
| rf_C0.1 | 0.840 [0.812, 0.863] | 0.831 [0.780, 0.863] | 0.852 [0.812, 0.885] | 0.776 [0.695, 0.857] | +0.000 [-0.000, +0.000] | -0.002 [-0.005, +0.001] |
| rf_C0.3 | 0.840 [0.812, 0.863] | 0.832 [0.781, 0.863] | 0.851 [0.812, 0.884] | 0.777 [0.695, 0.857] | +0.000 [-0.000, +0.000] | -0.001 [-0.002, +0.000] |
| rf_C1 (v3) | 0.840 [0.812, 0.863] | 0.832 [0.781, 0.863] | 0.851 [0.812, 0.884] | 0.778 [0.697, 0.858] | - | - |
| rf_C3 | 0.840 [0.812, 0.862] | 0.832 [0.781, 0.863] | 0.851 [0.812, 0.884] | 0.778 [0.697, 0.858] | -0.000 [-0.000, +0.000] | +0.000 [-0.000, +0.000] |

**has_error**

| score | pooled (n=1495, pos=984) | APB (n=796, pos=497) | CTB (n=699, pos=487) | clean (n=176, pos=124) | pooled diff vs v3 [CI] | clean diff vs v3 [CI] |
|---|---|---|---|---|---|---|
| gate | 0.894 [0.872, 0.911] | 0.919 [0.893, 0.947] | 0.863 [0.832, 0.897] | 0.786 [0.721, 0.876] | -0.003 [-0.012, +0.005] | -0.020 [-0.057, +0.023] |
| he_old_C0.1 | 0.897 [0.874, 0.916] | 0.926 [0.904, 0.954] | 0.856 [0.823, 0.891] | 0.804 [0.732, 0.890] | -0.000 [-0.001, +0.001] | -0.002 [-0.007, +0.000] |
| he_old_C0.3 | 0.897 [0.875, 0.916] | 0.926 [0.904, 0.954] | 0.856 [0.823, 0.891] | 0.807 [0.736, 0.891] | -0.000 [-0.000, +0.000] | +0.000 [-0.001, +0.001] |
| he_old_C1 (v3) | 0.897 [0.875, 0.916] | 0.925 [0.904, 0.954] | 0.857 [0.824, 0.891] | 0.807 [0.736, 0.891] | - | - |
| he_old_C3 | 0.897 [0.875, 0.916] | 0.925 [0.904, 0.954] | 0.856 [0.824, 0.891] | 0.806 [0.736, 0.892] | +0.000 [-0.000, +0.000] | -0.000 [-0.001, +0.001] |
| he_new_C0.1 | 0.896 [0.873, 0.915] | 0.925 [0.902, 0.953] | 0.856 [0.823, 0.891] | 0.807 [0.735, 0.894] | -0.001 [-0.003, +0.001] | +0.001 [-0.005, +0.009] |
| he_new_C0.3 | 0.897 [0.874, 0.915] | 0.925 [0.903, 0.953] | 0.855 [0.822, 0.890] | 0.805 [0.734, 0.890] | -0.000 [-0.002, +0.001] | -0.002 [-0.009, +0.007] |
| he_new_C1 | 0.897 [0.874, 0.915] | 0.925 [0.903, 0.954] | 0.855 [0.821, 0.890] | 0.803 [0.734, 0.889] | -0.000 [-0.002, +0.001] | -0.003 [-0.011, +0.005] |
| he_new_C3 | 0.897 [0.874, 0.915] | 0.925 [0.903, 0.954] | 0.855 [0.821, 0.890] | 0.803 [0.733, 0.889] | -0.000 [-0.002, +0.001] | -0.004 [-0.012, +0.005] |

- run_failed: best C by CV mean = 0.3; vs v3 (rf_C1 / he_old_C1) pooled +0.000 [-0.000, +0.000], APB -0.000, CTB +0.000 -> DROP (CI includes 0 or a source loses > .02)
- has_error: best C by CV mean = 3; vs v3 (rf_C1 / he_old_C1) pooled +0.000 [-0.000, +0.000], APB -0.000, CTB -0.000 -> DROP (CI includes 0 or a source loses > .02)
- has_error_new: best C by CV mean = 3; vs v3 (rf_C1 / he_old_C1) pooled -0.000 [-0.002, +0.001], APB +0.000, CTB -0.002 -> DROP (CI includes 0 or a source loses > .02)

CTB has-error check: gate alone 0.863, old stack C=1 0.857, new stack C=1 0.855. New minus old on CTB (C=1): -0.002 [-0.006, +0.002]; pooled: -0.000 [-0.002, +0.001]. (Val reference, ft_ship_v3_val.md: has-error CTB gate .743 -> stack .728; run-failed pooled gate .729 -> stack .797.)

Flag changes do not touch Start here, so the wwp2_dev guard is unaffected.

## Decision

Ship candidate: **keep v3**
